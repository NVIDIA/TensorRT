# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Streaming chat-completion client for OpenAI-compatible endpoints.

The client talks to a ``/chat/completions`` SSE endpoint (e.g. the NVIDIA
inference gateway fronting Bedrock/Claude models). While streaming it yields
``{"type": "generated_text_part", ...}`` events for live display - including
a readable live preview of tool-call arguments (python code blocks etc.) -
and finally yields a single :class:`LLMResponse` with the assembled result.
"""

import asyncio
import json
import threading
from copy import copy
from dataclasses import dataclass, field
from threading import Event
from typing import Any

import httpx
import partial_json_parser

from perf_agent.console import info_print, print_status_line

#: HTTP timeout (seconds) for the streaming completion request.
REQUEST_TIMEOUT_SECONDS = 360

#: Number of attempts for a single completion request (retryable statuses and
#: transport errors).
MAX_REQUEST_RETRIES = 5

#: Non-5xx statuses that are still worth retrying: request timeout (408, seen
#: sporadically from the inference gateway) and rate limiting (429).
RETRYABLE_STATUS_CODES = {408, 429}

#: Lower-cased fragments of provider error messages meaning the prompt does
#: not fit the context window (answered with finish_reason="context_overflow").
#: Besides the prompt alone, some models reject prompt + max_tokens above the
#: window ("input length and `max_tokens` exceed context limit").
CONTEXT_OVERFLOW_MARKERS = (
    "prompt is too long",
    "exceed context limit",
    "context length",
    "context window",
    "maximum context",
    "too many tokens",
    "input is too long",
    "exceeds the maximum",
)

# How to render tool-call arguments as streaming text:
#   tool name -> (argument field to preview, markdown prefix, markdown suffix).
# WriteTextFile is special-cased because its rendering depends on the file type.
_TOOL_STREAM_PREVIEW = {
    "ExecutePythonCodeInEnv": ("code", "\n```python\n", "\n```"),
    "RunBash": ("command", "\n```bash\n", "\n```"),
    "BuildPluginV3": ("plugin_instance", "\n```python\n", "\n```"),
    "BuildPluginV2": ("plugin_instance", "\n```python\n", "\n```"),
    "CloneEnvironment": ("description", "", ""),
    "WriteTextFile": ("content", "", "\n```"),
    "WriteExample": ("content", "\n", "\n```"),
    "CallSubAgent": ("action", "\n", "\n"),
    "AskUser": ("question", "\n", "\n"),
}


def is_context_overflow(status_code: int | None, error_text: str) -> bool:
    """Tell whether a provider error means the prompt does not fit the context window.

    Args:
        status_code: HTTP status of the rejection (None for an error reported
            inside a stream).
        error_text: The provider's error body or message.

    Returns:
        True for a 413 (a proxy refused the body as too large) or a message
        matching :data:`CONTEXT_OVERFLOW_MARKERS`.
    """
    return status_code == 413 or any(marker in error_text.lower() for marker in CONTEXT_OVERFLOW_MARKERS)


@dataclass
class ToolCallRequest:
    """A fully assembled tool call requested by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    """Final assembled response of one streaming completion request."""

    content: str | None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] | None = field(default_factory=dict)
    reasoning_content: str | None = None

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

    def __repr__(self) -> str:
        return (
            f"LLMResponse(content={self.content}, tool_calls={self.tool_calls}, "
            f"finish_reason={self.finish_reason}, usage={self.usage}, "
            f"reasoning_content={self.reasoning_content})"
        )


async def parse_response_stream(response: Any, interrupt_event: Event | None = None):
    """Parse an SSE completion stream into display events plus a final response.

    Args:
        response: An object exposing ``iter_lines()`` yielding SSE lines
            (``data: {...}`` / ``data: [DONE]``).
        interrupt_event: Optional event; when set the stream stops early with
            ``finish_reason="interrupted_by_user"``.

    Yields:
        ``dict(type="generated_text_part", content=...)`` events while
        streaming, then exactly one :class:`LLMResponse`.
    """
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_dict: dict[int, dict] = {}
    finish_reason = "stop"
    usage: dict[str, int] = {}
    # Pending markdown suffix that closes the currently streamed tool preview.
    close_block_suffix = ""

    for line in response.iter_lines():
        if interrupt_event is not None and interrupt_event.is_set():
            yield LLMResponse(finish_reason="interrupted_by_user", content="The last chat is interrupted by the user.")
            return

        if not line or not line.startswith("data: "):
            continue

        data = line[len("data: "):]
        if data == "[DONE]":
            break

        chunk = json.loads(data)
        if chunk.get("error"):
            # Some gateways report a failure inside an otherwise successful
            # stream; what arrived so far is not a complete reply.
            error_text = json.dumps(chunk["error"], ensure_ascii=False)
            yield LLMResponse(
                finish_reason="context_overflow" if is_context_overflow(None, error_text) else "error",
                content=f"The LLM stream reported an error: {error_text}",
            )
            return
        if chunk.get("usage"):
            usage = chunk["usage"]
        # OpenAI-compatible servers may send explicit nulls for absent fields.
        choices = chunk.get("choices") or []
        if not choices:
            continue

        choice = choices[0]
        delta = choice.get("delta") or {}

        text = delta.get("content")
        if text:
            content_parts.append(text)
            yield dict(type="generated_text_part", content=text)

        reasoning_text = delta.get("reasoning_content")
        if reasoning_text:
            reasoning_parts.append(reasoning_text)
            yield dict(type="generated_text_part", content=reasoning_text)

        for tool_call_delta in delta.get("tool_calls") or []:
            index = tool_call_delta.get("index", 0)
            item = tool_calls_dict.setdefault(
                index,
                {"id": "", "name": "", "arguments": "", "partial_content": ""},
            )

            if tool_call_delta.get("id"):
                item["id"] = tool_call_delta["id"]

            function_delta = tool_call_delta.get("function") or {}
            if function_delta.get("name"):
                # A new tool call starts: close the previous preview block first.
                if close_block_suffix:
                    yield dict(type="generated_text_part", content=close_block_suffix)

                item["name"] = function_delta["name"]
                _, content_prefix, close_block_suffix = _TOOL_STREAM_PREVIEW.get(
                    item["name"], (None, "", "")
                )
                yield dict(
                    type="generated_text_part",
                    content=f"\n\n---\n\n- Calling tool: {function_delta['name']}\n{content_prefix}",
                )

            if function_delta.get("arguments"):
                item["arguments"] += function_delta["arguments"]

                preview_field = _TOOL_STREAM_PREVIEW.get(item["name"], (None,))[0]
                if preview_field is None:
                    continue

                try:
                    old_partial_content = item["partial_content"]
                    partial_obj = partial_json_parser.loads(item["arguments"])

                    if item["name"] == "WriteTextFile":
                        # Rendering depends on the file type argument.
                        file_type = partial_obj.get("type", "text")
                        if file_type in ["text", "markdown"]:
                            prefix, close_block_suffix = "\n", ""
                        else:  # "code"
                            prefix, close_block_suffix = "\n```python\n", "\n```"
                        item["partial_content"] = prefix + partial_obj.get("content", "")
                    else:
                        item["partial_content"] = partial_obj.get(preview_field, "")

                    if item["partial_content"] != old_partial_content:
                        delta_content = item["partial_content"][len(old_partial_content):]
                        yield dict(type="generated_text_part", content=delta_content)
                except Exception as e:
                    print_status_line(f"Skipping a malformed tool-call fragment: {e}", glyph="⚠", style="yellow")
                    continue

        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]

    if close_block_suffix:
        yield dict(type="generated_text_part", content=close_block_suffix)

    # A stream cut mid-tool-call (e.g. finish_reason="length") leaves the
    # arguments as malformed JSON; report that as an error response instead
    # of raising out of the generator and killing the whole session.
    tool_calls = []
    for tool in tool_calls_dict.values():
        try:
            arguments = json.loads(tool["arguments"])
        except (json.JSONDecodeError, TypeError) as e:
            yield LLMResponse(
                finish_reason="error",
                content=(
                    f"The tool call '{tool['name']}' arrived with malformed arguments "
                    f"(finish_reason={finish_reason}): {e}"
                ),
            )
            return
        tool_calls.append(ToolCallRequest(id=tool["id"], name=tool["name"], arguments=arguments))

    yield LLMResponse(
        content="".join(content_parts),
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=usage,
        reasoning_content="".join(reasoning_parts),
    )


class ChatCompletionsClient:
    """Streaming client bound to one model on an OpenAI-compatible API base."""

    # The client currently serving a request; the interrupt monitor closes it
    # to abort a request that ignores the interrupt event (see perf_agent.agent).
    active_client: "ChatCompletionsClient | None" = None
    active_client_lock = threading.Lock()

    def __init__(self, api_base: str, api_key: str, model: str, max_tokens: int = 4096, system_prompt_in_message: bool = False):
        self.api_base = api_base
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        # When true, system messages are sent as role="system" chat messages
        # instead of the top-level "system" field (required by some backends).
        self.system_prompt_in_message = system_prompt_in_message
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.client = httpx.Client(base_url=api_base, timeout=REQUEST_TIMEOUT_SECONDS)

    def reset_http_client(self) -> None:
        """Close and recreate the underlying HTTP client (used on interrupt)."""
        try:
            print_status_line("Closing the HTTP client of the active LLM request...", glyph="◼", style="yellow")
            self.client.close()
            print_status_line("Closed the HTTP client of the active LLM request.", glyph="◼", style="yellow")
        except Exception as e:
            print_status_line(f"Could not close the HTTP client: {e}", glyph="⚠", style="yellow")
        self.client = httpx.Client(base_url=self.api_base, timeout=REQUEST_TIMEOUT_SECONDS)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        system_messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        interrupt_event: Event | None = None,
        **kwargs,
    ):
        """Stream one completion; yields display events then an :class:`LLMResponse`.

        Retries up to :data:`MAX_REQUEST_RETRIES` times on 5xx responses,
        408/429 responses and transport errors. The last message is marked
        with an ephemeral cache control hint to enable provider-side prompt
        caching. A rejection because the prompt does not fit the context
        window ends with ``finish_reason="context_overflow"``.

        Args:
            messages: Chat messages.
            system_messages: Top-level system blocks (unused when the system
                prompt travels inside ``messages``).
            tools: OpenAI tool schemas; omitted from the request when empty.
            interrupt_event: Event that aborts the request when set.
            **kwargs: Extra request fields (e.g. ``max_tokens``).

        Yields:
            Streaming display events, then exactly one :class:`LLMResponse`
            (its ``usage`` holds the provider's token counts when reported).
        """
        if len(messages) > 0:
            last_message = copy(messages[-1])
            last_message["cache_control"] = {"type": "ephemeral"}
            messages = messages[:-1] + [last_message]

        post_data = {
            "messages": messages,
            "model": self.model,
            "system": system_messages,
            "max_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            **kwargs,
        }
        if tools:
            post_data["tools"] = tools
            post_data["tool_choice"] = "auto"

        if self.system_prompt_in_message:
            # System prompt already travels inside `messages` in this mode.
            del post_data["system"]

        retries = 0
        try:
            with ChatCompletionsClient.active_client_lock:
                ChatCompletionsClient.active_client = self

            while retries < MAX_REQUEST_RETRIES:
                retries += 1

                if interrupt_event is not None and interrupt_event.is_set():
                    yield LLMResponse(finish_reason="interrupted_by_user", content="The last chat is interrupted by the user.")
                    return

                try:
                    with self.client.stream("POST", "/chat/completions", json=post_data, headers=self.headers) as response:
                        if response.status_code == 200:
                            async for event in parse_response_stream(response, interrupt_event):
                                yield event
                            return

                        error_text = response.read().decode("utf-8", errors="replace")
                        if is_context_overflow(response.status_code, error_text):
                            # Retrying the same prompt can never succeed.
                            yield LLMResponse(
                                finish_reason="context_overflow",
                                content=f"The prompt does not fit the context window (HTTP {response.status_code}): {error_text}",
                            )
                            return

                        retryable = 500 <= response.status_code < 600 or response.status_code in RETRYABLE_STATUS_CODES
                        print_status_line(
                            f"LLM request failed (HTTP {response.status_code})"
                            + (f" - retrying in {retries}s..." if retryable else ""),
                            glyph="⚠",
                            style="yellow",
                        )
                        if retryable:
                            await asyncio.sleep(retries)
                            continue

                        yield LLMResponse(
                            finish_reason="error",
                            content=f"Failed to post request to the server. status code: {response.status_code}, Error: {error_text}",
                        )
                        return
                except Exception as e:
                    if interrupt_event is not None and interrupt_event.is_set():
                        print_status_line("The chat was interrupted by the user; stopping.", glyph="◼", style="yellow")
                        yield LLMResponse(finish_reason="interrupted_by_user", content="The last chat is interrupted by the user.")
                        return
                    print_status_line(f"LLM request failed ({e}) - retrying in {retries}s...", glyph="⚠", style="yellow")
                    # Back off like the HTTP-status retries: an immediate retry
                    # of a dropped connection or DNS failure just fails again.
                    await asyncio.sleep(retries)
                    continue
        finally:
            with ChatCompletionsClient.active_client_lock:
                ChatCompletionsClient.active_client = None

        yield LLMResponse(finish_reason="error", content=f"Failed to post request to the server after {retries} retries.")
