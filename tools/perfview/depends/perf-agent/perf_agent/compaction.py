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

"""Context compaction: keep an agent's prompt inside the model's context window.

Before every LLM round the agent estimates its prompt size. Once it crosses
:data:`COMPACTION_TRIGGER_RATIO` of the context window it compacts in two
tiers, never touching the system prompt or the most recent rounds (they carry
the live working state - the code just run, its output, the numbers being
compared - and losing them is what makes an agent "lose the thread"):

1. Large old tool results are replaced by a placeholder pointing at the raw
   history. Tool output is the bulk of a history, and clearing it needs no
   LLM call and rewrites nothing the agent said or was told.
2. When that is not enough, the older conversation is summarized by the LLM
   into ONE message that names the raw history file.

The raw history keeps every original message and records each compaction
step (``context_cleared_tool_results`` / ``context_summary`` records), so a
reloaded session replays them and resumes from the compacted state.
"""

import json
import os

from functions.parse_history import parse_history
from perf_agent.llm import LLMResponse

#: Fraction of the context window at which compaction starts. The provider
#: does not reserve ``max_tokens`` inside the window (a 950k prompt with
#: max_tokens=128000 is accepted by a 1M window), so the remaining share only
#: has to hold the reply and one round of growth.
COMPACTION_TRIGGER_RATIO = 0.8

#: Share of the context window the verbatim recent tail may occupy.
RECENT_TAIL_RATIO = 0.25

#: Conservative characters-per-token ratio, used wherever the provider has
#: not reported real token counts (agent histories measured 1.7-2.0 on the
#: Claude gateway).
CHARS_PER_TOKEN = 1.5

#: Output cap of one summarization request.
SUMMARY_MAX_TOKENS = 16000

#: Largest transcript chunk one summarization request reads; longer histories
#: are summarized chunk by chunk (rolling), which keeps more detail than one
#: huge request.
SUMMARY_CHUNK_TOKENS = 200000

#: A single message longer than this is cut (head + tail) in the transcript
#: the summarizer reads; the full text stays in the raw history file.
TRANSCRIPT_MESSAGE_CHAR_LIMIT = 40000

#: Tool results longer than this (characters) are cleared in tier 1.
TOOL_RESULT_CLEAR_MIN_CHARS = 2000

#: Tools whose results are never cleared: a subagent's answer is its handoff
#: report, which the leader keeps relying on.
UNCLEARED_TOOLS = ("CallSubAgent",)

#: Raw-history field marking a summary record; its value is a dict with
#: ``kept_recent_messages`` (how many live messages right before it stay
#: verbatim).
SUMMARY_RECORD_FIELD = "context_summary"

#: Raw-history field of a tier-1 record: ``{tool_call_id: placeholder}`` for
#: every tool result that was cleared.
CLEARED_RECORD_FIELD = "context_cleared_tool_results"

SUMMARIZER_INSTRUCTIONS = """You compress the conversation history of an AI agent that optimizes ONNX models for TensorRT. The agent will continue its work with ONLY your summary plus its most recent messages, so anything you drop is lost to it.

Write the summary in English with these sections, using exact identifiers (environment names, variable names, file paths, profiling names/ids, plugin ids, subagent names, node/tensor names, latency numbers) copied verbatim:

1. User requirements - every requirement, constraint and preference the user stated, quoted verbatim where possible, including later corrections.
2. Task progress - what has been done, in order, with the key results (baseline and candidate latencies, accuracy checks).
3. Working state - environments and the variables in them that hold results, saved model files and their paths, plugin ids, subagents and what each one owns.
4. Findings - what worked, what did not work and why (so it is not retried), important observations about the model and the kernels.
5. Open items - the current step, pending questions to the user, and the planned next steps.

If the history starts with an earlier summary, merge it in: keep all of its still-relevant facts. Output only the summary."""


def compaction_threshold_tokens(context_window_tokens: int) -> int:
    """Prompt size above which an agent compacts before its next request.

    Args:
        context_window_tokens: The model's context window.

    Returns:
        :data:`COMPACTION_TRIGGER_RATIO` of the window.
    """
    return int(context_window_tokens * COMPACTION_TRIGGER_RATIO)


def tail_token_budget(context_window_tokens: int, fixed_prompt_tokens: int) -> int:
    """Token budget of the verbatim recent tail kept by a compaction.

    :data:`RECENT_TAIL_RATIO` of the window, capped so that the compacted
    prompt (system prompt and tool schemas, summary, tail) lands at no more
    than half of the compaction threshold - otherwise the next rounds would
    compact again right away.

    Args:
        context_window_tokens: The model's context window.
        fixed_prompt_tokens: Tokens of the parts compaction never touches
            (system prompt, tool schemas).

    Returns:
        The tail budget (0 when even the fixed part leaves no room).
    """
    room = compaction_threshold_tokens(context_window_tokens) // 2 - fixed_prompt_tokens - SUMMARY_MAX_TOKENS
    return max(0, min(int(context_window_tokens * RECENT_TAIL_RATIO), room))


def estimate_chars_tokens(payload) -> int:
    """Estimate the token count of JSON-serializable data from its size.

    Args:
        payload: Messages, system blocks, tool schemas or any JSON data.

    Returns:
        A conservative token estimate.
    """
    return int(len(json.dumps(payload, ensure_ascii=False)) / CHARS_PER_TOKEN)


def _split_rounds(messages: list[dict]) -> list[list[dict]]:
    """Group messages into rounds that never separate a tool call from its results.

    A new round starts at every user message and at every assistant message;
    ``tool`` messages always stay with the assistant message that requested
    them.

    Args:
        messages: Conversation messages (no leading system messages).

    Returns:
        The rounds in order; concatenated they equal ``messages``.
    """
    rounds: list[list[dict]] = []
    for message in messages:
        if message.get("role") == "tool" and rounds:
            rounds[-1].append(message)
        else:
            rounds.append([message])
    return rounds


def split_for_compaction(messages: list[dict], tail_token_budget: int) -> tuple[list[dict], list[dict], list[dict]]:
    """Split a history into leading system messages, the part to summarize and the verbatim tail.

    The tail takes whole rounds from the end while they fit
    ``tail_token_budget`` (always at least the last round when it fits).

    Args:
        messages: The agent's full message list.
        tail_token_budget: Token budget of the verbatim tail.

    Returns:
        ``(system_messages, to_summarize, tail)``.
    """
    leading = 0
    while leading < len(messages) and messages[leading].get("role") == "system":
        leading += 1
    system_messages, conversation = messages[:leading], messages[leading:]

    rounds = _split_rounds(conversation)
    tail_rounds: list[list[dict]] = []
    used = 0
    for round_messages in reversed(rounds):
        cost = estimate_chars_tokens(round_messages)
        if used + cost > tail_token_budget:
            break
        tail_rounds.insert(0, round_messages)
        used += cost
    # Something must be summarized, otherwise compaction cannot shrink anything.
    if len(tail_rounds) == len(rounds) and tail_rounds:
        tail_rounds.pop(0)

    tail = [message for round_messages in tail_rounds for message in round_messages]
    to_summarize = conversation[: len(conversation) - len(tail)]
    return system_messages, to_summarize, tail


def clear_old_tool_results(messages: list[dict], history_raw_file: str, agent_name: str) -> tuple[list[dict], dict[str, str]]:
    """Replace large tool results with placeholders pointing at the raw history.

    Args:
        messages: The older conversation (never the verbatim recent tail).
        history_raw_file: Raw history file holding the original results.
        agent_name: Agent whose records hold them.

    Returns:
        ``(messages, replacements)``: the messages with cleared results (new
        dicts; the input is not modified) and ``{tool_call_id: placeholder}``.
    """
    replacements: dict[str, str] = {}
    cleared = []
    for message in messages:
        content = message.get("content")
        if (
            message.get("role") == "tool"
            and message.get("name") not in UNCLEARED_TOOLS
            and isinstance(content, str)
            and len(content) > TOOL_RESULT_CLEAR_MIN_CHARS
        ):
            placeholder = (
                f"[Old tool result cleared to save context ({len(content)} characters). Recover the original "
                f'with `load_raw_history(tool_call_id="{message.get("tool_call_id")}")` in any environment; '
                f"it is stored in `{os.path.abspath(history_raw_file)}`.]"
            )
            replacements[message.get("tool_call_id")] = placeholder
            message = {**message, "content": placeholder}
        cleared.append(message)
    return cleared, replacements


def with_original_tool_results(messages: list[dict], history_raw_file: str, agent_name: str) -> list[dict]:
    """Return ``messages`` with every tool result in its original, uncleared form.

    Args:
        messages: Conversation messages, possibly holding placeholders from
            earlier tier-1 compactions.
        history_raw_file: Raw history file holding the original results.
        agent_name: Agent whose records hold them.

    Returns:
        New message list; tool results are taken from the raw history by
        ``tool_call_id`` (unchanged when no original is recorded).
    """
    originals = {
        record["tool_call_id"]: record["content"]
        for record in search_raw_history(history_raw_file, agent_name=agent_name)
        if record.get("role") == "tool" and record.get("tool_call_id")
    }
    return [
        {**message, "content": originals[message["tool_call_id"]]}
        if message.get("role") == "tool" and message.get("tool_call_id") in originals
        else message
        for message in messages
    ]


def _clip(text: str, limit: int) -> str:
    """Cut ``text`` to ``limit`` characters, keeping its head and tail.

    Args:
        text: Any text.
        limit: Maximum length of the result.

    Returns:
        ``text`` itself, or its head and tail joined by an omission marker.
    """
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters omitted ...]\n{text[-half:]}"


def render_transcript_entries(messages: list[dict]) -> list[str]:
    """Render messages as plain-text transcript entries for the summarizer.

    Plain text avoids sending tool-call blocks without tool definitions,
    which providers reject.

    Args:
        messages: Conversation messages.

    Returns:
        One text entry per message.
    """
    entries = []
    for message in messages:
        role = message.get("role")
        parts = []
        content = message.get("content")
        if isinstance(content, list):
            content = "\n".join(str(block.get("text", block)) for block in content)
        if content:
            parts.append(str(content))
        for tool_call in message.get("tool_calls") or []:
            function = tool_call.get("function", {})
            parts.append(f"[tool call {function.get('name')}] {function.get('arguments')}")
        header = f"### {role}" + (f" ({message['name']} result)" if role == "tool" and message.get("name") else "")
        entries.append(f"{header}\n{_clip(chr(10).join(parts), TRANSCRIPT_MESSAGE_CHAR_LIMIT)}")
    return entries


def chunk_entries(entries: list[str], chunk_token_budget: int) -> list[str]:
    """Pack transcript entries into chunks that each fit one summarizer request.

    Args:
        entries: Transcript entries from :func:`render_transcript_entries`.
        chunk_token_budget: Token budget of one chunk.

    Returns:
        Chunks of joined entries, in order.
    """
    chunk_char_budget = int(chunk_token_budget * CHARS_PER_TOKEN)
    chunks, current, size = [], [], 0
    for entry in entries:
        if current and size + len(entry) > chunk_char_budget:
            chunks.append("\n\n".join(current))
            current, size = [], 0
        current.append(entry)
        size += len(entry)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


async def summarize(llm_provider, messages: list[dict], context_window_tokens: int, interrupt_event) -> str:
    """Summarize ``messages`` with the LLM, rolling over chunks when they are long.

    Args:
        llm_provider: The agent's :class:`~perf_agent.llm.ChatCompletionsClient`.
        messages: The messages to summarize.
        context_window_tokens: The model's context window.
        interrupt_event: Interrupt event forwarded to the client.

    Returns:
        The summary text.

    Raises:
        RuntimeError: When a summarization request fails or is interrupted.
    """
    # Leave room for the instructions, the previous rolling summary and the reply.
    chunk_budget = min(SUMMARY_CHUNK_TOKENS, context_window_tokens - 2 * SUMMARY_MAX_TOKENS - 4000)
    summary = ""
    for chunk in chunk_entries(render_transcript_entries(messages), chunk_budget):
        request = (f"Earlier summary of the history so far:\n\n{summary}\n\n---\n\n" if summary else "") + (
            f"Conversation history to summarize:\n\n{chunk}"
        )
        response = None
        async for event in llm_provider.complete(
            messages=[{"role": "system", "content": SUMMARIZER_INSTRUCTIONS}, {"role": "user", "content": request}],
            max_tokens=SUMMARY_MAX_TOKENS,
            interrupt_event=interrupt_event,
        ):
            if isinstance(event, LLMResponse):
                response = event
        if response is None or response.finish_reason in ("error", "interrupted_by_user", "context_overflow"):
            raise RuntimeError(f"Summarization failed: {response.content if response else 'no response'}")
        summary = response.content or ""
    return summary


def summary_message_content(summary: str, history_raw_file: str, agent_name: str) -> str:
    """Wrap a summary into the message that replaces the summarized history.

    Args:
        summary: The LLM-written summary.
        history_raw_file: Raw history file holding every original message.
        agent_name: Agent whose records in that file are the original history.

    Returns:
        The message content.
    """
    return (
        "[Context summary] The earlier part of this conversation was compressed into the summary below "
        "because it approached the context window limit. The messages after this one are the most recent "
        "part of the conversation, kept verbatim.\n"
        "Every original message is still stored verbatim in "
        f"`{os.path.abspath(history_raw_file)}`. Whenever you need an exact detail the summary left out (code, "
        "tool output, numbers, the user's wording), recover it with `load_raw_history` in any environment, e.g. "
        f'`load_raw_history(agent_name="{agent_name}", contains="<keyword>")`.\n\n'
        f"{summary}"
    )


def restore_compacted_history(records: list[dict]) -> list[dict]:
    """Rebuild an agent's live messages from its raw-history records.

    Replays the compaction records in order, exactly as they were applied
    live: a cleared-results record swaps those tool results for their
    placeholders, and a summary record replaces everything but the
    ``kept_recent_messages`` latest messages with the summary. Other
    bookkeeping records (no ``role``) are skipped.

    Args:
        records: One agent's raw-history records, in file order.

    Returns:
        The messages the agent was actually working with.
    """
    messages: list[dict] = []
    for record in records:
        if CLEARED_RECORD_FIELD in record:
            replacements = record[CLEARED_RECORD_FIELD]
            messages = [
                {**message, "content": replacements[message["tool_call_id"]]}
                if message.get("role") == "tool" and message.get("tool_call_id") in replacements
                else message
                for message in messages
            ]
        elif SUMMARY_RECORD_FIELD in record:
            kept = record[SUMMARY_RECORD_FIELD]["kept_recent_messages"]
            summary = {key: value for key, value in record.items() if key != SUMMARY_RECORD_FIELD}
            messages = [summary] + (messages[-kept:] if kept else [])
        elif "role" in record:
            messages.append(record)
    return messages


def search_raw_history(history_raw_file: str, agent_name: str = "", tool_call_id: str = "", contains: str = "") -> list[dict]:
    """Find original messages in a raw history file.

    Bookkeeping records (compaction steps, agent creation) are skipped;
    every returned record is an original message exactly as it was sent,
    tagged with its ``agent``.

    Args:
        history_raw_file: The session's raw history file.
        agent_name: Only messages of this agent (empty: all agents).
        tool_call_id: Only the assistant message issuing this tool call and
            the tool result answering it (empty: no filter).
        contains: Only messages whose text or tool-call arguments contain
            this substring (empty: no filter).

    Returns:
        The matching messages in file order.
    """
    matches = []
    for record in parse_history(history_raw_file):
        if "role" not in record or CLEARED_RECORD_FIELD in record or SUMMARY_RECORD_FIELD in record:
            continue
        if agent_name and record.get("agent") != agent_name:
            continue
        call_ids = [call.get("id") for call in record.get("tool_calls") or []]
        if tool_call_id and record.get("tool_call_id") != tool_call_id and tool_call_id not in call_ids:
            continue
        searchable = "\n".join(
            [str(record.get("content") or "")]
            + [str(call.get("function", {}).get("arguments", "")) for call in record.get("tool_calls") or []]
        )
        if contains and contains not in searchable:
            continue
        matches.append(record)
    return matches
