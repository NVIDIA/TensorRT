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

"""The agent chat loop.

An :class:`Agent` owns one message history, one tool set and one LLM client.
:meth:`Agent.chat` implements the harness loop: send messages, stream the
response, execute requested tool calls, append tool results, and repeat until
the LLM stops calling tools (or an error/interrupt occurs). All messages are
appended to the raw history file so a session can be replayed later.

User interrupts are cooperative: :func:`request_chat_interrupt` sets the
shared interrupt state, aborts the newest shell command, and after a grace
period force-closes the in-flight LLM request.
"""

import enum
import json
import threading
import time
from copy import copy, deepcopy
from datetime import datetime
from threading import Event

from perf_agent import compaction, runtime_state, shell
from perf_agent.config import Configuration
from perf_agent.console import info_print, print_exception
from perf_agent.history import fix_message_completion
from perf_agent.ids import alloc_new_fork_id
from perf_agent.llm import ChatCompletionsClient, LLMResponse

#: Seconds to wait after an interrupt before force-closing the LLM HTTP client.
INTERRUPT_CLIENT_CLOSE_GRACE_SECONDS = 10

# Monitor thread that force-closes the active LLM request after an interrupt.
_interrupt_monitor_thread: threading.Thread | None = None
_interrupt_monitor_stop = Event()
_interrupt_monitor_lock = threading.Lock()


class InterruptOutcome(enum.Enum):
    """What an ESC / Stop request did (see :func:`request_chat_interrupt`)."""

    #: The running chat is being interrupted.
    INTERRUPTED = "interrupted"
    #: An agent's open question was canceled; its chat goes on.
    QUESTION_CANCELED = "question_canceled"
    #: Nothing was running; the request was ignored.
    NOTHING = "nothing"


def request_chat_interrupt() -> InterruptOutcome:
    """Handle ESC / Stop: cancel an open question, else interrupt the running chat.

    Safe to call from any thread (web socket handler, terminal loop). While
    an agent waits on a question (AskUser), the request cancels only that
    question: the tool returns the cancellation and the agent continues.
    Otherwise the LLM stream and any shell command are stopped; the
    interrupt stays pending until the agent loop acknowledges it via
    :func:`clean_interrupt_states`.

    Returns:
        The :class:`InterruptOutcome`. A request with nothing to interrupt
        is ignored so it cannot poison the next chat.
    """
    global _interrupt_monitor_thread

    session = runtime_state.session
    if session is not None and session.cancel_open_question():
        info_print("Canceled the open question.")
        return InterruptOutcome.QUESTION_CANCELED

    if not runtime_state.interrupt.has_active_chat():
        info_print("Interrupt requested but no chat is running; ignored.")
        return InterruptOutcome.NOTHING

    if session is not None and session.awaiting_user_reply:
        # Every chat on the stack is suspended waiting for user input (e.g.
        # an interrupted subagent's interactive wait keeps the master's chat
        # counter active): there is no running operation to stop, and a
        # stale flag would instantly abort the NEXT message instead.
        info_print("Interrupt requested while waiting for user input; ignored.")
        return InterruptOutcome.NOTHING

    runtime_state.interrupt.request()
    shell.terminate_last_shell()

    def close_active_client_after_grace():
        deadline = time.time() + INTERRUPT_CLIENT_CLOSE_GRACE_SECONDS
        while not _interrupt_monitor_stop.is_set() and time.time() < deadline:
            time.sleep(0.1)

        if not _interrupt_monitor_stop.is_set():
            # The stream did not stop cooperatively; close the socket.
            with ChatCompletionsClient.active_client_lock:
                if ChatCompletionsClient.active_client is not None:
                    ChatCompletionsClient.active_client.reset_http_client()

    with _interrupt_monitor_lock:
        # A monitor from an earlier interrupt may have run to completion
        # without being joined yet; replace it so this interrupt also gets
        # its force-close safety net.
        if _interrupt_monitor_thread is not None and not _interrupt_monitor_thread.is_alive():
            _interrupt_monitor_thread = None

        if _interrupt_monitor_thread is None:
            _interrupt_monitor_stop.clear()
            _interrupt_monitor_thread = threading.Thread(target=close_active_client_after_grace, daemon=True)
            _interrupt_monitor_thread.start()
    return InterruptOutcome.INTERRUPTED


def clean_interrupt_states() -> None:
    """Acknowledge a handled interrupt and stop the interrupt monitor."""
    global _interrupt_monitor_thread

    runtime_state.interrupt.clear()

    with _interrupt_monitor_lock:
        if _interrupt_monitor_thread is not None:
            _interrupt_monitor_stop.set()
            _interrupt_monitor_thread.join()
            _interrupt_monitor_thread = None


def _describe_tool_call(tool_call) -> str:
    """Human-readable one-shot description of a tool call for the UI."""
    args = tool_call.arguments
    if tool_call.name == "ExecutePythonCodeInEnv":
        return f"Executing python code in environment: {args['name']}\n```python\n{args['code']}\n```"
    if tool_call.name == "BuildPluginV3":
        return f"Building pluginv3\n```cpp\n{args['plugin_instance']}\n```"
    if tool_call.name == "BuildPluginV2":
        return f"Building pluginv2\n```cpp\n{args['plugin_instance']}\n```"
    if tool_call.name == "CreateNewSubagent":
        return f"Creating new subagent using environment: {args['base_env_name']}, role: {args['role']}"
    if tool_call.name == "CallSubAgent":
        return f"Calling subagent: {args['agent_name']} to execute the action:\n{args['action']}"
    if tool_call.name == "CloneEnvironment":
        return (
            f"Cloning environment: {args['base_env_name']} with description: \n{args['description']}"
        )
    if tool_call.name == "WriteTextFile":
        return f"Writing text file: {args['path']} [{args['type']}] with content: \n{args['content']}"
    if tool_call.name == "WriteExample":
        return (
            f"Writing example: {args['name']} with short description: \n"
            f"{args['short_description']} and content: \n{args['content']}"
        )
    if tool_call.name == "LoadExampleContent":
        return f"Loading example content: {args['name']}"
    if tool_call.name == "RunBash":
        timeout = args.get("timeout_seconds")
        return f"Running a shell command{f' (timeout {timeout}s)' if timeout else ''}\n```bash\n{args['command']}\n```"
    if tool_call.name == "AskUser":
        return f"Asking you a question\n{args['question']}"
    if tool_call.name == "SetTaskToFinish":
        return "Setting task to finish"
    args_json = json.dumps(args, indent=2, ensure_ascii=False, default=str)
    return f"Calling tool: {tool_call.name}\n```json\n{args_json}\n```"


class Session:
    """The mutable chat state of one agent: messages, system prompt and tools."""

    def __init__(self, config: Configuration, messages: list[dict], system_messages: list[dict], tools: dict):
        """Hold one agent's chat state.

        Args:
            config: The agent's configuration.
            messages: The conversation (appended to in place).
            system_messages: System prompt blocks.
            tools: Tool registry entries the agent may call.
        """
        self.config = config
        self.messages = messages
        #: Serializes replacing the whole message list (compaction) with
        #: copying it from another thread (an /ask fork); appends need no
        #: lock because a concurrent copy then still sees a valid prefix.
        self.messages_lock = threading.Lock()
        self.system_messages = system_messages
        self.tools = tools
        # OpenAI "tools" schema derived from the registry entries.
        self.tools_schema = [
            {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": tool_instance["description"],
                    "parameters": tool_instance["parameters"],
                },
            }
            for tool_name, tool_instance in tools.items()
        ]


class Agent:
    """One LLM agent (master or subagent) with its own history and tools."""

    #: Whether this agent picks up queued user messages between LLM rounds.
    #: /ask forks set this to False so side questions never steal input
    #: meant for the main workflow.
    steering_enabled = True

    #: Interrupt scope this agent's chats observe and acknowledge. The agents
    #: of the workflow share runtime_state.interrupt (the target of ESC /
    #: Stop / send-now); an /ask fork gets a private scope, so it can neither
    #: consume a stop meant for the workflow nor count as a running chat.
    interrupt = runtime_state.interrupt

    def initialize(
        self,
        name: str,
        role: str,
        system_messages: list[dict],
        messages: list[dict],
        config: Configuration,
        tools: dict,
        parent_agent: str = None,
    ) -> None:
        """Bind the agent to a name/role/config/tool set and register it globally.

        Args:
            name: Agent name (``agent_NNN``).
            role: Role name (an ``agents/roles`` file stem).
            system_messages: System prompt blocks.
            messages: Initial conversation (empty, or restored history).
            config: The agent's configuration.
            tools: Tool registry entries the agent may call.
            parent_agent: Name of the agent that created it (None for the
                entry agent).

        Returns:
            None.
        """
        self.name = name
        self.role = role
        self.parent_agent = parent_agent
        self.config = config
        self.llm_provider = ChatCompletionsClient(
            api_base=config.api_base,
            api_key=config.api_key,
            model=config.model,
            system_prompt_in_message=config.system_prompt_in_message,
        )
        if config.system_prompt_in_message:
            messages = [dict(role="system", content=item["text"]) for item in system_messages] + messages

        self.session = Session(config=config, messages=messages, system_messages=system_messages, tools=tools)
        self._reset_prompt_usage()
        runtime_state.register_agent(self)

    def fork(self) -> "Agent":
        """Create a copy of this agent with a repaired snapshot of its history.

        Used to break recursive subagent call chains and for /ask: the fork
        can answer a nested question without corrupting the original agent's
        history.

        Returns:
            The registered fork.
        """
        with self.session.messages_lock:
            messages_copy = deepcopy(self.session.messages)
        messages_copy = fix_message_completion(messages_copy)
        system_messages = self.session.system_messages

        new_agent = Agent()
        new_agent.name = f"{self.name}-{alloc_new_fork_id()}"
        new_agent.role = self.role
        new_agent.parent_agent = self.parent_agent
        new_agent.config = self.config
        new_agent.llm_provider = self.llm_provider
        new_agent.interrupt = self.interrupt
        # The copied messages already carry the system prompt when it travels
        # as messages (initialize() put it there).

        new_agent.session = Session(
            config=self.config, messages=messages_copy, system_messages=system_messages, tools=self.session.tools
        )
        new_agent._reset_prompt_usage()
        runtime_state.register_agent(new_agent)
        return new_agent

    # ------------------------------------------------------------------
    # History bookkeeping
    # ------------------------------------------------------------------

    def write_history(self, message: dict) -> None:
        """Append one message (tagged with the agent name) to the raw history file."""
        message = copy(message)
        message["agent"] = self.name
        with open(self.session.config.history_raw_file, "a") as f:
            f.write(
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
                f"{json.dumps(message, indent=4, ensure_ascii=False)}\n"
            )
            f.flush()

    def _append_message(self, message: dict) -> None:
        """Append one message to the chat history and the raw history file."""
        self.session.messages.append(message)
        self.write_history(message)

    def add_assistant_message(self, content: str) -> None:
        """Append an assistant text message to the history."""
        self._append_message({"role": "assistant", "content": content})

    def add_user_message(self, content: str) -> None:
        """Append a user text message to the history."""
        self._append_message({"role": "user", "content": content})

    def _add_tool_result_message(self, tool_call, content: str) -> None:
        """Append the result message answering ``tool_call`` to the history."""
        self._append_message(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "content": content,
            }
        )

    # ------------------------------------------------------------------
    # Context size and compaction
    # ------------------------------------------------------------------

    def _reset_prompt_usage(self) -> None:
        """Forget the last reported prompt size (the message list was replaced).

        Returns:
            None.
        """
        #: Prompt tokens the provider reported for the last request, and how
        #: many messages that request carried.
        self.last_prompt_tokens: int | None = None
        self.last_prompt_message_count = 0

    def _estimate_prompt_tokens(self) -> int:
        """Estimate the prompt size of the next request.

        The last provider-reported prompt size is exact; only the messages
        appended since are estimated from their length. Without a report
        (first request, or right after a compaction) everything is estimated.

        Returns:
            The estimated prompt token count.
        """
        messages = self.session.messages
        if self.last_prompt_tokens is not None and self.last_prompt_message_count <= len(messages):
            return self.last_prompt_tokens + compaction.estimate_chars_tokens(messages[self.last_prompt_message_count:])
        payload = [messages, self.session.tools_schema]
        if not self.config.system_prompt_in_message:
            payload.append(self.session.system_messages)
        return compaction.estimate_chars_tokens(payload)

    def _replace_messages(self, messages: list[dict]) -> None:
        """Swap the whole conversation in place (the list object stays the same).

        Args:
            messages: The new conversation.

        Returns:
            None.
        """
        with self.session.messages_lock:
            self.session.messages[:] = messages

    async def _compact(self, reason: str):
        """Shrink the prompt: clear old tool results, then summarize if still needed.

        The system prompt and the most recent rounds are never touched. Tier
        1 (clearing large old tool results) ends the compaction when it brings
        the prompt down to half of the threshold; otherwise tier 2 summarizes
        the older conversation into one message.

        Args:
            reason: Why compaction runs (shown to the user).

        Yields:
            One ``context_compacted`` display event on success, or an
            ``error`` event when nothing could be compacted or the
            summarization failed (cleared results then stay cleared; the
            history is otherwise unchanged).
        """
        window = self.config.context_window_tokens
        target = compaction.compaction_threshold_tokens(window) // 2
        before = self._estimate_prompt_tokens()
        fixed_part = [message for message in self.session.messages if message.get("role") == "system"]
        fixed_part.append(self.session.tools_schema)
        if not self.config.system_prompt_in_message:
            fixed_part.append(self.session.system_messages)
        system_messages, older, tail = compaction.split_for_compaction(
            self.session.messages,
            compaction.tail_token_budget(window, compaction.estimate_chars_tokens(fixed_part)),
        )
        if not older:
            yield dict(type="error", content="Context compaction found nothing to compact.", agent_name=self.name)
            return

        info_print(f"{self.name}: compacting the context ({reason})...")
        cleared_older, replacements = compaction.clear_old_tool_results(
            older, self.config.history_raw_file, self.name
        )
        if replacements:
            self._replace_messages(system_messages + cleared_older + tail)
            self.write_history({compaction.CLEARED_RECORD_FIELD: replacements})
            self._reset_prompt_usage()
            after = self._estimate_prompt_tokens()
            if after <= target:
                yield dict(
                    type="context_compacted",
                    content=(
                        f"Context compacted ({reason}): {len(replacements)} large old tool results were replaced "
                        f"by pointers to the raw history (about {before // 1000}k -> {after // 1000}k prompt tokens). "
                        f"The full history stays in {self.config.history_raw_file}."
                    ),
                    agent_name=self.name,
                )
                return

        try:
            # The summarizer reads every tool result in its original form
            # (also those cleared by earlier compactions): it can distill them.
            originals = compaction.with_original_tool_results(older, self.config.history_raw_file, self.name)
            summary = await compaction.summarize(self.llm_provider, originals, window, self.interrupt.event)
        except RuntimeError as e:
            yield dict(type="error", content=f"Context compaction failed: {e}", agent_name=self.name)
            return

        summary_message = {
            "role": "user",
            "content": compaction.summary_message_content(summary, self.config.history_raw_file, self.name),
        }
        self._replace_messages(system_messages + [summary_message] + tail)
        # The record keeps the marker so a reloaded session resumes compacted.
        self.write_history(
            {**summary_message, compaction.SUMMARY_RECORD_FIELD: {"kept_recent_messages": len(tail)}}
        )
        self._reset_prompt_usage()
        after = self._estimate_prompt_tokens()
        cleared_note = f"{len(replacements)} large old tool results were cleared and " if replacements else ""
        yield dict(
            type="context_compacted",
            content=(
                f"Context compacted ({reason}): {cleared_note}{len(older)} earlier messages were summarized into one "
                f"message; the {len(tail)} most recent messages were kept verbatim "
                f"(about {before // 1000}k -> {after // 1000}k prompt tokens). The full history stays in "
                f"{self.config.history_raw_file}."
            ),
            agent_name=self.name,
        )

    # ------------------------------------------------------------------
    # Chat loop
    # ------------------------------------------------------------------

    async def chat(self, content: str, max_iters: int = 1000):
        """Run the chat loop for one user message.

        Yields display events (``response`` / ``tool_calling`` /
        ``tool_result`` / ``error`` / ``chat_interrupted`` / streaming parts)
        until the LLM produces a reply without tool calls, an error occurs,
        the user interrupts, or ``max_iters`` LLM rounds are exhausted.
        """
        self.add_user_message(content)

        # Chat activity is tracked so interrupt requests arriving while no
        # chat runs can be rejected (see request_chat_interrupt).
        self.interrupt.begin_chat()
        try:
            async for event in self._chat_loop(max_iters):
                yield event
        finally:
            self.interrupt.end_chat()

    async def _chat_loop(self, max_iters: int):
        """Run LLM rounds (steering, tools) until the turn completes.

        Args:
            max_iters: Upper bound of LLM rounds for one turn.
        """
        # Whether the previous round overflowed and was compacted (a second
        # overflow in a row cannot be fixed by compacting again).
        overflow_compacted = False
        for _ in range(max_iters):
            # Persistent-input steering: user messages typed while this agent
            # works are injected between LLM rounds. Only the innermost
            # chatting agent reaches this point, so interjections always land
            # in the conversation of the agent that is actually running.
            opt_session = runtime_state.session
            if opt_session is not None and self.steering_enabled:
                for interjection in opt_session.drain_pending_for_steering():
                    self.add_user_message(
                        "The user interjected the following instruction while you were working. "
                        "Prioritize it, respond to it, and then continue your current task.\n"
                        f"{interjection}"
                    )
                    opt_session.emit_user_message(interjection, agent_name=self.name)

            if self._estimate_prompt_tokens() > compaction.compaction_threshold_tokens(self.config.context_window_tokens):
                async for event in self._compact(
                    f"the prompt reached {compaction.COMPACTION_TRIGGER_RATIO:.0%} of the context window"
                ):
                    yield event

            response = None
            request_message_count = len(self.session.messages)
            async for event in self.llm_provider.complete(
                messages=self.session.messages,
                system_messages=self.session.system_messages,
                tools=self.session.tools_schema,
                max_tokens=self.session.config.max_tokens,
                interrupt_event=self.interrupt.event,
            ):
                if isinstance(event, LLMResponse):
                    response = event
                else:
                    yield event

            if response is None:
                yield dict(type="error", content="Failed to get response from the LLM provider.", agent_name=self.name)
                break

            if response.finish_reason == "context_overflow":
                # The estimate missed: compact now and retry this round. A
                # prompt that still overflows right after such a compaction
                # cannot shrink further, so that ends the turn with the error.
                compacted = False
                if not overflow_compacted:
                    async for event in self._compact("the provider rejected the prompt as too long"):
                        compacted = compacted or event["type"] == "context_compacted"
                        yield event
                if not compacted:
                    yield dict(type="error", content=response.content, agent_name=self.name)
                    break
                overflow_compacted = True
                continue
            overflow_compacted = False

            if response.usage and response.usage.get("prompt_tokens"):
                self.last_prompt_tokens = response.usage["prompt_tokens"]
                self.last_prompt_message_count = request_message_count

            if response.finish_reason == "error":
                yield dict(type="error", content=response.content, agent_name=self.name)
                break

            if response.finish_reason == "interrupted_by_user":
                clean_interrupt_states()
                info_print("System: Stopping the chat.")
                yield dict(
                    type="chat_interrupted",
                    content="The chat has been interrupted by the user. Stopping the chat.",
                    agent_name=self.name,
                )
                break

            # Record the assistant turn (with tool calls when present).
            assistant_message = {
                "role": "assistant",
                "content": response.content,
                "reasoning_content": response.reasoning_content,
            }
            if response.has_tool_calls:
                assistant_message["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in response.tool_calls
                ]
            self._append_message(assistant_message)

            if response.reasoning_content:
                yield dict(type="generated_reasoning_text", content=response.reasoning_content)

            answered_tool_call_ids = set()
            # Set when a tool marked "ends_turn" (SetTaskToFinish) succeeded.
            turn_ended = False
            try:
                if response.content:
                    yield dict(type="response", content=response.content, agent_name=self.name)

                if not response.has_tool_calls:
                    break

                for tool_call in response.tool_calls:
                    tool_instance = self.session.tools.get(tool_call.name)
                    if tool_instance is None:
                        info_print(f"Calling unsupported tool: {tool_call.name}.")
                        self._add_tool_result_message(tool_call, "Unsupported tool.")
                        answered_tool_call_ids.add(tool_call.id)
                        yield dict(
                            type="error",
                            content=f"Calling unsupported tool: {tool_call.name}",
                            name=tool_call.name,
                            tool_call_id=tool_call.id,
                            agent_name=self.name,
                        )
                        continue

                    try:
                        yield dict(
                            type="tool_calling",
                            name=tool_call.name,
                            tool_call_id=tool_call.id,
                            arguments=tool_call.arguments,
                            content=_describe_tool_call(tool_call),
                            agent_name=self.name,
                        )

                        # Detect profilings triggered inside this tool call so the
                        # UI can attach PerfView links to the result.
                        old_profiling_ids = set(runtime_state.profiling_results.keys())
                        result = await tool_instance["execution_function"](
                            **tool_call.arguments, host_agent=self, tool_call_id=tool_call.id
                        )
                        added_profiling_ids = sorted(set(runtime_state.profiling_results.keys()) - old_profiling_ids)

                        tool_result_event = dict(
                            type="tool_result",
                            name=tool_call.name,
                            tool_call_id=tool_call.id,
                            content=result,
                            agent_name=self.name,
                        )
                        if added_profiling_ids and tool_call.name not in ["CallSubAgent"]:
                            tool_result_event["profiling_list"] = [
                                {
                                    "id": profiling_id,
                                    "latency_ms": runtime_state.profiling_results[profiling_id]["model_latency_ms"],
                                    "is_subgraph_profiling": runtime_state.profiling_results[profiling_id]["is_subgraph_profiling"],
                                    "purpose": runtime_state.profiling_results[profiling_id]["purpose"],
                                }
                                for profiling_id in added_profiling_ids
                            ]
                        yield tool_result_event
                        turn_ended = turn_ended or bool(tool_instance.get("ends_turn"))
                    except Exception as e:
                        print_exception()
                        result = f"Error to call the tool {tool_call.name}: {e}"
                        yield dict(
                            type="error", content=result, name=tool_call.name, tool_call_id=tool_call.id, agent_name=self.name
                        )

                    self._add_tool_result_message(tool_call, result)
                    answered_tool_call_ids.add(tool_call.id)
            except Exception as e:
                print_exception()
                yield dict(
                    type="error",
                    content=f"Error to call the tool {tool_call.name}: {e}",
                    name=tool_call.name,
                    tool_call_id=tool_call.id,
                    agent_name=self.name,
                )
            finally:
                # Keep the message sequence valid: every tool call needs a result,
                # even the ones skipped because of an interrupt/exception.
                for tool_call in response.tool_calls:
                    if tool_call.id in answered_tool_call_ids:
                        continue

                    if self.session.tools.get(tool_call.name) is None:
                        info_print(f"Calling unsupported tool: {tool_call.name}.")
                        self._add_tool_result_message(tool_call, "Unsupported tool.")
                    else:
                        self._add_tool_result_message(tool_call, "(Error: User cancelled the tool call.)")

                if self.interrupt.requested:
                    clean_interrupt_states()
                    yield dict(
                        type="chat_interrupted",
                        content="The chat has been interrupted by the user. Stopping the chat.",
                        agent_name=self.name,
                    )
                    info_print("System: Stopping the chat.")
                    break

            # A tool that ends the turn (SetTaskToFinish) was the turn's last
            # act: feeding its result back to the LLM would only make it
            # repeat its final report. The call and its result stay in the
            # history, so the next user message continues normally.
            if turn_ended:
                break
