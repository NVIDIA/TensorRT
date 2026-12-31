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

"""The optimization session.

An :class:`OptimizationSession` runs the whole agent workflow on a background
thread: it prepares the session folder, loads the profiling config and example
database, builds (or restores) the agents, and then relays messages between the
front-end (web or terminal, via the pending-message queue and ``outbuffer``) and the
agents. It also implements all session-scoped tools (subagent management,
file IO, example management, plugin compilation).
"""

import asyncio
import json
import os
import re
import threading
import time
from copy import copy as shallow_copy
from copy import deepcopy
from datetime import datetime
from queue import Queue
from typing import Any

from functions.parse_history import parse_history
from perf_agent import compaction, repo_path, runtime_state
from perf_agent.agent import Agent, clean_interrupt_states
from perf_agent.agent import Session as AgentChatSession
from perf_agent.config import (
    Configuration,
    shell_permissive_from_env,
    is_remote_profiling,
    llm_token_limits_from_env,
    parse_profiling_description,
    validate_profiling_config,
)
from perf_agent.console import info_print, print_exception, print_status_panel, print_summary
from perf_agent.definitions import AgentDefinitionManager, format_runtime_environment
from perf_agent.environment import AgentEnvironment
from perf_agent.example_store import ExampleStore
from perf_agent.examples import Example
from perf_agent.history import fix_message_completion
from perf_agent.ids import alloc_new_plugin_id, alloc_new_session_agent_id, reserve_session_agent_ids
from perf_agent.network import resolve_example_server
from perf_agent.platforms import resolve_platform_suffix
from perf_agent.plugin_compiler import compile_plugin
from perf_agent.shell import contains_rm_command, run_captured_command
from perf_agent.tools import build_tool_registry

#: Maximum number of lines LoadTextFile returns per call.
LOAD_TEXT_FILE_MAX_LINES = 300

#: Raw-history field of the record written when an agent is created
#: (``{"role": ..., "parent": ...}``); ``--load-session`` rebuilds every
#: agent from these records.
AGENT_CREATED_RECORD_FIELD = "agent_created"

#: An answer that approves a guarded shell command: one of these words (or
#: Chinese approval) at the start of the reply. Anything else blocks it.
SHELL_APPROVAL_PATTERN = re.compile(r"^\s*(yes|y|ok|okay|allow|approve|approved|confirm|confirmed|sure|go ahead|run it|确认|同意|允许|可以|好的?|是的?)(?![a-z])", re.IGNORECASE)

#: Appended to every restored agent's history on ``--load-session``.
RESUMED_SESSION_NOTE = (
    "The current session is a historical session loaded from {folder}. All messages above are history, so "
    "you may only refer to their content. Environments, their variables and plugin IDs used in those "
    "messages no longer exist; files on disk (models, reports, workspace files) are still there."
)

#: Tools a read-only /ask fork keeps (inspection only, no state changes).
ASK_READONLY_TOOL_NAMES = ("ExecutePythonCodeInEnv", "LoadTextFile", "LoadExampleContent")

#: Read-only contract prepended to every /ask question.
ASK_CONTRACT = (
    "You are a TEMPORARY READ-ONLY fork of this agent, created to answer one side "
    "question in parallel while the original agent keeps working. Your code runs in "
    "private snapshots of the environments: variables you create or rebind stay in "
    "your snapshot and vanish after your answer, so name them freely. The objects in "
    "a snapshot are shared with the running agent, though: never modify them in place "
    "(no appends, item or attribute assignments, model edits) - copy first if you need "
    "a changed version. Do not run profiling or anything else with side effects outside "
    "Python (files, devices). Answer the question directly and concisely, then stop."
    "\n\nQuestion:\n{question}"
)

class OptimizationSession(threading.Thread):
    """One end-to-end optimization run driven by user messages."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        #: Pending user messages (Claude-Code-style persistent input): the
        #: user can type at ANY time; messages wait here until the running
        #: agent picks them up (between LLM rounds) or an agent asks for a
        #: reply. Guarded by _pending_condition.
        self._pending_messages: list[dict] = []
        #: True while some agent is blocked in get_user_reply waiting for
        #: input; interrupt requests are pointless (and poisonous) then.
        self.awaiting_user_reply = False
        #: Messages promoted by 'send now': consumed before the queue.
        #: Bare strings on purpose - unlike _pending_messages they are already
        #: committed to delivery, invisible to the UI and need no ids.
        self._priority_messages: list[str] = []
        self._pending_condition = threading.Condition()
        self._pending_id_counter = 0
        #: The question an agent is waiting on (AskUser), or None. Holds the
        #: asking agent, the pending-id floor (only messages submitted after
        #: the question answer it) and whether the user canceled it.
        #: Guarded by _pending_condition.
        self._open_question: dict | None = None
        #: Display events waiting to be shown by the front-end.
        self.outbuffer: Queue = Queue()
        #: All display events so far (replayed to newly connected web clients).
        self.history_messages: list[dict] = []
        #: Stack of agents currently answering (for subagent loop detection).
        self.agent_calling_stack: list[Agent] = []
        #: Display events of all /ask conversations (kept apart from the main
        #: history; replayed to reconnecting web clients, never exported).
        self.ask_messages: list[dict] = []
        self._ask_lock = threading.Lock()
        #: The last failed display-history write (None while writes succeed).
        self._display_write_error: OSError | None = None
        self._ask_counter = 0
        self.config: Configuration | None = None
        self.start()

    def run(self):
        """Thread entry point: run the async main loop to completion.

        A failure that escapes the main loop ends the session; it is printed
        and shown in the UI instead of letting the thread die silently while
        the front-end keeps accepting messages.

        Returns:
            None.
        """
        try:
            asyncio.run(self.main_loop(self.args))
        except Exception as e:
            print_exception()
            self.outbuffer.put(dict(type="error", content=f"The session stopped: {type(e).__name__}: {e}", agent_name="system"))

    # ------------------------------------------------------------------
    # Front-end message buffers
    # ------------------------------------------------------------------

    def _record_message(self, item: dict, role: str) -> None:
        """Stamp, persist and remember a display message."""
        item["id"] = len(self.history_messages)
        item["time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        item["role"] = role
        self.history_messages.append(item)
        self._append_display_record(self.config.history_show_file, item)

    def _append_display_record(self, path: str, item: dict) -> None:
        """Append one display event to a display-history file.

        The file only records what the UI shows, so a failed write (e.g. a
        full disk) must not stop the event from being shown: it is reported
        once as a live warning and writing resumes when it works again.

        Args:
            path: The history file (``history-show.jsonl`` / ``ask-history.jsonl``).
            item: The stamped display event.
        """
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"{item['time']} {json.dumps(item, indent=4, ensure_ascii=False)}\n")
            self._display_write_error = None
        except OSError as e:
            if self._display_write_error is None:
                self.outbuffer.put(
                    dict(
                        type="error",
                        content=f"Could not write {os.path.basename(path)} ({e}); "
                        "events are still shown but missing from the history file.",
                        agent_name="system",
                    )
                )
            self._display_write_error = e

    #: Display-only event types that are forwarded live but never persisted.
    TRANSIENT_EVENT_TYPES = ("generated_text_part", "input_queue", "agents_update")

    def put_to_outbuffer(self, item: dict) -> None:
        """Publish a display event to the front-end.

        Transient events (:data:`TRANSIENT_EVENT_TYPES`: streaming fragments,
        input-queue snapshots, agent-list updates) are forwarded live but
        never persisted; delivered user messages are recorded with role
        ``user`` so history replay shows them correctly.
        """
        if item.get("type") not in self.TRANSIENT_EVENT_TYPES:
            role = "user" if item.get("type") == "user_message" else "assistant"
            self._record_message(item, role=role)
        self.outbuffer.put(item)

    # ------------------------------------------------------------------
    # Parallel read-only questions (/ask)
    # ------------------------------------------------------------------

    def _emit_ask(self, item: dict) -> None:
        """Publish one /ask display event.

        Ask events bypass the main history entirely: they are stored in
        ``ask-history.jsonl`` (and the in-memory ``ask_messages`` list for
        web replay) and forwarded live on the outbuffer.

        Args:
            item: The ask event (type ``ask_message`` / ``ask_finished``).
        """
        item["time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._ask_lock:
            self.ask_messages.append(item)
            # During the boot window the session folder may not exist yet;
            # the event still reaches the UI and the in-memory history.
            if self.config is not None:
                self._append_display_record(os.path.join(self.config.session_folder, "ask-history.jsonl"), item)
        self.outbuffer.put(item)

    def _reject_ask(self, message: str) -> str:
        """Surface an ask validation error inside the ask window.

        Args:
            message: The error text.

        Returns:
            The same message (also the caller's return value).
        """
        self._emit_ask(dict(type="ask_message", ask_id=0, role="error", agent_name="system", content=message))
        return message

    def start_ask(self, agent_id: int, question: str) -> str | None:
        """Ask a read-only side question to a fork of ``agent_<id>``.

        The target agent is forked (history snapshot), restricted to
        inspection-only tools, given the read-only contract and run on its
        own thread in parallel with the main workflow. Its code runs in
        private environment snapshots (:meth:`AgentEnvironment.private_snapshot`),
        never waiting for the workflow's running execution. The fork and its
        snapshots are deleted as soon as its answer arrives.

        Args:
            agent_id: Numeric agent id (1 -> agent_001).
            question: The free-text question.

        Returns:
            An error string, or None when the ask was started.
        """
        if self.config is None:
            return self._reject_ask("The session is still starting; try again in a moment.")

        agent_name = f"agent_{agent_id:03d}"
        target = runtime_state.get_agent(agent_name)
        if target is None:
            known = ", ".join(sorted(name for name in list(runtime_state.agents) if "-fork" not in name)) or "none"
            return self._reject_ask(f"Agent {agent_name} not found (available: {known}).")
        question = (question or "").strip()
        if not question:
            return self._reject_ask("Empty question.")

        try:
            fork = target.fork()
            # The fork keeps its raw history in a separate file and only gets
            # inspection tools; it must never pick up queued user messages
            # meant for the main workflow.
            fork_config = shallow_copy(fork.config)
            fork_config.history_raw_file = os.path.join(self.config.session_folder, "ask-history-raw.jsonl")
            fork.config = fork_config
            fork.steering_enabled = False
            # ESC / Stop / send-now target the workflow: the side question
            # gets its own interrupt scope so it never consumes them.
            fork.interrupt = runtime_state.InterruptState()
            readonly_tools = {k: v for k, v in fork.session.tools.items() if k in ASK_READONLY_TOOL_NAMES}
            # Code runs in private snapshots (taken on first use of each
            # environment), so the side question neither waits for the agent's
            # running execution nor lets its cleanup touch the agent's namespace.
            snapshots: dict[str, AgentEnvironment] = {}

            async def execute_in_snapshot(name: str, code: str, **kwargs: Any) -> str:
                """Tool: ExecutePythonCodeInEnv for the fork, in a private snapshot.

                Args:
                    name: The environment the fork asked for.
                    code: Python source to execute.
                    **kwargs: Extra tool-call fields (host_agent; unused).

                Returns:
                    The execution output.
                """
                if name not in snapshots:
                    snapshots[name] = AgentEnvironment.private_snapshot(name)
                return snapshots[name].execute_python_code(code)

            readonly_tools["ExecutePythonCodeInEnv"] = {
                **readonly_tools["ExecutePythonCodeInEnv"],
                "execution_function": execute_in_snapshot,
            }
            fork.session = AgentChatSession(
                config=fork_config,
                messages=fork.session.messages,
                system_messages=fork.session.system_messages,
                tools=readonly_tools,
            )
        except Exception as e:
            # A failed fork must never kill the caller (input loop / ws).
            return self._reject_ask(f"Failed to fork {agent_name}: {e}")

        with self._ask_lock:
            self._ask_counter += 1
            ask_id = self._ask_counter

        self._emit_ask(dict(type="ask_message", ask_id=ask_id, role="user", agent_name=agent_name, content=question))

        async def _consume() -> None:
            async for response in fork.chat(ASK_CONTRACT.format(question=question)):
                event_type = response["type"]
                if event_type in ("generated_text_part", "generated_reasoning_text"):
                    continue
                if event_type == "tool_calling":
                    self._emit_ask(
                        dict(type="ask_message", ask_id=ask_id, role="tool", agent_name=fork.name,
                             name=response.get("name", ""), content=response.get("content", ""))
                    )
                elif event_type in ("response", "error", "chat_interrupted"):
                    self._emit_ask(
                        dict(type="ask_message", ask_id=ask_id,
                             role="error" if event_type != "response" else "assistant",
                             agent_name=fork.name, content=response.get("content", ""))
                    )

        def _worker() -> None:
            try:
                asyncio.run(_consume())
            except Exception as e:
                self._emit_ask(dict(type="ask_message", ask_id=ask_id, role="error", agent_name=fork.name, content=str(e)))
            finally:
                # Every ask forks a fresh agent; release it (and the
                # environment snapshots it used) once answered.
                for snapshot in snapshots.values():
                    snapshot.dispose()
                runtime_state.unregister_agent(fork.name)
                self._emit_ask(dict(type="ask_finished", ask_id=ask_id, agent_name=fork.name, content="fork released"))

        threading.Thread(target=_worker, daemon=True, name=f"ask-{ask_id}").start()
        return None

    # ------------------------------------------------------------------
    # Pending user-message queue (persistent input)
    # ------------------------------------------------------------------

    def _broadcast_input_queue(self) -> None:
        """Publish the current pending-queue snapshot (transient event).

        The event is enqueued while still holding the queue lock, so two
        racing broadcasts can never reach the clients in reverse order
        (a stale snapshot would leave a ghost chip rendered).
        """
        with self._pending_condition:
            items = [dict(id=m["id"], content=m["content"]) for m in self._pending_messages]
            # IO-free under the lock ONLY because input_queue is in
            # TRANSIENT_EVENT_TYPES (never written to the history file).
            self.put_to_outbuffer(dict(type="input_queue", items=items, agent_name="system"))

    def broadcast_agents(self) -> None:
        """Publish the current list of running agents (transient event)."""
        names = sorted(name for name in list(runtime_state.agents) if "-fork" not in name)
        self.put_to_outbuffer(dict(type="agents_update", agents=names, agent_name="system"))

    def submit_user_message(self, content: str) -> None:
        """Accept a user message at any time.

        The message is appended to the pending queue; a blocked
        :meth:`get_user_reply` wakes up and consumes it immediately, and a
        running agent picks it up between LLM rounds (steering).

        Args:
            content: The user's message text.
        """
        with self._pending_condition:
            self._pending_id_counter += 1
            self._pending_messages.append(dict(id=self._pending_id_counter, content=str(content)))
            self._pending_condition.notify_all()
        self._broadcast_input_queue()

    def withdraw_last_pending(self) -> str | None:
        """Remove and return the newest pending message (terminal ESC recall).

        Returns:
            The withdrawn message text, or None when the queue is empty.
        """
        with self._pending_condition:
            if not self._pending_messages:
                return None
            content = self._pending_messages.pop()["content"]
        self._broadcast_input_queue()
        return content

    def remove_pending(self, message_id: int) -> bool:
        """Delete one pending message by id (web queue control).

        Args:
            message_id: Id from the ``input_queue`` snapshot.

        Returns:
            Whether a message was removed.
        """
        with self._pending_condition:
            before = len(self._pending_messages)
            self._pending_messages = [m for m in self._pending_messages if m["id"] != message_id]
            removed = len(self._pending_messages) != before
        if removed:
            self._broadcast_input_queue()
        return removed

    def send_pending_now(self, message_id: int) -> bool:
        """'Send now': pull one message out of the queue into the priority slot.

        The message disappears from the queue immediately; the caller
        interrupts the running agent and the priority slot is consumed
        before anything else by :meth:`get_user_reply` (and by steering,
        as a fallback when the interrupt races the end of the operation).

        Args:
            message_id: Id from the ``input_queue`` snapshot.

        Returns:
            Whether the message was found and promoted.
        """
        with self._pending_condition:
            for index, message in enumerate(self._pending_messages):
                if message["id"] == message_id:
                    self._priority_messages.append(self._pending_messages.pop(index)["content"])
                    promoted = True
                    self._pending_condition.notify_all()
                    break
            else:
                promoted = False
        if promoted:
            self._broadcast_input_queue()
        return promoted

    def drain_pending_for_steering(self) -> list[str]:
        """Pop every pending message for injection into the running chat.

        Called by the innermost chatting agent between LLM rounds; each
        returned message must be displayed via :meth:`emit_user_message` by
        the caller at its injection point.

        Returns:
            The drained message texts (possibly empty).
        """
        with self._pending_condition:
            drained = self._priority_messages + [m["content"] for m in self._pending_messages]
            self._priority_messages = []
            self._pending_messages = []
        if drained:
            self._broadcast_input_queue()
        return drained

    def emit_user_message(self, content: str, agent_name: str, answers_tool_call_id: str = "") -> None:
        """Display and persist one delivered user message.

        Args:
            content: The user's message text.
            agent_name: The agent the message was delivered to.
            answers_tool_call_id: The tool call whose question this message
                answers ("" for an ordinary message).
        """
        event = dict(type="user_message", content=content, agent_name=agent_name)
        if answers_tool_call_id:
            event["tool_call_id"] = answers_tool_call_id
        self.put_to_outbuffer(event)

    def ask_user(self, agent_name: str, tool_call_id: str, note: str = "") -> str | None:
        """Wait for the user to answer the question a tool call asks.

        The question belongs to the tool call (its display shows it); the
        ``user_question`` event marks that call as waiting for the answer
        and carries only what the call's display does not show. Only a
        message submitted after the question appears (or one the user
        promotes with 'send now') answers it; messages queued before stay
        queued for normal delivery. ESC / Stop cancel the question instead
        of interrupting the chat (see :meth:`cancel_open_question`).

        Args:
            agent_name: The asking agent; the answer goes back to it.
            tool_call_id: The tool call that asks.
            note: Markdown shown with the question beyond the tool call's
                own display ("" when the call shows the whole question).

        Returns:
            The user's answer, or None when the user canceled the question.
        """
        with self._pending_condition:
            self._open_question = dict(agent_name=agent_name, floor=self._pending_id_counter, canceled=False)
        self.put_to_outbuffer(dict(type="user_question", content=note, agent_name=agent_name, tool_call_id=tool_call_id))
        with self._pending_condition:
            question_state = self._open_question
            answer = None
            while True:
                if self._priority_messages:
                    answer = self._priority_messages.pop(0)
                    break
                fresh = [m for m in self._pending_messages if m["id"] > question_state["floor"]]
                if fresh:
                    self._pending_messages.remove(fresh[0])
                    answer = fresh[0]["content"]
                    break
                if question_state["canceled"]:
                    break
                self._pending_condition.wait()
            self._open_question = None
        self._broadcast_input_queue()
        if answer is None:
            self.put_to_outbuffer(
                dict(
                    type="question_canceled",
                    content="The user canceled the question.",
                    agent_name=agent_name,
                    tool_call_id=tool_call_id,
                )
            )
            return None
        self.emit_user_message(answer, agent_name, answers_tool_call_id=tool_call_id)
        return answer

    def cancel_open_question(self) -> bool:
        """Cancel the question an agent is waiting on (ESC / Stop while it is shown).

        Returns:
            True when a question was open (it ends canceled, unless an answer
            arrived at the same moment), False when there is none.
        """
        with self._pending_condition:
            if self._open_question is None:
                return False
            self._open_question["canceled"] = True
            self._pending_condition.notify_all()
            return True

    def get_user_reply(self, agent_name: str) -> str:
        """Return the next user message, blocking until one is available.

        Consumes the pending queue first; only when it is empty a
        ``waiting_for_user_input`` event is emitted and the call blocks until
        the user submits a message.

        Args:
            agent_name: The agent asking for input (used in display events).

        Returns:
            The user's message text.
        """
        with self._pending_condition:
            if not self._priority_messages and not self._pending_messages:
                self.awaiting_user_reply = True
                self.put_to_outbuffer(
                    dict(type="waiting_for_user_input", content="Waiting for user input", agent_name=agent_name)
                )
                while not self._priority_messages and not self._pending_messages:
                    self._pending_condition.wait()
                self.awaiting_user_reply = False
            if self._priority_messages:
                content = self._priority_messages.pop(0)
            else:
                content = self._pending_messages.pop(0)["content"]
        self._broadcast_input_queue()
        # A reply was just obtained, so any pending interrupt targets an
        # operation that has already ended; left set, it would instantly
        # abort the chat this reply is about to start. This is the single
        # consumption boundary (main relay and CallSubAgent waits never
        # overlap), so clearing here is race-safe.
        if runtime_state.interrupt.requested:
            clean_interrupt_states()
        self.emit_user_message(content, agent_name)
        return content

    # ------------------------------------------------------------------
    # Session-scoped tools
    # ------------------------------------------------------------------

    async def LoadTextFile(self, path: str, line_start: int, num_lines: int, *, host_agent: Agent, **kwargs: Any) -> str:
        """Tool: read up to ``LOAD_TEXT_FILE_MAX_LINES`` lines of a text file."""
        try:
            num_lines = max(min(num_lines, LOAD_TEXT_FILE_MAX_LINES), 1)
            line_start = max(line_start, 0)
            with open(path, "r", encoding="utf-8") as f:
                lines = [line.rstrip("\n") for line in f.readlines()]
                line_end = min(line_start + num_lines, len(lines))
                return "\n".join(lines[line_start:line_end])
        except Exception as e:
            return f"Failed to load the file: {path}. Error: {e}"

    def _spawn_agent(self, name: str, role: str, parent: str | None, base_env_name: str, messages: list[dict]) -> Agent:
        """Create an agent of ``role`` (new, or restored with its history).

        Args:
            name: Agent name (``agent_NNN``); also names its session subfolder.
            role: Role name from the definition manager.
            parent: Name of the creating agent (None for the entry agent).
            base_env_name: Environment the agent starts working in.
            messages: Initial conversation (empty for a new agent).

        Returns:
            The registered agent.
        """
        config = deepcopy(self.config)
        config.session_agent_id = name
        config.workspace_folder = os.path.join(config.session_folder, name, "workspace")
        config.profiling_folder = os.path.join(config.session_folder, name)
        os.makedirs(config.workspace_folder, exist_ok=True)

        definition = self.agent_definition_manager.get_agent_definition(role)
        header = [
            f"- Your current agent name is: {name}",
            f"- Your role is: {role}",
            f"- The major operating environment name is: {base_env_name}",
            f"- Your current workspace directory is: {config.workspace_folder}",
            f"- Running mode: {self.args.mode}",
        ]
        if parent is not None:
            header.append(f"- Your leader agent is: {parent}")
        system_prompt = definition["content"] + format_runtime_environment(header, config.profiling_environment)

        agent = Agent()
        agent.initialize(
            name=name,
            role=role,
            system_messages=[{"type": "text", "text": system_prompt}],
            messages=messages,
            config=config,
            tools=definition["tools"],
            parent_agent=parent,
        )
        return agent

    def _record_agent_created(self, agent: Agent) -> None:
        """Write the creation record ``--load-session`` rebuilds the agent from.

        Args:
            agent: The newly created agent.

        Returns:
            None.
        """
        agent.write_history({AGENT_CREATED_RECORD_FIELD: {"role": agent.role, "parent": agent.parent_agent}})

    def _restore_agents(self, records: list[dict], base_env_name: str, folder: str) -> list[Agent]:
        """Rebuild every agent of a saved session with its (compacted) history.

        Args:
            records: All raw-history records of the session, in file order.
            base_env_name: The fresh environment restored agents start in
                (environments themselves are not persisted).
            folder: The loaded session folder (named in the resume note).

        Returns:
            The restored agents in creation order (the entry agent first).

        Raises:
            RuntimeError: When the history has no agent creation records or
                names a role that no longer exists.
        """
        created = [(record["agent"], record[AGENT_CREATED_RECORD_FIELD]) for record in records if AGENT_CREATED_RECORD_FIELD in record]
        if not created:
            raise RuntimeError(f"{folder} has no agent creation records; it cannot be resumed.")
        unknown = sorted({meta["role"] for _, meta in created} - set(self.agent_definition_manager.agent_definitions))
        if unknown:
            raise RuntimeError(
                f"{folder} uses agent roles that no longer exist ({', '.join(unknown)}); it cannot be resumed."
            )

        agents = []
        for name, meta in created:
            agent_records = [
                {key: value for key, value in record.items() if key != "agent"}
                for record in records
                if record.get("agent") == name and AGENT_CREATED_RECORD_FIELD not in record
            ]
            messages = fix_message_completion(compaction.restore_compacted_history(agent_records))
            messages.append({"role": "user", "content": RESUMED_SESSION_NOTE.format(folder=folder)})
            agents.append(self._spawn_agent(name, meta["role"], meta["parent"], base_env_name, messages))
            info_print(f"Restored {name} ({meta['role']}) with {len(messages)} messages.")
        reserve_session_agent_ids(max(int(name.rsplit("_", 1)[1]) for name, _ in created))
        return agents

    async def CreateNewSubagent(self, base_env_name: str, role: str, *, host_agent: Agent, **kwargs: Any) -> str:
        """Tool: create a subagent of one of the roles the caller may delegate to.

        Args:
            base_env_name: Environment the subagent starts working in.
            role: Role of the new subagent; must be in the caller's
                ``subagents`` list.
            host_agent: The calling agent.
            **kwargs: Extra tool-call fields (unused).

        Returns:
            The tool result naming the new subagent, or an error message.
        """
        allowed = self.agent_definition_manager.agent_definitions[host_agent.role]["subagents"]
        if not allowed:
            return f"Error: a {host_agent.role} agent cannot create subagents."
        if role not in allowed:
            return f"Error: a {host_agent.role} agent cannot create a {role} subagent; allowed roles: {', '.join(allowed)}."

        subagent = self._spawn_agent(alloc_new_session_agent_id(), role, host_agent.name, base_env_name, [])
        self._record_agent_created(subagent)
        self.broadcast_agents()
        return f"Successfully created a new {role} subagent. Its name is {subagent.name}."

    async def CallSubAgent(self, agent_name: str, action: str, *, host_agent: Agent, **kwargs: Any) -> str:
        """Tool: forward an instruction/question to a subagent and relay its answer.

        Recursive calls (a subagent that is already on the calling stack) are
        served by a temporary fork so the original history is not corrupted.
        A user interrupt while the subagent works switches the loop into
        interactive mode: the user talks to the subagent directly, and the
        first turn that completes without another interrupt hands control
        back to the leader agent.
        """
        if agent_name not in runtime_state.agents:
            return f"Agent {agent_name} not found."

        if agent_name == host_agent.name:
            return "Error: Sending a question to yourself is not permitted."

        has_loop_calling = any(agent.name == agent_name for agent in self.agent_calling_stack)
        subagent: Agent = runtime_state.agents[agent_name]

        if has_loop_calling:
            info_print(f"Loop calling detected. Forking the subagent {subagent.name}...")
            subagent = subagent.fork()
            agent_name = subagent.name
            subagent.add_user_message(
                f"You are a forked subagent of the agent {host_agent.name}. Your name is {subagent.name}."
            )
            info_print(f"Forked the subagent {subagent.name}.")

        action = f"The following is the instruction / question from the leader agent '{host_agent.name}'.\n\n{action}"
        last_response = ""

        self.agent_calling_stack.append(subagent)
        try:
            # A chat turn that completes without a user interrupt IS the end of
            # the sub-call: control returns to the leader agent automatically and
            # last_response (the turn's final message) is its answer. When the
            # user interrupts, their next message becomes a fresh turn for the
            # subagent; casual mid-run interjections never interrupt at all -
            # they are steered into the running conversation between LLM rounds
            # (see Agent._chat_loop).
            while True:
                interrupted_this_turn = False

                async for response in subagent.chat(action):
                    if response["type"] == "chat_interrupted":
                        subagent.add_user_message("The user has interrupted the chat.")
                        interrupted_this_turn = True
                    elif response["type"] in ["generated_text_part", "context_compacted"]:
                        pass
                    else:
                        last_response = response["content"]

                    response.update({"agent_name": agent_name})
                    self.put_to_outbuffer(response)

                if not interrupted_this_turn:
                    break

                user_reply = self.get_user_reply(subagent.name)
                action = (
                    "The user (not your leader agent) sent this message. Respond to it, then continue "
                    f"your original task.\n{user_reply}"
                )
        finally:
            # Released however the call ends - a failed turn (see the relay
            # loop) must not leave a stale entry behind.
            self.agent_calling_stack.pop()
            if has_loop_calling:
                # The fork was temporary; drop it once the nested call ends.
                runtime_state.unregister_agent(subagent.name)

        return last_response

    async def CloneEnvironment(self, base_env_name: str, description: str, *, host_agent: Agent, **kwargs: Any) -> str:
        """Tool: clone an environment together with its variables.

        Args:
            base_env_name: Environment to clone.
            description: Description of the new environment.
            host_agent: The calling agent (unused).
            **kwargs: Extra tool-call fields (unused).

        Returns:
            The tool result naming the new environment.
        """
        env_for_subagent, shared = await AgentEnvironment.clone(base_env_name, description)
        copied_names = ", ".join(sorted(env_for_subagent.runtime_variable_names())) or "none"
        result = (
            f"Successfully cloned the environment {base_env_name}: the new environment is "
            f"{env_for_subagent.name}, starting with a deep copy of every variable created in it ({copied_names})."
        )
        if shared:
            result += f" Shared with the source instead of deep-copied (cannot be deep-copied): {', '.join(shared)}."
        return result

    async def WriteTextFile(self, path: str, type: str, content: str, *, host_agent: Agent, **kwargs: Any) -> str:
        """Tool: write text content to a file."""
        if type not in ["text", "markdown", "code"]:
            return f"Error: Invalid file type: {type}. Now we have the following types: text, markdown, code."

        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return "Successfully write text to the file."

    async def WriteExample(self, is_trt_specific: bool, name: str, short_description: str, content: str, *, host_agent: Agent, **kwargs: Any) -> str:
        """Tool: store a new optimization example (server first, local always)."""
        full_name = self.example_store.write(is_trt_specific, name, short_description, content)
        return f"Successfully write the example: {full_name}."

    async def LoadExampleContent(self, name: str, *, host_agent: Agent, **kwargs: Any) -> str:
        """Tool: return the full content of an example by name."""
        content = self.example_store.get_content(name)
        return f"Error: Example {name} not found." if content is None else content

    async def AskUser(self, question: str, *, host_agent: Agent, tool_call_id: str, **kwargs: Any) -> str:
        """Tool: ask the user a question and wait for the answer.

        Args:
            question: The question (markdown); the tool call's display shows it.
            host_agent: The asking agent.
            tool_call_id: This tool call's id.
            **kwargs: Extra tool-call fields (unused).

        Returns:
            The tool result: the user's answer, or a note that the user
            canceled the question.
        """
        answer = self.ask_user(host_agent.name, tool_call_id)
        if answer is None:
            return (
                "The user canceled the question without answering. Do not ask it again; continue with the "
                "most conservative choice (skip anything that needed the confirmation) and mention it in your report."
            )
        return f"The user answered:\n{answer}"

    async def RunBash(
        self, command: str, timeout_seconds: int = 300, *, host_agent: Agent, tool_call_id: str, **kwargs: Any
    ) -> str:
        """Tool: run a bash command line in the agent's workspace.

        A command that runs ``rm`` needs the user's explicit approval (asked
        like AskUser) unless PERF_AGENT_SHELL_PERMISSIVE is set; a refusal,
        any other answer or a canceled question blocks it.

        Args:
            command: The bash command line.
            timeout_seconds: Maximum runtime before the command is killed.
            host_agent: The calling agent.
            tool_call_id: This tool call's id (the approval question belongs to it).
            **kwargs: Extra tool-call fields (unused).

        Returns:
            The exit status and the combined output, or why the command was
            not run.
        """
        if contains_rm_command(command) and not shell_permissive_from_env():
            answer = self.ask_user(
                host_agent.name,
                tool_call_id,
                "**This command deletes files.** Reply **yes** to allow it. Any other answer (or Stop) blocks it.",
            )
            if answer is None or not SHELL_APPROVAL_PATTERN.match(answer):
                reply = "canceled the question" if answer is None else f"answered: {answer}"
                return f"Not run: the command deletes files and the user did not approve it (the user {reply})."
        os.makedirs(host_agent.config.workspace_folder, exist_ok=True)
        result, output = await asyncio.to_thread(
            run_captured_command, command, float(timeout_seconds), host_agent.config.workspace_folder
        )
        if result.timed_out:
            status = f"killed after the {timeout_seconds}s timeout"
        elif result.success:
            status = "exit status 0"
        else:
            code = re.search(r"code: (-?\d+)", result.error_message)
            status = f"exit status {code.group(1)}" if code else result.error_message
        return f"[{status}]\n{output}" if output else f"[{status}] (no output)"

    async def SetTaskToFinish(self, is_normal: bool, summary: str, *, host_agent: Agent, **kwargs: Any) -> str:
        """Tool: finish the task and show the final report to the user.

        Args:
            is_normal: Whether the task finished normally.
            summary: The final report for the user (markdown).
            host_agent: The calling agent.
            **kwargs: Extra tool-call fields (unused).

        Returns:
            The tool result.
        """
        task_duration = (time.time() - self.task_start_time) / 60.0
        status = ("The task has finished." if is_normal else "The task ended due to an exception.") + (
            f" Total duration: {task_duration:.2f} minutes."
        )
        self.put_to_outbuffer(
            dict(
                type="task_finished",
                is_normal=is_normal,
                # content is what the web UI and exports show; the terminal
                # renders summary and status separately.
                content=f"{summary}\n\n{status}",
                summary=summary,
                status=status,
                agent_name=host_agent.name,
            )
        )
        return "Successfully set the task to finish."

    def _build_plugin(self, plugin_instance: str, host_agent: Agent, plugin_version: str) -> str:
        """Render, compile and register a TensorRT plugin (v2 or v3).

        Compilation is driven by the ``plugin_compiler`` config section (mode
        native/remote + user-defined command); see
        :mod:`perf_agent.plugin_compiler` for the mode semantics.
        """
        if plugin_version == "v2":
            from functions.plugin_v2_compiler import render_template
            template_file = repo_path("functions", "plugin_v2_template.cu")
        elif plugin_version == "v3":
            from functions.plugin_v3_compiler import render_template
            template_file = repo_path("functions", "plugin_v3_template.cu")
        else:
            raise ValueError(f"Invalid plugin version: {plugin_version}")

        code = render_template(plugin_instance, open(template_file, "r").read())

        plugin_folder = os.path.join(host_agent.config.session_folder, host_agent.config.session_agent_id, "plugins")
        os.makedirs(plugin_folder, exist_ok=True)
        # Native compile commands may write the output back from another host
        # (e.g. ssh + docker cp as a different user); keep the folder open.
        os.chmod(plugin_folder, 0o777)

        plugin_id = alloc_new_plugin_id()
        output_file = os.path.join(plugin_folder, f"{plugin_id}.so")
        input_file = os.path.join(plugin_folder, f"{plugin_id}.cu")
        plugin_source_file = os.path.join(plugin_folder, f"{plugin_id}.plugin{plugin_version}")

        with open(input_file, "w", encoding="utf-8") as f:
            f.write(code)
        with open(plugin_source_file, "w", encoding="utf-8") as f:
            f.write(plugin_instance)

        outcome = compile_plugin(host_agent.config.profiling_config, input_file, output_file)
        if not outcome.ok:
            return f"Error compiling plugin: {outcome.message}"

        compiler_mode = host_agent.config.profiling_config["plugin_compiler"].get("mode", "native")
        runtime_state.plugins[plugin_id] = {
            "id": plugin_id,
            # The path later passed to trtexec: remote when profiling runs on
            # a device, local otherwise.
            "so_file": outcome.profiling_so_path,
            "local_so_file": outcome.local_so_path,
            "cu_file": input_file,
            "compiler_mode": compiler_mode,
        }
        so_location = "on the remote device" if outcome.profiling_so_path != outcome.local_so_path else "local"
        return "\n".join(
            [
                f"Successfully built the plugin{plugin_version}. The plugin id is {plugin_id}.",
                "",
                f"The plugin{plugin_version} so file path is: {outcome.profiling_so_path} ({so_location})",
                f"The plugin{plugin_version} cu file path is: {input_file}",
            ]
        )

    async def BuildPluginV3(self, plugin_instance: str, *, host_agent: Agent, **kwargs: Any) -> str:
        """Tool: compile a TensorRT IPluginV3 plugin from instance code."""
        return self._build_plugin(plugin_instance, host_agent, "v3")

    async def BuildPluginV2(self, plugin_instance: str, *, host_agent: Agent, **kwargs: Any) -> str:
        """Tool: compile a TensorRT IPluginV2 plugin from instance code."""
        return self._build_plugin(plugin_instance, host_agent, "v2")

    # ------------------------------------------------------------------
    # Session setup helpers
    # ------------------------------------------------------------------

    def _resolve_example_server(self, args) -> str | None:
        """Resolve the example server address (env override, UDP discovery).

        Args:
            args: Parsed CLI arguments carrying ``example_server``.

        Returns:
            The resolved ``host:port``, or ``None`` when disabled.
        """
        return resolve_example_server(os.environ.get("AGENT_EXAMPLE_SERVER", args.example_server))

    def _load_examples(self, example_server: str | None) -> dict[str, Example]:
        """Load the example database via a session-owned :class:`ExampleStore`.

        Args:
            example_server: Resolved example server address, or ``None``.

        Returns:
            The live example mapping (shared with the prompt manager).
        """
        self.example_store = ExampleStore(
            examples_folder=self.config.examples_folder,
            profiling_platform=self.profiling_platform,
            tensorrt_version=self.profiling_tensorrt_version,
            example_server=example_server,
        )
        examples_mapping = self.example_store.load()
        if example_server is not None and not self.example_store.loaded_from_server:
            info_print(f"Example server http://{example_server} unavailable; falling back to local examples.")
        return examples_mapping

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def main_loop(self, args):
        """Set up the session (folder, config, agents) and relay chat.

        Args:
            args: The parsed launch arguments.
        """
        runtime_state.session = self
        example_server = self._resolve_example_server(args)
        self.args.example_server = example_server
        current_session_agent_id = alloc_new_session_agent_id()

        # --- Session folder & optional history reload -------------------
        load_history_messages = args.load_session is not None
        if load_history_messages:
            session_folder = os.path.abspath(args.load_session)
            info_print(f"Loading session from {session_folder}...")
        else:
            session_folder = repo_path(
                "sessions", f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}-{args.exp_name}"
            )

        os.makedirs(session_folder, exist_ok=True)
        # Store the effective launch options so --load-session can restore
        # them (overwritten on resume with the merged/overridden values, so
        # the next resume always sees the latest effective settings).
        launch_snapshot = getattr(args, "launch_snapshot", None)
        if launch_snapshot:
            with open(os.path.join(session_folder, "launch_options.json"), "w", encoding="utf-8") as f:
                json.dump(launch_snapshot, f, indent=4, ensure_ascii=False)

        history_raw_file = os.path.join(session_folder, "history-raw.jsonl")
        history_show_file = os.path.join(session_folder, "history-show.jsonl")
        history_raw_records = []

        if load_history_messages:
            # Every agent is rebuilt from these records once the definition
            # manager exists (see _restore_agents).
            history_raw_records = parse_history(history_raw_file)
            self.history_messages = parse_history(history_show_file)

        # --- LLM + profiling configuration ------------------------------
        # LLM_API_BASE / LLM_MODEL / LLM_API_KEY have no defaults and are
        # required; preflight fails with a friendly message when unset.
        llm_api_base = os.environ["LLM_API_BASE"]
        llm_api_key = os.environ["LLM_API_KEY"]
        llm_model = os.environ["LLM_MODEL"]
        llm_max_tokens, llm_context_window = llm_token_limits_from_env()

        config = Configuration(
            api_base=llm_api_base,
            api_key=llm_api_key,
            model=llm_model,
            max_tokens=llm_max_tokens,
            context_window_tokens=llm_context_window,
            session_agent_id=current_session_agent_id,
            session_folder=session_folder,
            workspace_folder=os.path.join(session_folder, current_session_agent_id, "workspace"),
            profiling_folder=os.path.join(session_folder, current_session_agent_id),
            history_raw_file=history_raw_file,
            history_show_file=history_show_file,
            profiling_config=json.load(open(args.config, "r")),
            timing_cache_file=os.path.join(session_folder, "model_baseline.timingCache"),
            save_intermediate_models=args.save_intermediate_models,
        )
        # All currently used backends accept system prompts as chat messages.
        config.system_prompt_in_message = True
        self.config = config

        # The profiling mode comes from the config's top-level "mode" field:
        # "remote" means every path in the config refers to the remote device.
        remote_profiling = is_remote_profiling(config.profiling_config)
        remote_device = config.profiling_config.get("remote_device") or {}
        config_error = validate_profiling_config(config.profiling_config)
        if config_error is not None:
            # exit() in this background thread would leave the web server
            # running with a dead session; surface the error and stop cleanly.
            info_print(f"Error: {config_error}")
            self.put_to_outbuffer(dict(type="error", content=config_error, agent_name="system"))
            return

        if remote_profiling:
            profiling_target = f"remote device {remote_device['username']}@{remote_device['ip']} (ssh)"
        else:
            profiling_target = "local machine"

        print_summary(
            "Session Configuration",
            [
                ("Mode", args.mode),
                ("Profiling config", args.config),
                ("Profiling target", profiling_target),
                ("LLM endpoint", llm_api_base),
                ("LLM model", llm_model),
                ("LLM max tokens", llm_max_tokens),
                ("LLM context window", llm_context_window),
                ("LLM API key", f"{llm_api_key[:8]}..."),
                ("Session folder", session_folder),
                ("Intermediate models", "kept with weights" if config.save_intermediate_models else "weights deleted after each profiling (graph-only model.onnx kept)"),
                ("Shell commands", "permissive (no confirmation)" if shell_permissive_from_env() else "rm needs the user's approval"),
            ],
        )

        os.makedirs(config.workspace_folder, exist_ok=True)
        os.makedirs(config.examples_folder, exist_ok=True)
        os.makedirs(config.profiling_folder, exist_ok=True)

        self.profiling_platform, self.profiling_tensorrt_version, config.profiling_environment = (
            parse_profiling_description(config.profiling_config)
        )

        # --- Baseline environment ---------------------------------------
        agent_env = AgentEnvironment(
            description="Initial state environment", parent_env=None
        )

        examples_mapping = self._load_examples(example_server)

        # File links in prompts: web mode serves session files via /files.
        # ``harness`` drives conditional prompt sections (delivery link style,
        # PerfView links) for the two built-in frontends.
        mode_specific_prefix = "/files"
        harness = "web"
        if args.mode in ["autorun"]:
            mode_specific_prefix = session_folder
            harness = "terminal"

        config.platform_suffix = resolve_platform_suffix(self.profiling_platform, self.profiling_tensorrt_version)

        # --- Master agent -------------------------------------------------
        all_tools = build_tool_registry(self)
        self.agent_definition_manager = AgentDefinitionManager(
            tensorrt_version=self.profiling_tensorrt_version,
            examples_mapping=examples_mapping,
            mode_specific_prefix=mode_specific_prefix,
            all_tools=all_tools,
            platform_suffix=config.platform_suffix,
            harness=harness,
        )

        print_summary(
            "Agent Setup",
            [
                ("Platform", self.profiling_platform.replace("_", " ")),
                ("Platform family", config.platform_suffix),
                ("TensorRT version", self.profiling_tensorrt_version),
                ("Agent roles", ", ".join(sorted(self.agent_definition_manager.agent_definitions))),
                ("Examples", f"{len(examples_mapping)} loaded from {self.example_store.source}"),
            ],
        )

        self.task_start_time = time.time()

        # --- Agents: restored from the history, or a fresh entry agent ----
        if load_history_messages:
            try:
                restored = self._restore_agents(history_raw_records, agent_env.name, session_folder)
            except RuntimeError as e:
                info_print(f"Error: {e}")
                self.put_to_outbuffer(dict(type="error", content=str(e), agent_name="system"))
                return
            ctrl_agent = next(agent for agent in restored if agent.role == self.agent_definition_manager.entry_role)
        else:
            ctrl_agent = self._spawn_agent(
                config.session_agent_id, self.agent_definition_manager.entry_role, None, agent_env.name, []
            )
            self._record_agent_created(ctrl_agent)
        self.agent_calling_stack.append(ctrl_agent)
        self.broadcast_agents()

        if not load_history_messages:
            ctrl_agent.add_user_message(
                "I am going to ask you for help with optimizing model inference on TensorRT. In my next message "
                "I will tell you what I need, with any context and background information."
            )
            greeting = (
                "Please tell me what you need - for example the path of an ONNX model or of a project to "
                "optimize - together with your requirements and any additional context."
            )
            ctrl_agent.add_assistant_message(greeting)
            self.put_to_outbuffer(
                dict(
                    type="response",
                    agent_name=ctrl_agent.name,
                    content=(
                        f"{greeting}\nA practical suggestion: point out the parts of the model that look suspicious "
                        "or unclear and which optimization directions seem most meaningful to you. That can save "
                        "a lot of time."
                    ),
                )
            )
            if args.first_reply.strip():
                # Delivered as an ordinary queued user message, in any mode.
                self.submit_user_message(args.first_reply)

        ready_lines = [f"Session folder: {session_folder}"]
        web_urls = getattr(args, "web_urls", None)
        if web_urls:
            ready_lines.append(f"Open the Web UI in your browser:  {'  or  '.join(web_urls)}")
        elif args.mode == "autorun":
            ready_lines.append("Autorun mode: the session replies to itself; type anytime, ESC interrupts.")
        print_status_panel("Optimization session is ready", ready_lines)

        # --- Relay loop: user input -> entry agent -> display events -----
        while True:
            user_reply = self.get_user_reply(ctrl_agent.name)
            try:
                async for response in ctrl_agent.chat(user_reply):
                    response.update({"agent_name": ctrl_agent.name})
                    self.put_to_outbuffer(response)
            except Exception as e:
                # A failure inside a turn (e.g. a full disk) ends that turn
                # only: the session keeps its state and waits for the user,
                # who can fix the cause and continue.
                print_exception()
                self.put_to_outbuffer(
                    dict(
                        type="turn_failed",
                        content=f"The turn stopped: {type(e).__name__}: {e}. "
                        "Fix the cause, then send a message to continue.",
                        agent_name=ctrl_agent.name,
                    )
                )
