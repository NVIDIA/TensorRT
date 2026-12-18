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

"""Terminal front-end (``--mode autorun``).

Claude-Code-style interaction: a persistent input prompt lives at the bottom
of the terminal while the session's display events stream above it. The user
can type at ANY time - messages submitted while an agent is running are
queued (shown above the input) and injected into the running agent's
conversation between LLM rounds.

Key map: ESC recalls the newest queued message into the input box, or (empty
queue) interrupts the running agent, stopping remote profiling safely.
``/ask a<N> <question>`` opens the parallel read-only ask window (Ctrl+W
toggles it, Shift+Up/Down pages it with a one-line overlap). Inside tmux the
session-level mouse option is enabled while running so the wheel scrolls the
message stream (restored on exit).
"""

import asyncio
import os
import re
import sys

from perf_agent.agent import InterruptOutcome, request_chat_interrupt
from perf_agent.console import (
    console as rich_console,
    print_agent_rule,
    print_error,
    print_markdown,
    print_reasoning,
    print_status_line,
    print_status_panel,
    print_tool_call,
    print_tool_result,
    print_user_message,
)
from perf_agent.session import OptimizationSession

#: Lines shown per page in the terminal ask window (scrolling steps one
#: line less so consecutive pages overlap).
ASK_WINDOW_PAGE_LINES = 14

#: Event types printed inside a per-agent section (a titled rule is inserted
#: whenever the emitting agent changes).
_AGENT_SECTION_TYPES = ("response", "tool_calling", "tool_result", "generated_reasoning_text", "user_question")


def _render_event(item: dict, last_agent: str | None) -> str | None:
    """Render one display event to the terminal.

    Args:
        item: The display event from the session outbuffer.
        last_agent: The agent whose section is currently open (or None).

    Returns:
        The agent owning the open section after this event.
    """
    event_type = item["type"]
    content = item.get("content", "")
    agent_name = item.get("agent_name", "")

    if event_type == "tool_result" and item.get("name") == "AskUser":
        # It only repeats the answer (printed as the user's message) or the
        # cancellation (printed as a status line).
        return last_agent

    if agent_name and agent_name != last_agent and event_type in _AGENT_SECTION_TYPES:
        print_agent_rule(agent_name)
        last_agent = agent_name

    if event_type in ("error", "chat_interrupted", "turn_failed"):
        print_error(agent_name, content)
    elif event_type == "tool_calling":
        print_tool_call(item.get("name", ""), content)
    elif event_type == "tool_result":
        print_tool_result(item.get("name", ""), content)
    elif event_type == "generated_reasoning_text":
        print_reasoning(content)
    elif event_type == "response":
        print_markdown(content)
    elif event_type == "user_message":
        # A queued/typed message was delivered to an agent; the next agent
        # output starts a fresh section.
        print_user_message(content)
        last_agent = None
    elif event_type == "waiting_for_user_input":
        print_status_line("Waiting for user input - type below", glyph="…")
    elif event_type == "user_question":
        # The asking tool call already printed the question; the event adds
        # only what that call does not show (e.g. RunBash's approval note).
        if content:
            print_markdown(content)
        print_status_line("Question for you - type your answer below, ESC cancels the question", glyph="?", style="bold yellow")
    elif event_type == "question_canceled":
        print_status_line(content, glyph="◼", style="yellow")
        last_agent = None
    elif event_type == "interrupt_requested":
        print_status_line(content, glyph="◼", style="yellow")
    elif event_type == "context_compacted":
        print_status_line(f"{agent_name}: {content}", glyph="⇣", style="cyan")
    elif event_type == "task_finished":
        print_markdown(item["summary"])
        print_status_panel("Task Finished", [item["status"]], style="green" if item["is_normal"] else "red")
    else:
        print_markdown(f"{agent_name}: {content}" if agent_name else str(content))
    return last_agent


#: Restore hook for the tmux mouse option; also invoked by the CLI's
#: Ctrl-C handler because the hard SIGKILL exit skips finally blocks.
_tmux_mouse_restore = None


def restore_tmux_mouse() -> None:
    """Restore the tmux mouse option if this session changed it."""
    global _tmux_mouse_restore
    if _tmux_mouse_restore is not None:
        _tmux_mouse_restore()
        _tmux_mouse_restore = None


def _enable_tmux_mouse():
    """Let tmux own the mouse wheel while the session runs.

    Inside tmux, alternate-scroll translates the wheel into arrow keys that
    would page the input history instead of scrolling. With the tmux
    ``mouse`` option on, tmux itself scrolls the pane content (copy-mode)
    and the arrows never reach the prompt - history browsing stays intact.

    Returns:
        A restore callable resetting the session-level option, or None when
        not running inside tmux.
    """
    import subprocess

    if not os.environ.get("TMUX"):
        return None
    try:
        previous = subprocess.run(
            ["tmux", "show-options", "-v", "mouse"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        subprocess.run(["tmux", "set-option", "mouse", "on"], capture_output=True, timeout=5)
    except Exception:
        return None

    def _restore() -> None:
        try:
            if previous:
                subprocess.run(["tmux", "set-option", "mouse", previous], capture_output=True, timeout=5)
            else:
                subprocess.run(["tmux", "set-option", "-u", "mouse"], capture_output=True, timeout=5)
        except Exception:
            pass

    return _restore


async def terminal_base_loop(args) -> None:
    """Run the session with a persistent bottom input prompt (blocking).

    Two concurrent tasks share the terminal: a render task that prints
    display events above the prompt, and an input task that keeps a
    prompt-toolkit session alive at the bottom. ``patch_stdout`` keeps the
    prompt pinned below everything the render task prints.
    """
    import shutil

    from prompt_toolkit import PromptSession
    from prompt_toolkit.application import run_in_terminal
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.patch_stdout import patch_stdout

    agent_session = OptimizationSession(args)
    loop = asyncio.get_running_loop()

    # Mutable state shared between the tasks and the ESC handler.
    state = {
        "auto_reply_paused": False,
        "queued": [],
        "activity": ("waiting", ""),
        "ask_visible": False,
        "ask_lines": [],
        "ask_scroll": 0,
    }
    prompt_session_holder: dict = {"session": None}

    def _esc(text: str) -> str:
        """Escape a plain string for prompt-toolkit HTML formatted text."""
        return text.replace("&", "&amp;").replace("<", "&lt;")

    def _prompt_message():
        """The pinned bottom block above the input line.

        Layout (the message stream scrolls above it): the ask window
        (markdown answers rendered by rich as ANSI), queued messages, a
        separator rule, then the input line. A second rule and a status row
        render below the input (see :func:`_bottom_status`).
        """
        from prompt_toolkit.formatted_text import ANSI, merge_formatted_text

        width = shutil.get_terminal_size().columns
        fragments = []

        def add_html(row: str) -> None:
            fragments.append(HTML(row))
            fragments.append("\n")

        if state["ask_visible"]:
            # A full-width heavy rule separates the message stream from the
            # ask area; it only exists while the window is open.
            page = ASK_WINDOW_PAGE_LINES
            lines = state["ask_lines"]
            offset = min(state["ask_scroll"], max(0, len(lines) - page))
            end = len(lines) - offset
            body = lines[max(0, end - page):end] or [("text", "(no ask activity yet - /ask a1 your question)")]
            # Pad to a constant page height: the pinned block keeps ONE stable
            # size while the window is open, so growing answers do not keep
            # pushing the stream up line by line.
            while len(body) < page:
                body.append(("text", ""))
            title = "ASK · read-only · parallel · Ctrl+W shows/hides"
            if offset > 0:
                title += f" · ↑{offset} lines above · Shift+↓ to follow"
            elif len(lines) > page:
                title += " · Shift+↑/↓ scrolls"
            add_html(f"<style fg='#8ec07c'><b>{'━' * width}</b></style>")
            add_html(f"<style fg='#8ec07c'><b>{title}</b></style>")
            add_html("")
            for kind, line in body:
                if kind == "ansi":
                    fragments.append(ANSI(line))
                    fragments.append("\n")
                    continue
                escaped = _esc(line)
                if kind == "user":
                    stamp, _, rest = escaped.partition("  ")
                    add_html(
                        f"<b><style fg='#5caeff'>you ▸</style></b> <style fg='#7c8087'>{stamp}</style> "
                        f"<b><style fg='#ffffff'>{rest}</style></b>"
                    )
                elif kind == "tool":
                    add_html(f"<style fg='#9a8fbf'>{escaped}</style>")
                elif kind == "done":
                    add_html(f"<style fg='#8ec07c'>{escaped}</style>")
                else:
                    add_html(escaped)
            add_html("")
        items = state["queued"]
        if items:
            if state["ask_visible"]:
                # Rule between the ask area and the queued messages.
                add_html(f"<style fg='#5a5f6a'>{'─' * width}</style>")
            add_html("")
            for index, item in enumerate(items):
                content = _esc(item["content"].replace("\n", " "))
                if len(content) > 100:
                    content = content[:100] + "…"
                add_html(f"  <style fg='#b8bb26'>⏳ queued {index + 1}/{len(items)}</style>   {content}")
            add_html("")
        add_html(f"<style fg='#5a5f6a'>{'─' * width}</style>")
        fragments.append(HTML("<b>❯ </b>"))
        return merge_formatted_text(fragments)

    def _bottom_status():
        """Separator rule plus one status line rendered below the input."""
        width = shutil.get_terminal_size().columns
        activity, agent_name = state["activity"]
        if activity == "busy":
            status = f"<style fg='#8ec07c'>●</style> <style fg='#a0a6b0'>{agent_name} is working</style>"
        elif activity == "question":
            status = f"<style fg='#d79921'>?</style> <style fg='#a0a6b0'>{agent_name} asks you a question - type your answer, ESC cancels it</style>"
        elif activity == "interrupting":
            status = "<style fg='#d79921'>◼</style> <style fg='#a0a6b0'>interrupting - waiting for the current operation to finish</style>"
        else:
            status = "<style fg='#7c8087'>○ waiting for your input</style>"
        hints = []
        if state["queued"]:
            hints.append(f"{len(state['queued'])} queued · ESC recalls the newest")
        else:
            hints.append("type anytime · ESC interrupts")
        return HTML(
            f"<style fg='#5a5f6a'>{'─' * width}</style>\n"
            f"  {status}<style fg='#666666'>   ·   {' · '.join(hints)}</style>"
        )

    def _refresh_prompt() -> None:
        """Invalidate the prompt app so the pinned bottom block re-renders."""
        session = prompt_session_holder["session"]
        if session is not None and session.app.is_running:
            session.app.invalidate()

    key_bindings = KeyBindings()

    @key_bindings.add("c-w")
    def _on_toggle_ask(event) -> None:
        """Ctrl+W: show/hide the parallel ask window.

        Closing prints a one-line notice through run_in_terminal: that real
        output makes prompt-toolkit erase the tall UI and repaint the small
        one right below the stream, instead of leaving a blank hole where
        the ask window used to be.
        """
        state["ask_visible"] = not state["ask_visible"]
        if not state["ask_visible"]:
            run_in_terminal(lambda: print_status_line("ask window closed - Ctrl+W reopens it", glyph="▢"))
        event.app.invalidate()

    # Page step is one line short of the window so consecutive pages share
    # an overlapping line - the reader keeps visual continuity.
    ask_scroll_step = ASK_WINDOW_PAGE_LINES - 1

    @key_bindings.add("s-up")
    def _on_ask_page_up(event) -> None:
        """Shift+Up: ask window one page (minus one overlap line) up."""
        if not state["ask_visible"]:
            return
        max_offset = max(0, len(state["ask_lines"]) - ASK_WINDOW_PAGE_LINES)
        state["ask_scroll"] = min(state["ask_scroll"] + ask_scroll_step, max_offset)
        event.app.invalidate()

    @key_bindings.add("s-down")
    def _on_ask_page_down(event) -> None:
        """Shift+Down: one page (minus one overlap line) towards the newest."""
        if not state["ask_visible"]:
            return
        state["ask_scroll"] = max(0, state["ask_scroll"] - ask_scroll_step)
        event.app.invalidate()

    @key_bindings.add("escape")
    def _on_escape(event) -> None:
        """ESC: recall the newest queued message, else cancel the open question or interrupt the agent."""
        withdrawn = agent_session.withdraw_last_pending()
        if withdrawn is not None:
            buffer = event.app.current_buffer
            existing = buffer.text
            buffer.text = withdrawn if not existing else f"{withdrawn} {existing}"
            buffer.cursor_position = len(buffer.text)
            run_in_terminal(lambda: print_status_line("recalled the last queued message", glyph="↩", style="yellow"))
            return
        outcome = request_chat_interrupt()
        if outcome is InterruptOutcome.QUESTION_CANCELED:
            # Only the question ends; the agent continues, so autorun goes on.
            run_in_terminal(lambda: print_status_line("Canceled the agent's question.", glyph="◼", style="yellow"))
            return
        state["auto_reply_paused"] = True
        if outcome is InterruptOutcome.INTERRUPTED:
            run_in_terminal(
                lambda: print_status_line(
                    "Interrupt requested - waiting for the current operation to finish safely...",
                    glyph="◼",
                    style="yellow",
                )
            )
        else:
            run_in_terminal(
                lambda: print_status_line("Nothing to interrupt - no operation is running.", glyph="◼")
            )

    async def _input_loop() -> None:
        """Keep the bottom prompt alive; submitted text goes to the session."""
        from prompt_toolkit.styles import Style

        prompt_session: PromptSession = PromptSession(
            _prompt_message,
            key_bindings=key_bindings,
            wrap_lines=True,
            # Never enable mouse reporting: with it off, tmux/the terminal
            # keeps the wheel for scrolling the message stream itself.
            mouse_support=False,
            bottom_toolbar=_bottom_status,
            # No completion menu is used: without this the input area
            # reserves 8 extra rows and looks like it grows when the
            # terminal is resized taller.
            reserve_space_for_menu=0,
            # The status row is plain text, not a reversed black bar.
            style=Style.from_dict({"bottom-toolbar": "noreverse"}),
            # Erase the prompt after submit: queued input shows in the queue
            # rows above the input, and deliveries print as user messages.
            erase_when_done=True,
        )
        prompt_session_holder["session"] = prompt_session
        while True:
            try:
                text = await prompt_session.prompt_async()
            except EOFError:
                # Ctrl-D on an empty prompt; keep the input alive.
                await asyncio.sleep(0.5)
                continue
            except KeyboardInterrupt:
                # Ctrl-C inside the prompt: run the same hard cleanup as the
                # process-level SIGINT handler.
                from perf_agent.cli import hard_exit

                hard_exit()
                return
            text = (text or "").strip()
            if not text:
                continue
            if text.startswith("/ask"):
                # /ask a<N> <free text...> (no quoting needed for the text)
                match = re.match(r"^/ask\s+a(\d+)\s+(.+)$", text, re.S)
                if match is None:
                    print_status_line("usage: /ask a<N> <question>   e.g. /ask a1 what are you doing", glyph="⚠", style="yellow")
                    continue
                agent_session.start_ask(int(match.group(1)), match.group(2))
                # Errors (unknown agent id, ...) arrive as ask events and
                # render inside the ask window itself.
                state["ask_visible"] = True
                _refresh_prompt()
                continue
            agent_session.submit_user_message(text)

    def _append_ask_lines(item: dict) -> None:
        """Format one ask event into window lines and refresh the display.

        Assistant answers and errors are rendered as markdown by rich into
        ``("ansi", line)`` tuples; the other rows carry a styling kind:
        ``"user"`` (bold marker + timestamp), ``"tool"`` (muted), ``"done"``
        (green) or ``"text"`` (plain).

        Args:
            item: The ask event (``ask_message`` / ``ask_finished``).
        """
        from rich.console import Console
        from rich.markdown import Markdown

        width = max(40, shutil.get_terminal_size().columns - 2)
        role = item.get("role", "")
        lines = state["ask_lines"]
        if item["type"] == "ask_finished":
            lines.append(("done", f"✓ done ({item.get('agent_name', '')} released)"))
            lines.append(("text", ""))
        elif role == "user":
            stamp = str(item.get("time", ""))[-8:]
            lines.append(("user", f"{stamp}  [{item.get('agent_name', '')}] {item.get('content', '')}"[:width]))
        elif role == "tool":
            headline = str(item.get("content", "")).splitlines()[0] if item.get("content") else ""
            lines.append(("tool", f"⚙ {item.get('name', '')}  {headline}"[:width]))
        else:
            renderer = Console(width=width, force_terminal=True)
            with renderer.capture() as capture:
                renderer.print(Markdown(str(item.get("content", ""))))
            for line in capture.get().splitlines():
                lines.append(("ansi", line))
        state["ask_lines"] = lines[-200:]
        # Truncation can invalidate the scroll offset; the writer clamps it.
        state["ask_scroll"] = min(state["ask_scroll"], max(0, len(state["ask_lines"]) - ASK_WINDOW_PAGE_LINES))
        state["ask_visible"] = True
        _refresh_prompt()

    def _handle_stream_event(item: dict, last_agent: str | None) -> str | None:
        """Handle one stream event: state update, render, autorun side effects.

        Runs inside the batch capture, so everything it prints lands in the
        same single flush.

        Args:
            item: The display event.
            last_agent: The agent whose section is currently open (or None).

        Returns:
            The agent owning the open section after this event.
        """
        event_type = item["type"]

        # Status row below the input.
        if event_type in _AGENT_SECTION_TYPES:
            state["activity"] = ("busy", item.get("agent_name", "agent"))
        elif event_type == "interrupt_requested":
            state["activity"] = ("interrupting", "")
        elif event_type in ("waiting_for_user_input", "chat_interrupted"):
            state["activity"] = ("waiting", "")
        if event_type == "user_question":
            state["activity"] = ("question", item.get("agent_name", "agent"))
        elif event_type in ("question_canceled", "user_message") and state["activity"][0] == "question":
            state["activity"] = ("busy", state["activity"][1])

        last_agent = _render_event(item, last_agent)

        # Autorun driver: questions get the default reply too (submitted
        # after the question appeared, so it answers it).
        if event_type == "user_question" and args.mode == "autorun" and not state["auto_reply_paused"]:
            print_status_line("auto-reply", glyph="↩", style="bright_black italic")
            agent_session.submit_user_message(args.default_reply)
        if event_type == "waiting_for_user_input":
            if args.mode == "autorun" and not state["auto_reply_paused"]:
                print_status_line("auto-reply", glyph="↩", style="bright_black italic")
                agent_session.submit_user_message(args.default_reply)
            last_agent = None
        elif event_type == "task_finished":
            # Stop auto-replying; the user takes over from here.
            state["auto_reply_paused"] = True
        elif event_type == "turn_failed" and args.mode == "autorun" and not state["auto_reply_paused"]:
            # Auto-replying would only fail again until the cause is fixed.
            state["auto_reply_paused"] = True
            print_status_line("autorun paused - fix the cause, then type a message to continue", glyph="◼", style="yellow")
        return last_agent

    async def _render_loop() -> None:
        """Drain display events and hand each to the single event handler.

        Pinned-block updates (ask window, queue snapshot) are applied
        directly; everything else renders inside ONE rich capture written
        with ONE flush - every flush repaints the pinned bottom block, so
        batching is what keeps the input area from flickering.
        """
        last_agent: str | None = None
        while True:
            batch: list[dict] = []
            while not agent_session.outbuffer.empty():
                item = await loop.run_in_executor(None, agent_session.outbuffer.get)
                if item["type"] == "generated_text_part":
                    continue
                if item["type"] in ("ask_message", "ask_finished"):
                    _append_ask_lines(item)
                    continue
                if item["type"] == "input_queue":
                    state["queued"] = item.get("items", [])
                    _refresh_prompt()
                    continue
                batch.append(item)

            if batch:
                with rich_console.capture() as capture:
                    for item in batch:
                        last_agent = _handle_stream_event(item, last_agent)
                text = capture.get()
                if text:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                else:
                    _refresh_prompt()
            await asyncio.sleep(0.05)

    if not sys.stdin.isatty():
        # No terminal attached (redirected stdin): render only; autorun
        # replies keep the session moving.
        await _render_loop()
        return

    global _tmux_mouse_restore
    _tmux_mouse_restore = _enable_tmux_mouse()
    from perf_agent.cli import register_exit_hook

    # restore_tmux_mouse is idempotent, so both the finally block and the
    # hard-exit hook may call it.
    register_exit_hook(restore_tmux_mouse)
    with patch_stdout(raw=True):
        render_task = asyncio.ensure_future(_render_loop())
        input_task = asyncio.ensure_future(_input_loop())
        try:
            await asyncio.gather(render_task, input_task)
        finally:
            render_task.cancel()
            input_task.cancel()
            restore_tmux_mouse()
