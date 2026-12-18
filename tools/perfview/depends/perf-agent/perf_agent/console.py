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

"""Shared console printing helpers.

All user-facing log output goes through :func:`info_print`. By default the
output is rendered with ``rich``; call :func:`set_rich_enabled` with ``False``
(e.g. for the ``--disable-rich-print`` CLI flag) to fall back to plain
``print`` so the output stays parseable when piped to a file.
"""

from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

console = Console()

#: Startup logo (ANSI Shadow style, 86 cols) for wide terminals.
PERF_AGENT_LOGO = (
    "██████╗  ███████╗ ██████╗  ███████╗    █████╗   ██████╗  ███████╗ ███╗   ██╗ ████████╗",
    "██╔══██╗ ██╔════╝ ██╔══██╗ ██╔════╝   ██╔══██╗ ██╔════╝  ██╔════╝ ████╗  ██║ ╚══██╔══╝",
    "██████╔╝ █████╗   ██████╔╝ █████╗     ███████║ ██║  ███╗ █████╗   ██╔██╗ ██║    ██║   ",
    "██╔═══╝  ██╔══╝   ██╔══██╗ ██╔══╝     ██╔══██║ ██║   ██║ ██╔══╝   ██║╚██╗██║    ██║   ",
    "██║      ███████╗ ██║  ██║ ██║        ██║  ██║ ╚██████╔╝ ███████╗ ██║ ╚████║    ██║   ",
    "╚═╝      ╚══════╝ ╚═╝  ╚═╝ ╚═╝        ╚═╝  ╚═╝  ╚═════╝  ╚══════╝ ╚═╝  ╚═══╝    ╚═╝   ",
)

#: Compact fallback logo (2-line block style, 38 cols) for narrow terminals.
PERF_AGENT_LOGO_COMPACT = (
    "█▀█ █▀▀ █▀█ █▀▀   ▄▀█ █▀▀ █▀▀ █▄ █ ▀█▀",
    "█▀▀ ██▄ █▀▄ █▀    █▀█ █▄█ ██▄ █ ▀█  █ ",
)

# Top-to-bottom color gradient applied line by line to the logo (cyan -> indigo).
_LOGO_LINE_STYLES = (
    "bold #67e8f9",
    "bold #4adaf2",
    "bold #2cc7ec",
    "bold #38aee8",
    "bold #5b8ee6",
    "bold #818cf8",
)

_rich_enabled = True


def set_rich_enabled(enabled: bool) -> None:
    """Globally enable or disable rich rendering for :func:`info_print`."""
    global _rich_enabled
    _rich_enabled = enabled


def info_print(*args, **kwargs) -> None:
    """Print an informational message using rich when enabled, plain otherwise."""
    if _rich_enabled:
        console.print(*args, **kwargs)
    else:
        # Line-buffer explicitly: with redirected stdout, buffered output would
        # be lost when the process is killed (e.g. timeout/interrupt).
        kwargs.setdefault("flush", True)
        print(*args, **kwargs)


def print_markdown(text: str) -> None:
    """Render ``text`` as markdown when rich is enabled, plain text otherwise."""
    if _rich_enabled:
        console.print(Markdown(text))
    else:
        print(text, flush=True)


def print_banner(title: str, subtitle: str = "", logo_lines: tuple[str, ...] | None = None) -> None:
    """Print the application banner shown once at startup.

    When ``logo_lines`` is given (see :data:`PERF_AGENT_LOGO`), a
    block-letter logo with a color gradient is rendered instead of the plain
    title text. When the terminal is too narrow for the logo, the compact
    variant is used so the wordmark never wraps.
    """
    if _rich_enabled:
        console.print()
        if logo_lines and console.width < max(len(line) for line in logo_lines) + 2:
            logo_lines = PERF_AGENT_LOGO_COMPACT
        if logo_lines:
            gradient_step = max(1, len(_LOGO_LINE_STYLES) // len(logo_lines))
            for index, line in enumerate(logo_lines):
                style = _LOGO_LINE_STYLES[min(index * gradient_step, len(_LOGO_LINE_STYLES) - 1)]
                console.print(f"  [{style}]{line}[/]", highlight=False)
        else:
            console.print(f"  [bold bright_cyan]{title}[/]", highlight=False)
        if subtitle:
            console.print(f"  [bright_black]{subtitle}[/]", highlight=False)
        console.print(Rule(style="dim cyan"))
    else:
        print(f"===== {title} =====", flush=True)
        if subtitle:
            print(subtitle, flush=True)


def print_summary_rule(title: str) -> None:
    """Print a titled left-aligned section rule (used by startup sections)."""
    if _rich_enabled:
        console.print()
        console.print(Rule(f"[bold bright_cyan]{title}[/]", style="dim cyan", align="left"))
    else:
        print(f"--- {title} ---", flush=True)


def print_check(status: str, name: str, detail: str = "") -> None:
    """Print one preflight checklist line: ``ok`` / ``warn`` / ``fail``."""
    from rich.markup import escape

    icon, style = {
        "ok": ("✓", "green"),
        "warn": ("⚠", "yellow"),
        "fail": ("✖", "bold red"),
    }.get(status, ("?", "white"))
    if _rich_enabled:
        console.print(
            f"  [{style}]{icon}[/]  [bright_white]{escape(name):<20}[/]  [bright_black]{escape(detail)}[/]",
            highlight=False,
        )
    else:
        print(f"  [{status.upper():<4}] {name}: {detail}", flush=True)


def print_summary(title: str, rows: list[tuple[str, str]]) -> None:
    """Print an aligned key/value summary section with a titled rule.

    Used for startup summaries (session configuration, agent setup, ...).
    Falls back to plain aligned text when rich is disabled.
    """
    rows = [(str(key), str(value)) for key, value in rows]
    if _rich_enabled:
        console.print()
        console.print(Rule(f"[bold bright_cyan]{title}[/]", style="dim cyan", align="left"))
        table = Table.grid(padding=(0, 2))
        table.add_column(justify="right", style="bright_black", no_wrap=True, min_width=16)
        table.add_column(overflow="fold", style="bright_white")
        for key, value in rows:
            table.add_row(key, value)
        console.print(table)
    else:
        print(f"--- {title} ---", flush=True)
        width = max((len(key) for key, _ in rows), default=0)
        for key, value in rows:
            print(f"  {key.ljust(width)} : {value}", flush=True)


def print_exception() -> None:
    """Pretty-print the current exception (rich traceback with highlighting)."""
    if _rich_enabled:
        console.print_exception(max_frames=10)
    else:
        import traceback

        traceback.print_exc()


def print_error(source: str, message: str) -> None:
    """Print an error event: bold red headline, dimmed monospace detail block.

    The first line of ``message`` is treated as the headline; any remaining
    lines (e.g. a traceback) are shown as an indented detail block.
    """
    from rich.markup import escape

    message = str(message or "")
    headline, _, detail = message.partition("\n")
    if _rich_enabled:
        prefix = f"[bold red]✖ {escape(source)}[/] " if source else "[bold red]✖[/] "
        console.print(f"{prefix}[red]{escape(headline)}[/]", highlight=False)
        detail = detail.strip("\n")
        if detail:
            for line in detail.splitlines():
                console.print(f"  [dim red]{escape(line)}[/]", highlight=False)
    else:
        print(f"[ERROR] {source}: {headline}" if source else f"[ERROR] {headline}", flush=True)
        if detail.strip():
            for line in detail.strip("\n").splitlines():
                print(f"    {line}", flush=True)


#: Rotating accent colors for per-agent sections in the terminal view.
_AGENT_COLORS = ("bright_cyan", "bright_magenta", "bright_green", "bright_yellow", "bright_blue")

#: Maximum tool-result lines shown in the terminal; the full text is always
#: available in the session's history files.
TOOL_RESULT_MAX_LINES = 25


def _agent_style(agent_name: str) -> str:
    """Deterministic accent color for an agent name (by its numeric id)."""
    digits = "".join(ch for ch in str(agent_name) if ch.isdigit())
    index = (int(digits) - 1) if digits else 0
    return _AGENT_COLORS[index % len(_AGENT_COLORS)]


def print_agent_rule(agent_name: str) -> None:
    """Print a titled rule marking the start of an agent's output section.

    Args:
        agent_name: The agent whose events follow (colors are stable per agent).
    """
    if _rich_enabled:
        style = _agent_style(agent_name)
        console.print()
        console.print(Rule(f"[bold {style}]{agent_name}[/]", style=f"dim {style}", align="left"))
    else:
        print(f"--- {agent_name} ---", flush=True)


def print_tool_call(tool_name: str, content: str) -> None:
    """Print a tool invocation: glyph + tool name headline, markdown body.

    Args:
        tool_name: Name of the tool being called.
        content: Display text from the tool-call describer; its first line is
            the headline, the rest (typically a code fence) is the body.
    """
    from rich.markup import escape

    headline, _, body = str(content or "").partition("\n")
    if _rich_enabled:
        console.print(f"[bold bright_blue]▶[/] [bold bright_white]{escape(tool_name)}[/]  [bright_black]{escape(headline)}[/]", highlight=False)
        body = body.strip("\n")
        if body:
            console.print(Markdown(body))
    else:
        print(f"> {tool_name}: {headline}", flush=True)
        if body.strip():
            print(body, flush=True)


def print_tool_result(tool_name: str, content: str) -> None:
    """Print a tool result as a dim, truncated block.

    Long results (profiling dicts, console logs) are cut at
    :data:`TOOL_RESULT_MAX_LINES` lines; the full text always lives in the
    session history files.

    Args:
        tool_name: Name of the tool that produced the result.
        content: The raw result text.
    """
    from rich.text import Text

    text = str(content or "").strip("\n")
    lines = text.splitlines() or [""]
    shown = lines[:TOOL_RESULT_MAX_LINES]
    hidden = len(lines) - len(shown)
    if hidden > 0:
        shown.append(f"… (+{hidden} more lines, kept in the session history)")
    if _rich_enabled:
        console.print(
            Panel(
                Text("\n".join(shown), style="bright_black"),
                title=f"[bright_black]⤷ {tool_name}[/]",
                title_align="left",
                border_style="bright_black",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )
    else:
        print(f"< {tool_name}:", flush=True)
        for line in shown:
            print(f"    {line}", flush=True)


def print_reasoning(content: str) -> None:
    """Print the model's reasoning text as a dimmed block with a header."""
    if _rich_enabled:
        console.print("[bright_black italic]∴ thinking[/]", highlight=False)
        console.print(Markdown(str(content or "")), style="bright_black")
    else:
        print("[thinking]", flush=True)
        print(content, flush=True)


def print_user_message(content: str) -> None:
    """Print a delivered user message (typed or auto-replied) as its own block."""
    from rich.markup import escape

    if _rich_enabled:
        console.print()
        console.print(f"[bold bright_white]❯ you[/]  [white]{escape(str(content))}[/]", highlight=False)
    else:
        print(f"> you: {content}", flush=True)


def print_status_line(text: str, glyph: str = "●", style: str = "bright_black") -> None:
    """Print a single dim status line (waiting notices, auto replies, ...).

    Args:
        text: The status text.
        glyph: Leading symbol.
        style: Rich style for the whole line.
    """
    from rich.markup import escape

    if _rich_enabled:
        console.print(f"[{style}]{glyph} {escape(str(text))}[/]", highlight=False)
    else:
        print(f"{glyph} {text}", flush=True)


def print_status_panel(title: str, lines: list[str], style: str = "green") -> None:
    """Print a highlighted status block (e.g. the final 'session ready' notice)."""
    if _rich_enabled:
        console.print()
        console.print(
            Panel(
                "\n".join(lines),
                title=f"[bold bright_{style} on default] {'✓' if style == 'green' else '✖'} {title} [/]",
                title_align="left",
                border_style=style,
                box=box.HEAVY,
                padding=(1, 2),
                expand=False,
            )
        )
    else:
        print(f"=== {title} ===", flush=True)
        for line in lines:
            print(f"  {line}", flush=True)
