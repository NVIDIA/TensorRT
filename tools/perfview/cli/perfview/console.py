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

"""Console styling for the perfview CLI.

The same visual language as the server launcher (app/serve.py): a compact
banner with the brand mark, dim rules, aligned key/value lines and glyph
status lines (`●` step, `✔` success, `⚠` warning, `✖` error). Colors are
emitted only on a TTY and respect NO_COLOR.
"""
import os
import sys
import time


def _supports_color():
    """Whether the current stdout is a TTY that can render ANSI colors.

    Returns:
        True when stdout is a terminal and NO_COLOR is not set.
    """
    return sys.stdout.isatty() and os.getenv("NO_COLOR") is None


class Style:
    """ANSI style fragments, empty strings when the terminal has no colors.

    Attributes are plain escape-code strings (BOLD, DIM, CYAN, BLUE, GREEN,
    YELLOW, RED, UNDERLINE, RESET) usable directly in f-strings.
    """

    def __init__(self, enabled):
        """Initialize the fragments.

        Args:
            enabled: Emit real escape codes when True, empty strings otherwise.
        """
        self.BOLD = "\033[1m" if enabled else ""
        self.DIM = "\033[2m" if enabled else ""
        self.CYAN = "\033[36m" if enabled else ""
        self.BLUE = "\033[34m" if enabled else ""
        self.GREEN = "\033[32m" if enabled else ""
        self.YELLOW = "\033[33m" if enabled else ""
        self.RED = "\033[31m" if enabled else ""
        self.UNDERLINE = "\033[4m" if enabled else ""
        self.RESET = "\033[0m" if enabled else ""


S = Style(_supports_color())

#: Width of the dim horizontal rules (matches the server banner).
RULE_WIDTH = 62


def _print(line):
    """Print one line, degrading unencodable glyphs instead of crashing.

    Windows pipes/redirects can leave sys.stdout on a legacy code page
    (cp1252/gbk) that cannot encode the status glyphs; those characters are
    replaced rather than raising UnicodeEncodeError mid-command.

    Args:
        line: The text to print.

    Returns:
        None.
    """
    try:
        print(line)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(line.encode(encoding, errors="replace").decode(encoding, errors="replace"))


def rule():
    """Print one dim horizontal rule line.

    Returns:
        None.
    """
    _print(f"  {S.DIM}{'─' * RULE_WIDTH}{S.RESET}")


def banner(version, action, server, source=None):
    """Print the CLI banner: brand line, the action, the target server.

    Args:
        version: The perfview package version string.
        action: One-line description of what this invocation does.
        server: The PerfView server URL the CLI talks to.
        source: Where the server URL came from ("environment", "config",
            "prompt"), shown as a dim note after the URL; None omits it.

    Returns:
        None.
    """
    _print(f"\n  {S.BOLD}{S.CYAN}PerfView{S.RESET} {S.DIM}CLI · v{version}{S.RESET}")
    rule()
    _print(kv_line("action", action))
    # The note is appended AFTER the underline is closed, so only the URL
    # itself is underlined.
    server_display = f"{S.UNDERLINE}{server}{S.RESET}" if server else "-"
    if source:
        server_display += f" {S.DIM}(from {source}){S.RESET}"
    _print(kv_line("server", server_display))
    rule()


def kv_line(key, value):
    """Format one aligned key/value line of the banner.

    Args:
        key: Left column label.
        value: Right column value (may contain style fragments).

    Returns:
        The formatted line (not printed).
    """
    return f"    {S.DIM}{key:<9}{S.RESET}{value}"


def step(message):
    """Print a progress step line (cyan dot).

    Args:
        message: The step description.

    Returns:
        None.
    """
    _print(f"  {S.CYAN}●{S.RESET} {message}")


def info(message):
    """Print a secondary information line (dim dot).

    Args:
        message: The information text.

    Returns:
        None.
    """
    _print(f"  {S.DIM}· {message}{S.RESET}")


def success(message):
    """Print a success line (green check).

    Args:
        message: The success text.

    Returns:
        None.
    """
    _print(f"  {S.GREEN}✔{S.RESET} {message}")


def warn(message):
    """Print a warning line (yellow glyph).

    Args:
        message: The warning text.

    Returns:
        None.
    """
    _print(f"  {S.YELLOW}⚠{S.RESET} {message}")


def error(message):
    """Print an error line (red cross).

    Args:
        message: The error text.

    Returns:
        None.
    """
    _print(f"  {S.RED}✖{S.RESET} {message}")


def result(label, url):
    """Print the final result block: a success line with the view URL.

    Args:
        label: What was produced (e.g. "View created").
        url: The URL to show (underlined on TTYs).

    Returns:
        None.
    """
    rule()
    success(f"{label}: {S.BOLD}{S.UNDERLINE}{url}{S.RESET}")
    print()


def missing_server_hint():
    """Print the guidance shown when no PerfView server is configured.

    Returns:
        None.
    """
    error("No PerfView server is configured yet.")
    info("Enter it once below; after the connection check it is stored in")
    info(f"~/.perfview/config.json (the {S.BOLD}PERFVIEW_SERVER{S.RESET}{S.DIM} environment variable{S.RESET}")
    info("always overrides it). The URL is the address you open in the browser.")


class _Progress:
    """Show a live byte counter on terminals and only start/end lines in logs."""

    def __init__(self, title, total):
        """Print the start line.

        Args:
            title: What is being transferred.
            total: Total size in bytes (may be 0/None when unknown).
        """
        size = f" ({_human_bytes(total)})" if total else ""
        step(f"{title}{size}")
        self._total = total
        self._transferred = 0
        self._interactive = sys.stdout.isatty() and bool(total)
        self._started = time.monotonic()
        self._percent = -1

    def update(self, n):
        """Track progress, redrawing at most once per percentage point.

        Args:
            n: Number of bytes just transferred.

        Returns:
            None.
        """
        self._transferred += n
        if not self._interactive:
            return
        percent = min(100, 100 * self._transferred // self._total)
        if percent == self._percent:
            return
        self._percent = percent
        bar = "#" * (percent // 5)
        elapsed = max(time.monotonic() - self._started, 0.001)
        rate = _human_bytes(self._transferred / elapsed)
        print(f"\r    {percent:3d}% |{bar:<20}| {_human_bytes(self._transferred):>10} {rate:>10}/s",
              end="", flush=True)

    def close(self):
        """Print the completion line when the transfer finished.

        Returns:
            None.
        """
        if self._percent >= 0:
            print()
        elif not self._total or self._transferred >= self._total:
            info("done")


def _human_bytes(count):
    """Format a byte count like "12.3 MB".

    Args:
        count: Number of bytes.

    Returns:
        Human-readable size string.
    """
    value = float(count)
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024


def progress_bar(title, total):
    """Create a byte progress bar in the CLI's visual style.

    Args:
        title: Label shown before the bar.
        total: Total transfer size in bytes.

    Returns:
        An object with update(n) and close() methods.
    """
    return _Progress(title, total)
