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

"""PerfView server launcher: a clean CLI-style startup banner + a quiet uvicorn.

Usage:
    python -m app.serve --host 0.0.0.0 --port 18899 --workers 8

Prints a compact, colorized summary of the effective configuration (server
URL, API docs, database backend, data roots, workers) and then runs uvicorn
with its own logging reduced to warnings, so the terminal stays clean.
"""
import argparse
import os
import sys

import uvicorn


def _supports_color() -> bool:
    """Whether the current stdout is a TTY that can render ANSI colors.

    Returns:
        True when stdout is a terminal and NO_COLOR is not set.
    """
    return sys.stdout.isatty() and os.getenv("NO_COLOR") is None


class Style:
    """ANSI style fragments, empty strings when the terminal has no colors.

    Attributes are plain escape-code strings (BOLD, DIM, CYAN, BLUE, GREEN,
    UNDERLINE, RESET) usable directly in f-strings.
    """

    def __init__(self, enabled: bool):
        """Initialize the fragments.

        Args:
            enabled: Emit real escape codes when True, empty strings otherwise.
        """
        self.BOLD = "\033[1m" if enabled else ""
        self.DIM = "\033[2m" if enabled else ""
        self.CYAN = "\033[36m" if enabled else ""
        self.BLUE = "\033[34m" if enabled else ""
        self.GREEN = "\033[32m" if enabled else ""
        self.UNDERLINE = "\033[4m" if enabled else ""
        self.RESET = "\033[0m" if enabled else ""


def _database_summary() -> str:
    """One-line description of the configured database backend.

    Returns:
        "mysql · user@host:port/name" for MySQL, otherwise
        "sqlite · <path-to-db-file>" derived from the data root.
    """
    backend = os.getenv("PERFVIEW_DATABASE", "sqlite")
    if backend == "mysql":
        host = os.getenv("PERFVIEW_DB_HOST", "127.0.0.1")
        port = os.getenv("PERFVIEW_DB_PORT", "3306")
        name = os.getenv("PERFVIEW_DB_NAME", "trt_perf_view_dev")
        user = os.getenv("PERFVIEW_DB_USER", "root")
        return f"mysql · {user}@{host}:{port}/{name}"
    data_root = os.getenv("PERFVIEW_DATA_ROOT", "./datas")
    return f"sqlite · {os.path.join(data_root, 'perfview.db')}"


LOGO = [
    "██████╗ ███████╗██████╗ ███████╗██╗   ██╗██╗███████╗██╗    ██╗",
    "██╔══██╗██╔════╝██╔══██╗██╔════╝██║   ██║██║██╔════╝██║    ██║",
    "██████╔╝█████╗  ██████╔╝█████╗  ██║   ██║██║█████╗  ██║ █╗ ██║",
    "██╔═══╝ ██╔══╝  ██╔══██╗██╔══╝  ╚██╗ ██╔╝██║██╔══╝  ██║███╗██║",
    "██║     ███████╗██║  ██║██║      ╚████╔╝ ██║███████╗╚███╔███╔╝",
    "╚═╝     ╚══════╝╚═╝  ╚═╝╚═╝       ╚═══╝  ╚═╝╚══════╝ ╚══╝╚══╝ ",
]

# 256-color cyan-to-blue gradient, one shade per logo row.
LOGO_GRADIENT = [51, 45, 39, 38, 33, 27]


def _logo_lines(colored: bool) -> list:
    """The wordmark lines, optionally wrapped in a per-row color gradient.

    Args:
        colored: Apply the cyan-to-blue gradient when True.

    Returns:
        List of printable logo lines (indented by two spaces).
    """
    if not colored:
        return ["  " + row for row in LOGO]
    return [f"  \033[38;5;{LOGO_GRADIENT[i]}m{row}\033[0m" for i, row in enumerate(LOGO)]


def print_banner(host: str, port: int, workers: int) -> None:
    """Print the startup banner: the PerfView wordmark plus a configuration summary.

    Args:
        host: Interface uvicorn will bind to.
        port: TCP port uvicorn will listen on.
        workers: Number of worker processes (0 means the single-process mode).
    """
    # Imported lazily: app.core.config creates the data directories at import
    # time, which must not happen for `--help`/argparse-error runs (this
    # function only executes when the server is really about to start).
    from app.core.config import SERVER_VERSION

    s = Style(_supports_color())
    shown_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{shown_host}:{port}"
    data_root = os.getenv("PERFVIEW_DATA_ROOT", "./datas")
    reference_root = os.getenv("PERFVIEW_REFERENCE_DATA_ROOT", os.path.join(data_root, "reference"))

    def row(label: str, value: str) -> str:
        """Format one aligned key/value line of the banner."""
        return f"    {s.DIM}{label:<10}{s.RESET}{value}"

    try:
        term_width = os.get_terminal_size().columns
    except OSError:
        term_width = 80

    lines = [""]
    if term_width >= 66:
        lines += _logo_lines(_supports_color())
        lines += ["", f"  {s.DIM}v{SERVER_VERSION} · ONNX & TensorRT performance analysis{s.RESET}"]
    else:
        lines += [f"  {s.CYAN}{s.BOLD}▎PerfView{s.RESET} {s.DIM}v{SERVER_VERSION} — ONNX · TensorRT performance analysis{s.RESET}"]
    lines += [
        f"  {s.DIM}{'─' * min(62, term_width - 4)}{s.RESET}",
        row("server", f"{s.UNDERLINE}{s.CYAN}{url}{s.RESET}"),
        row("api docs", f"{s.UNDERLINE}{s.CYAN}{url}/docs{s.RESET}"),
        row("database", _database_summary()),
        row("data", data_root),
        row("reference", reference_root),
        row("workers", str(max(workers, 1))),
        "",
        f"  {s.GREEN}●{s.RESET} Serving — press {s.BOLD}Ctrl+C{s.RESET} to stop.",
        "",
    ]
    print("\n".join(lines), flush=True)


def main() -> None:
    """Parse the CLI arguments, print the banner and run uvicorn quietly.

    Recognized arguments: --host (default 0.0.0.0), --port (default 18899)
    and --workers (default 0 = single process). Uvicorn runs with
    log_level=warning and access logs disabled, so only genuine problems
    reach the terminal.

    PERFVIEW_WORKER_HEALTHCHECK_TIMEOUT (seconds, default 60) sets how long
    the supervisor waits for a worker's health ping before killing it. The
    ping is answered by a thread that needs the GIL, so a long GIL-holding
    call (ONNX shape inference on a large model, a worker paging its heap
    back in from swap) would get a busy worker killed mid request under
    uvicorn's 5 second default; hence the generous default.
    """
    parser = argparse.ArgumentParser(prog="perfview-server", description="Run the PerfView server.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18899)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    print_banner(args.host, args.port, args.workers)
    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        workers=args.workers if args.workers > 0 else None,
        log_level="warning",
        access_log=False,
        timeout_worker_healthcheck=int(os.getenv("PERFVIEW_WORKER_HEALTHCHECK_TIMEOUT", "60")),
    )


if __name__ == "__main__":
    main()
