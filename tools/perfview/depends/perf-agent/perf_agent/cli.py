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

"""Command line entry point.

Parses arguments, validates the environment, installs the Ctrl-C cleanup
handler and dispatches to the web or terminal front-end. Kept import-light so
``python main.py --help`` works without side effects.
"""

import argparse
import json
import asyncio
import os
import signal
import sys

from perf_agent import __version__, repo_path
from perf_agent.console import PERF_AGENT_LOGO, info_print, print_banner, set_rich_enabled

#: Default example server address (empty disables the remote example store).
#: Override via AGENT_EXAMPLE_SERVER or --example-server; "discover" locates
#: it via UDP broadcast.
DEFAULT_EXAMPLE_SERVER = os.getenv("AGENT_EXAMPLE_SERVER", "")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        The configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="LLM-driven TensorRT inference performance optimization agent.",
        # Abbreviated flags would evade the explicit-option detection used by
        # --load-session restore, so they are disabled.
        allow_abbrev=False,
    )
    parser.add_argument("--exp-name", type=str, default="profiling", help="The experiment name to use for the profiling.")
    parser.add_argument("--mode", type=str, default="web", choices=["autorun", "web"])
    parser.add_argument(
        "--default-reply",
        type=str,
        default="Please continue",
        help="The default reply is sent to the agent when it is waiting for user input.",
    )
    parser.add_argument(
        "--first-reply",
        type=str,
        default="",
        help="First user message, sent automatically when a new session starts (any mode): what to optimize "
             "(e.g. an ONNX model path or a project folder) plus requirements and context. Required in autorun mode.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help=(
            "The port to use for the web server. Will ignore when running in autorun mode. "
            "0 means use a port automatically assigned by the system."
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=repo_path("configs", "70-thoru-10.13.3.7.json"),
        help="The profiling config file to use for the profiling.",
    )
    parser.add_argument(
        "--reference-perfview-url",
        type=str,
        default=os.getenv("PERFVIEW_REFERENCE_URL", ""),
        help="Deep link to the PerfView view/selection this session was launched from "
             "(defaults to the PERFVIEW_REFERENCE_URL environment variable); shown in the "
             "web UI as a 'Reference PerfView' button.",
    )
    parser.add_argument("--disable-rich-print", action="store_true", help="Disable rich print.")
    parser.add_argument(
        "--save-intermediate-models",
        action="store_true",
        help="Keep every profiled model's weights (model.data) in the session folder. By default they are "
             "deleted once each profiling run finishes; the graph-only model.onnx is always kept (PerfView "
             "export, node statistics).",
    )
    parser.add_argument("--load-session", type=str, help="The session folder to load for the resume profiling.")
    parser.add_argument(
        "--example-server",
        type=str,
        default=DEFAULT_EXAMPLE_SERVER,
        help='The address of the example server. Use "discover" to locate it via UDP broadcast.',
    )
    parser.add_argument("--version", action="version", version=f"perf-agent {__version__}")
    return parser


#: File inside a session folder that stores the launch options for resume.
LAUNCH_OPTIONS_FILE_NAME = "launch_options.json"


def _explicit_option_dests(argv: list[str]) -> set[str]:
    """Return the dests of options the user explicitly passed on the CLI.

    A throwaway parser with every default set to ``argparse.SUPPRESS`` parses
    the same argv: with suppressed defaults the resulting namespace contains
    exactly the dests that were explicitly provided (abbreviations are
    disabled, ``=``-forms, ``--`` and positionals are handled by argparse
    itself instead of a hand-rolled walker).

    Args:
        argv: The raw command-line arguments (without the program name).

    Returns:
        Set of explicitly provided ``dest`` names.
    """
    probe = build_arg_parser()
    for action in probe._actions:
        action.default = argparse.SUPPRESS
    namespace, _ = probe.parse_known_args(argv)
    return set(vars(namespace))


def _merge_stored_launch_options(parser: argparse.ArgumentParser, args) -> None:
    """When resuming a session, use its stored launch options as defaults.

    Every option the user did NOT explicitly pass on the command line is
    filled from the session's ``launch_options.json``; explicitly passed
    values win (even when they equal the parser default), so a resumed
    session can be relaunched with adjusted settings.

    Args:
        parser: The parser (source of the registered options).
        args: The parsed namespace, updated in place.
    """
    if not args.load_session:
        return
    path = os.path.join(args.load_session, LAUNCH_OPTIONS_FILE_NAME)
    if not os.path.isfile(path):
        info_print(f"No stored launch options found at {path}; using the command line as-is.")
        return
    with open(path, "r", encoding="utf-8") as f:
        stored = json.load(f)
    explicit = _explicit_option_dests(sys.argv[1:])
    #: Options whose parser default comes from an environment variable: when
    #: that variable is set NOW, the fresh value beats the stored copy.
    env_backed = ("reference_perfview_url", "example_server")
    restored = []
    for key, value in stored.items():
        if key == "load_session" or not hasattr(args, key) or key in explicit:
            continue
        if key in env_backed and getattr(args, key):
            continue
        setattr(args, key, value)
        restored.append(key)
    if restored:
        info_print(f"Restored launch options from the session: {', '.join(sorted(restored))}")


#: Cleanup callables run on hard exit (Ctrl-C); registered by front-ends.
_exit_hooks: list = []


def register_exit_hook(hook) -> None:
    """Register a cleanup callable to run once on hard exit (Ctrl-C).

    Args:
        hook: A zero-argument callable; exceptions are swallowed.
    """
    _exit_hooks.append(hook)


def hard_exit() -> None:
    """Run the full Ctrl-C shutdown path (resume hint, cleanup, SIGKILL)."""
    _handle_ctrl_c(None, None)


def _handle_ctrl_c(signum, frame):
    """Print the resume hint, run exit hooks, kill children, exit hard."""
    from perf_agent import runtime_state
    from perf_agent.shell import kill_all_tracked_processes

    # Write straight to the real stdout: the process exits with SIGKILL, so
    # the patched/buffered stdout of the prompt UI would lose these lines.
    def _say(line: str) -> None:
        sys.__stdout__.write(line + "\n")
        sys.__stdout__.flush()

    session = runtime_state.session
    session_folder = getattr(getattr(session, "config", None), "session_folder", None)
    if session_folder:
        import shutil

        program = "perf-agent" if os.path.basename(sys.argv[0]).startswith("perf-agent") else f"python {sys.argv[0]}"
        rule = "─" * min(100, shutil.get_terminal_size().columns)
        _say("")
        _say(rule)
        _say("")
        _say("  Session saved at:")
        _say("")
        _say(f"      {session_folder}")
        _say("")
        _say("  Resume it - stored launch options are reused, new flags override them:")
        _say("")
        _say(f"      {program} --load-session {session_folder}")
        _say("")
        _say(rule)
        _say("")
    for hook in _exit_hooks:
        try:
            hook()
        except Exception:
            pass
    kill_all_tracked_processes()
    os.kill(os.getpid(), signal.SIGKILL)


def _prepare_launch_paths(parser, args) -> None:
    """Make the path options absolute and restore a resumed session's options.

    User-supplied paths are resolved with :func:`_resolve_launch_path`, so
    they mean the same from any directory. The session folder is resolved
    BEFORE the merge, which reads its stored options from it; the config path
    after it, because the merge may restore it.

    Args:
        parser: The argument parser.
        args: The parsed namespace, updated in place.

    Returns:
        None.
    """
    if args.load_session:
        args.load_session = _resolve_launch_path(args.load_session)
    _merge_stored_launch_options(parser, args)
    if args.config:
        args.config = _resolve_launch_path(args.config)


def _resolve_launch_path(value: str) -> str:
    """Resolve a user-supplied CLI path to an absolute path.

    One rule for every path option: the invocation directory wins when the
    path exists there; otherwise a path existing under the repository root
    is used (so bundled resources like ``configs/*.json`` and repo-local
    ``sessions/<ts>`` folders keep working from any directory, as they did
    when the CLI chdir'd to the repo root); a path existing nowhere is
    anchored to the invocation directory, where it will be created.

    Args:
        value: Path exactly as typed on the command line.

    Returns:
        The resolved absolute path.
    """
    if os.path.isabs(value):
        return value
    cwd_candidate = os.path.abspath(value)
    if os.path.exists(cwd_candidate):
        return cwd_candidate
    repo_candidate = repo_path(value)
    if os.path.exists(repo_candidate):
        return repo_candidate
    return cwd_candidate


def main() -> None:
    """CLI entry point: parse arguments, run preflight and start a frontend."""
    parser = build_arg_parser()
    args = parser.parse_args()
    # Applied twice on purpose: once so the merge's own prints honor an
    # explicit --disable-rich-print, and again after the merge because the
    # stored options may restore a different value.
    set_rich_enabled(not args.disable_rich_print)
    _prepare_launch_paths(parser, args)
    # Snapshot the effective launch options (absolute paths) so the session
    # can store them for --load-session resume.
    args.launch_snapshot = {
        key: value
        for key, value in vars(args).items()
        if key not in ("launch_snapshot", "load_session", "web_urls")
        and isinstance(value, (str, int, float, bool, type(None), list))
    }

    set_rich_enabled(not args.disable_rich_print)
    print_banner(
        "Perf Agent",
        f"v{__version__}  ·  LLM-driven TensorRT inference optimization",
        logo_lines=PERF_AGENT_LOGO,
    )

    # Validate the whole environment up front (config, trtexec/plugin
    # paths, remote reachability, credentials, ...) so misconfiguration stops
    # here with a readable checklist instead of failing mid-session.
    from perf_agent.preflight import run_preflight

    if not run_preflight(args):
        sys.exit(1)

    signal.signal(signal.SIGINT, _handle_ctrl_c)

    if args.mode == "autorun":
        from perf_agent.terminal import terminal_base_loop

        asyncio.run(terminal_base_loop(args))
    elif args.mode == "web":
        from perf_agent.web import web_base_loop

        web_base_loop(args)
    else:  # unreachable thanks to argparse choices, kept as a guard
        info_print(f"Invalid mode: {args.mode}. Valid modes are: autorun, web")
        sys.exit(1)
