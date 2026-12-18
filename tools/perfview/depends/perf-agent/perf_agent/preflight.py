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

"""Startup environment preflight checks.

Runs before the optimization session starts and validates everything the run
will depend on later, so misconfiguration surfaces as one friendly checklist
instead of a mid-session stack trace:

* fatal (stop the program): an autorun session without ``--first-reply``
  (nothing tells it what to optimize), missing/invalid profiling config,
  broken ``profiling_command`` template, missing trtexec or plugin ``.so``
  files (checked on the profiling target - locally, or over SSH when the config
  mode is remote), unreachable remote device / failed SSH login, missing
  ``sshpass``, missing ``LLM_API_BASE``/``LLM_MODEL``/``LLM_API_KEY``,
  missing prompt resources, and a
  remote plugin compilation without any device information;
* warnings (continue): missing/broken ``plugin_compiler`` section (plugin
  compilation unavailable), ``PERFVIEW_SERVER`` unset (PerfView links will not work).
"""

import json
import os
import re
import shlex
import shutil
import socket
import subprocess
from dataclasses import dataclass
from string import Formatter

from perf_agent import repo_path
from perf_agent.compaction import compaction_threshold_tokens
from perf_agent.config import llm_token_limits_from_env, validate_profiling_config
from perf_agent.console import info_print, print_check, print_error, print_summary_rule

OK, WARN, FAIL = "ok", "warn", "fail"

#: Placeholders the profiling_command template is allowed / required to use.
ALLOWED_COMMAND_FIELDS = {"onnx_model_path", "default_options", "timing_cache_option", "extra_options"}
REQUIRED_COMMAND_FIELDS = {"onnx_model_path"}

#: Plugin path options; both can be given multiple times.
_PLUGIN_OPTION_PATTERN = re.compile(r"--(?:staticPlugins|plugins)=([^\s\\'\"]+)")

#: Seconds for the raw TCP reachability probe of the remote device.
TCP_CONNECT_TIMEOUT_SECONDS = 5
#: Attempts for the TCP probe (tolerates transient network hiccups).
TCP_CONNECT_ATTEMPTS = 3
#: Seconds for the SSH login + remote file checks.
SSH_CHECK_TIMEOUT_SECONDS = 20


def _tcp_reachable(ip: str, port: int) -> tuple[bool, str]:
    """Probe ip:port with retries; returns (reachable, last_error)."""
    last_error = ""
    for _attempt in range(TCP_CONNECT_ATTEMPTS):
        try:
            with socket.create_connection((ip, port), timeout=TCP_CONNECT_TIMEOUT_SECONDS):
                return True, ""
        except OSError as e:
            last_error = str(e)
    return False, last_error


@dataclass
class CheckResult:
    status: str  # ok / warn / fail
    name: str
    detail: str = ""


def _extract_plugin_paths(profiling_config: dict) -> list[str]:
    """Collect every --staticPlugins=/--plugins= path from the config."""
    from perf_agent.plugin_compiler import normalize_command

    sources = list(profiling_config.get("default_options", []) or [])
    sources.append(normalize_command(profiling_config.get("profiling_command", "")))
    paths: list[str] = []
    for text in sources:
        for match in _PLUGIN_OPTION_PATTERN.findall(str(text)):
            for path in match.split(","):
                if path and path not in paths:
                    paths.append(path)
    return paths


def _extract_trtexec_path(profiling_command: str) -> str | None:
    """Return the executable token of the profiling command (skips VAR=VAL prefixes)."""
    try:
        tokens = shlex.split(profiling_command.replace("\\\n", " ").replace("\\", " "))
    except ValueError:
        tokens = profiling_command.split()
    for token in tokens:
        if "=" in token and not token.startswith(("/", "./", "~")):
            continue  # environment prefix like FOO=bar
        return token
    return None


def _template_fields(template: str) -> set[str]:
    return {field for _, field, _, _ in Formatter().parse(template) if field}


# ----------------------------------------------------------------------
# Individual checks
# ----------------------------------------------------------------------

def _check_first_reply(args, results: list[CheckResult]) -> None:
    """Require a first message for a new unattended (autorun) session.

    The optimization target (an ONNX model, a project, ...) is only learned
    from the conversation, so a new autorun session needs ``--first-reply``
    to carry it; a resumed session continues from its history.

    Args:
        args: The parsed CLI namespace.
        results: Check results, appended in place.

    Returns:
        None.
    """
    if args.mode != "autorun" or args.load_session:
        return
    if args.first_reply.strip():
        results.append(CheckResult(OK, "First message", "provided via --first-reply"))
    else:
        results.append(CheckResult(
            FAIL, "First message",
            "autorun needs --first-reply describing what to optimize (e.g. the ONNX model path) and the requirements",
        ))


def _load_config(args, results: list[CheckResult]) -> dict | None:
    if not os.path.isfile(args.config):
        results.append(CheckResult(FAIL, "Profiling config", f"file not found: {args.config}"))
        return None
    try:
        with open(args.config, "r") as f:
            config = json.load(f)
    except json.JSONDecodeError as e:
        results.append(CheckResult(FAIL, "Profiling config", f"invalid JSON in {args.config}: {e}"))
        return None

    missing = [key for key in ("description", "profiling_command") if key not in config]
    if missing:
        results.append(CheckResult(FAIL, "Profiling config", f"{args.config} is missing required field(s): {', '.join(missing)}"))
        return None

    results.append(CheckResult(OK, "Profiling config", args.config))
    return config


def _check_profiling_command(config: dict, results: list[CheckResult]) -> None:
    from perf_agent.plugin_compiler import normalize_command

    fields = _template_fields(normalize_command(config["profiling_command"]))
    unknown = fields - ALLOWED_COMMAND_FIELDS
    missing = REQUIRED_COMMAND_FIELDS - fields
    if unknown:
        results.append(CheckResult(FAIL, "profiling_command", f"unknown placeholder(s) {{{', '.join(sorted(unknown))}}}; allowed: {{{', '.join(sorted(ALLOWED_COMMAND_FIELDS))}}}"))
    elif missing:
        results.append(CheckResult(FAIL, "profiling_command", f"missing required placeholder {{{', '.join(sorted(missing))}}}"))
    else:
        results.append(CheckResult(OK, "profiling_command", "template placeholders are valid"))


def _check_local_target(trtexec: str | None, plugin_paths: list[str], results: list[CheckResult]) -> None:
    """Local profiling: trtexec and plugin files must exist on this machine."""
    if trtexec is None:
        results.append(CheckResult(FAIL, "trtexec", "could not determine the executable from profiling_command"))
    elif os.path.sep in trtexec:
        if os.path.isfile(trtexec) and os.access(trtexec, os.X_OK):
            results.append(CheckResult(OK, "trtexec", trtexec))
        else:
            results.append(CheckResult(FAIL, "trtexec", f"not found or not executable: {trtexec} (from profiling_command)"))
    elif shutil.which(trtexec):
        results.append(CheckResult(OK, "trtexec", shutil.which(trtexec)))
    else:
        results.append(CheckResult(FAIL, "trtexec", f"'{trtexec}' not found on PATH"))

    for path in plugin_paths:
        if os.path.isfile(path):
            results.append(CheckResult(OK, "Plugin", path))
        else:
            results.append(CheckResult(FAIL, "Plugin", f"file not found: {path} (from --staticPlugins/--plugins)"))


def _check_remote_target(config: dict, trtexec: str | None, plugin_paths: list[str], results: list[CheckResult]) -> None:
    """Remote profiling: device reachable, SSH login works, files exist there.

    The device lives in the top-level ``remote_device`` section
    (ip/port/username/password/workspace), only read when mode is remote.
    """
    # Presence of the section and credentials is owned by the shared
    # validator (the same rule every frontend enforces at session start).
    config_error = validate_profiling_config(config)
    if config_error is not None:
        results.append(CheckResult(FAIL, "Remote device", config_error))
        return
    remote = config["remote_device"]

    if shutil.which("sshpass") is None:
        results.append(CheckResult(FAIL, "sshpass", "not installed (required for remote profiling): sudo apt install sshpass"))
        return

    ip, port = remote["ip"], int(remote.get("port", 22))
    target = f"{remote['username']}@{ip}:{port}"

    reachable, error = _tcp_reachable(ip, port)
    if not reachable:
        results.append(CheckResult(FAIL, "Remote device", f"{target} unreachable ({TCP_CONNECT_ATTEMPTS} attempts x {TCP_CONNECT_TIMEOUT_SECONDS}s): {error}"))
        return

    # One SSH session validates the login and checks every remote file.
    probes = ["echo __SSH_OK__"]
    if trtexec is not None:
        probes.append(f'if [ -x "{trtexec}" ]; then echo __TRT_OK__; else echo __TRT_MISS__; fi')
    for index, path in enumerate(plugin_paths):
        probes.append(f'if [ -e "{path}" ]; then echo __PLUGIN_OK_{index}__; else echo __PLUGIN_MISS_{index}__; fi')

    from perf_agent.profiling import SSH_COMMON_OPTIONS  # single source of truth for ssh flags

    command = f"sshpass -e ssh -p {port} {SSH_COMMON_OPTIONS} {remote['username']}@{ip} '{'; '.join(probes)}'"
    envars = os.environ.copy()
    envars["SSHPASS"] = remote["password"]
    try:
        proc = subprocess.run(command, shell=True, env=envars, capture_output=True, text=True, timeout=SSH_CHECK_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        results.append(CheckResult(FAIL, "SSH login", f"{target} did not answer within {SSH_CHECK_TIMEOUT_SECONDS}s"))
        return

    output = proc.stdout
    if "__SSH_OK__" not in output:
        error_tail = (proc.stderr or proc.stdout).strip().splitlines()
        results.append(CheckResult(FAIL, "SSH login", f"{target} login failed: {error_tail[-1] if error_tail else 'no output'}"))
        return
    results.append(CheckResult(OK, "Remote device", f"{target} reachable, SSH login ok"))

    if trtexec is not None:
        if "__TRT_OK__" in output:
            results.append(CheckResult(OK, "trtexec (remote)", trtexec))
        else:
            results.append(CheckResult(FAIL, "trtexec (remote)", f"not found or not executable on {ip}: {trtexec}"))
    for index, path in enumerate(plugin_paths):
        if f"__PLUGIN_OK_{index}__" in output:
            results.append(CheckResult(OK, "Plugin (remote)", path))
        else:
            results.append(CheckResult(FAIL, "Plugin (remote)", f"not found on {ip}: {path} (from --staticPlugins/--plugins)"))


def _check_plugin_compiler(config: dict, results: list[CheckResult]) -> None:
    """Validate the plugin_compiler section (mode, command, compile device).

    A missing/broken section only degrades plugin compilation (warning);
    a configuration contradiction (invalid mode, or remote compilation with
    no device information from plugin_compiler.remote_device nor the
    top-level remote_device) is fatal. The fatal/warning split comes from
    :func:`validate_plugin_compiler_config`.
    """
    from perf_agent.plugin_compiler import (
        extract_device,
        normalize_command,
        resolve_compile_device,
        validate_plugin_compiler_config,
    )

    plugin_compiler = config.get("plugin_compiler")
    if plugin_compiler is None:
        results.append(CheckResult(WARN, "plugin_compiler", "not configured - plugin compilation (BuildPluginV2/V3) will be unavailable"))
        return

    error = validate_plugin_compiler_config(config)
    if error:
        fatal, message = error
        if fatal:
            results.append(CheckResult(FAIL, "plugin_compiler", message))
        else:
            results.append(CheckResult(WARN, "plugin_compiler", f"{message} - plugin compilation will be unavailable"))
        return

    mode = plugin_compiler.get("mode", "native")
    command = normalize_command(plugin_compiler.get("command", ""))
    if mode == "native":
        # The compile command runs on this machine; probe its executable.
        binary = _extract_trtexec_path(command)
        if binary and os.path.sep not in binary and shutil.which(binary) is None:
            results.append(CheckResult(WARN, "plugin_compiler", f"native mode, but '{binary}' is not on PATH - plugin compilation may fail"))
        elif binary and os.path.sep in binary and not os.path.isfile(binary):
            results.append(CheckResult(WARN, "plugin_compiler", f"native mode, but compiler not found: {binary} - plugin compilation may fail"))
        else:
            results.append(CheckResult(OK, "plugin_compiler", f"native mode, command: {binary or command[:40]}"))
        return

    # Remote compilation: report (and probe) the compile device.
    device = resolve_compile_device(config)
    dedicated = extract_device(plugin_compiler) is not None
    target = f"{device['username']}@{device['ip']}:{int(device.get('port', 22))}"
    if not dedicated:
        results.append(CheckResult(OK, "plugin_compiler", f"remote mode - compiles on the profiling device {target}"))
        return

    # A dedicated compile device gets its own reachability + login probe.
    reachable, error = _tcp_reachable(device["ip"], int(device.get("port", 22)))
    if not reachable:
        results.append(CheckResult(FAIL, "plugin_compiler", f"compile device {target} unreachable ({TCP_CONNECT_ATTEMPTS} attempts x {TCP_CONNECT_TIMEOUT_SECONDS}s): {error}"))
        return

    from perf_agent.profiling import SSH_COMMON_OPTIONS

    envars = os.environ.copy()
    envars["SSHPASS"] = device["password"]
    command_line = (
        f"sshpass -e ssh -p {int(device.get('port', 22))} {SSH_COMMON_OPTIONS} "
        f"{device['username']}@{device['ip']} 'echo __SSH_OK__'"
    )
    try:
        proc = subprocess.run(command_line, shell=True, env=envars, capture_output=True, text=True, timeout=SSH_CHECK_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        results.append(CheckResult(FAIL, "plugin_compiler", f"compile device {target} did not answer within {SSH_CHECK_TIMEOUT_SECONDS}s"))
        return
    if "__SSH_OK__" not in proc.stdout:
        error_tail = (proc.stderr or proc.stdout).strip().splitlines()
        results.append(CheckResult(FAIL, "plugin_compiler", f"compile device {target} SSH login failed: {error_tail[-1] if error_tail else 'no output'}"))
        return
    results.append(CheckResult(OK, "plugin_compiler", f"remote mode - dedicated compile device {target} reachable, SSH login ok"))


def _check_environment(args, results: list[CheckResult]) -> None:
    if os.environ.get("LLM_API_BASE"):
        results.append(CheckResult(OK, "LLM API base", os.environ["LLM_API_BASE"]))
    else:
        results.append(CheckResult(FAIL, "LLM API base", "LLM_API_BASE is not set - point it at your LLM provider's OpenAI-compatible endpoint"))

    if os.environ.get("LLM_MODEL"):
        results.append(CheckResult(OK, "LLM model", os.environ["LLM_MODEL"]))
    else:
        results.append(CheckResult(FAIL, "LLM model", "LLM_MODEL is not set - choose a model offered by your LLM provider"))

    if os.environ.get("LLM_API_KEY"):
        results.append(CheckResult(OK, "LLM API key", f"{os.environ['LLM_API_KEY'][:8]}..."))
    else:
        results.append(CheckResult(FAIL, "LLM API key", "LLM_API_KEY is not set - get one from your LLM provider"))

    try:
        max_tokens, context_window = llm_token_limits_from_env()
    except ValueError as e:
        results.append(CheckResult(FAIL, "LLM token limits", f"LLM_MAX_TOKENS / LLM_CONTEXT_WINDOW must be integers: {e}"))
    else:
        threshold = compaction_threshold_tokens(context_window)
        if max_tokens > context_window - threshold:
            results.append(CheckResult(
                FAIL, "LLM token limits",
                f"LLM_MAX_TOKENS={max_tokens} does not fit above the compaction threshold ({threshold} of "
                f"LLM_CONTEXT_WINDOW={context_window}) - lower LLM_MAX_TOKENS or fix LLM_CONTEXT_WINDOW",
            ))
        else:
            results.append(CheckResult(
                OK, "LLM token limits",
                f"context window {context_window}, max output {max_tokens}, compaction from {threshold} prompt tokens",
            ))

    if not os.path.isdir(repo_path("agents")):
        results.append(CheckResult(FAIL, "Prompt resources", f"agents/ not found under {repo_path()} - use a repository checkout (pip install -e .)"))
    else:
        results.append(CheckResult(OK, "Prompt resources", "agents/"))

    if not os.environ.get("PERFVIEW_SERVER"):
        results.append(CheckResult(WARN, "PerfView", "PERFVIEW_SERVER is not set - PerfView links will show a configuration error"))


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def run_preflight(args) -> bool:
    """Run all checks, print the checklist, and return whether startup may continue."""
    results: list[CheckResult] = []

    _check_first_reply(args, results)
    config = _load_config(args, results)
    if config is not None:
        _check_profiling_command(config, results)
        from perf_agent.plugin_compiler import normalize_command
        trtexec = _extract_trtexec_path(normalize_command(config["profiling_command"]))
        plugin_paths = _extract_plugin_paths(config)
        # The top-level config "mode" decides native vs remote profiling.
        profiling_mode = config.get("mode", "native")
        if profiling_mode not in ("native", "remote"):
            results.append(CheckResult(FAIL, "Profiling mode", f"config 'mode' must be native or remote, got {profiling_mode!r}"))
        elif profiling_mode == "remote":
            _check_remote_target(config, trtexec, plugin_paths, results)
        else:
            if "mode" not in config:
                results.append(CheckResult(WARN, "Profiling mode", "config has no 'mode' field - defaulting to native profiling"))
            _check_local_target(trtexec, plugin_paths, results)
        _check_plugin_compiler(config, results)
    _check_environment(args, results)

    print_summary_rule("Preflight Checks")
    for result in results:
        print_check(result.status, result.name, result.detail)

    failures = [r for r in results if r.status == FAIL]
    warnings = [r for r in results if r.status == WARN]
    if failures:
        info_print("")
        print_error("Preflight", f"{len(failures)} fatal issue(s) above must be fixed before the agent can run.")
        return False
    if warnings:
        info_print(f"Preflight passed with {len(warnings)} warning(s) - continuing.")
    return True
