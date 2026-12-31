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

"""Plugin compilation driven by the ``plugin_compiler`` config section.

The profiling config declares HOW plugins are compiled::

    "plugin_compiler": {
        "mode": "native",                     // "native" or "remote"
        "command": "nvcc ... {input_file} -o {output_file}",
        "timeout": 600                        // optional, seconds
    }

``command`` is a user-defined bash command with two placeholders:
``{input_file}`` (the rendered ``.cu`` source) and ``{output_file}`` (the
``.so`` to produce). It may be a single string or a list of strings that are
joined with spaces (recommended for readability in JSON).

Device information lives in ``remote_device`` sections
(``ip``/``port``/``username``/``password``/``workspace``): the top-level
``remote_device`` describes the profiling device (only read when the config
``mode`` is remote), and an optional ``plugin_compiler.remote_device``
selects a dedicated compile machine - when absent, the top-level
``remote_device`` is inherited. Remote compilation with no device
information available at all is a configuration error.

The compile mode combines with the profiling mode (the top-level config
``mode``) as follows:

* native compile + native profiling: ``{input_file}``/``{output_file}`` are
  local paths; nothing is transferred;
* native compile + remote profiling: local paths; the produced ``.so`` is
  uploaded to the profiling device automatically and later profiling runs
  reference the REMOTE path;
* remote compile + remote profiling: the ``.cu`` is uploaded to the compile
  device and ``{input_file}``/``{output_file}`` are REMOTE paths. When the
  compile device IS the profiling device the ``.so`` stays in place; when a
  dedicated compile device differs from the profiling device the ``.so`` is
  bridged automatically (downloaded locally, then uploaded to the profiling
  device) so later profiling runs can always load it;
* remote compile + native profiling: REMOTE paths on the compile device, and
  the ``.so`` is downloaded back automatically so local profiling can use it.
"""

import os
import posixpath
import subprocess
from dataclasses import dataclass
from string import Formatter

from perf_agent.config import is_remote_profiling
from perf_agent.console import info_print
from perf_agent.shell import run_monitored_command

#: Placeholders the compile command must use.
REQUIRED_COMMAND_PLACEHOLDERS = {"input_file", "output_file"}

#: Default seconds allowed for one compile (CUTLASS-heavy kernels are slow).
DEFAULT_COMPILE_TIMEOUT_SECONDS = 600

#: Modes accepted by ``plugin_compiler.mode``.
VALID_MODES = ("native", "remote")


@dataclass
class CompileOutcome:
    """Result of a plugin compilation."""

    ok: bool
    message: str
    #: Path to pass to trtexec (--staticPlugins/--plugins) for profiling:
    #: local for native+native, remote for the remote-profiling combinations.
    profiling_so_path: str = ""
    #: Local .so path when one exists (native mode only).
    local_so_path: str = ""


def normalize_command(command) -> str:
    """Accept the command as a string or a list of lines joined with spaces."""
    if isinstance(command, (list, tuple)):
        return " ".join(str(part).strip() for part in command if str(part).strip())
    return str(command or "")


def extract_device(section: dict | None) -> dict | None:
    """Return the ``remote_device`` object of a config section (``None`` if unusable)."""
    if not isinstance(section, dict):
        return None
    device = section.get("remote_device")
    if not isinstance(device, dict) or not device.get("ip"):
        return None
    return device


def resolve_compile_device(profiling_config: dict) -> dict | None:
    """Device used for remote compilation.

    ``plugin_compiler.remote_device`` wins when present; otherwise the
    top-level ``remote_device`` is inherited. ``None`` when neither exists.
    """
    return extract_device(profiling_config.get("plugin_compiler")) or extract_device(profiling_config)


def validate_plugin_compiler_config(profiling_config: dict) -> tuple[bool, str] | None:
    """Validate the plugin_compiler section of a profiling config.

    Args:
        profiling_config: The full profiling config dict.

    Returns:
        ``None`` when the section is usable, otherwise ``(fatal, message)``:
        ``fatal`` is True for configuration contradictions (invalid mode,
        remote compilation without any device information) and False for
        degradations that merely make plugin compilation unavailable.
    """
    plugin_compiler = profiling_config.get("plugin_compiler")
    if not isinstance(plugin_compiler, dict):
        return False, "plugin_compiler is not configured in the profiling config"

    mode = plugin_compiler.get("mode", "native")
    if mode not in VALID_MODES:
        return True, f"plugin_compiler.mode must be one of {VALID_MODES}, got {mode!r}"

    if mode == "remote":
        device = resolve_compile_device(profiling_config)
        if not isinstance(device, dict) or not all(device.get(k) for k in ("ip", "username", "password")):
            return True, (
                "plugin_compiler.mode='remote' needs device information: provide "
                "plugin_compiler.remote_device (ip/username/password), or use profiling "
                "mode 'remote' so the top-level remote_device can be inherited"
            )

    command = normalize_command(plugin_compiler.get("command", ""))
    fields = {field for _, field, _, _ in Formatter().parse(command) if field}
    missing = REQUIRED_COMMAND_PLACEHOLDERS - fields
    if missing:
        return False, f"plugin_compiler.command is missing placeholder(s): {', '.join(sorted('{' + m + '}' for m in missing))}"
    unknown = fields - REQUIRED_COMMAND_PLACEHOLDERS
    if unknown:
        return False, f"plugin_compiler.command has unknown placeholder(s): {', '.join(sorted('{' + u + '}' for u in unknown))}"
    return None


def _ssh_parts(remote_device: dict) -> tuple[int, str, str, dict]:
    """Resolve the pieces shared by the device's ssh and scp commands.

    Args:
        remote_device: Device dict with ip/username/password and optional port.

    Returns:
        ``(port, common_options, user@ip, env)`` where env carries SSHPASS.
    """
    from perf_agent.profiling import SSH_COMMON_OPTIONS

    port = int(remote_device.get("port", 22))
    envars = os.environ.copy()
    envars["SSHPASS"] = remote_device["password"]
    target = f"{remote_device['username']}@{remote_device['ip']}"
    return port, SSH_COMMON_OPTIONS, target, envars


def _run_remote(remote_device: dict, subcmd: str, timeout: float) -> tuple[bool, str]:
    """Run one shell command on the device over ssh.

    Args:
        remote_device: Device dict (see :func:`_ssh_parts`).
        subcmd: The remote command (must not contain single quotes).
        timeout: Seconds before the ssh call is killed.

    Returns:
        ``(success, error_message)``.
    """
    port, options, target, envars = _ssh_parts(remote_device)
    result = run_monitored_command(f"sshpass -e ssh -p {port} {options} {target} '{subcmd}'", envars=envars, timeout=timeout)
    return result.success, result.error_message


def _transfer(remote_device: dict, source: str, dest: str, upload: bool, timeout: float = 120) -> tuple[bool, str]:
    """scp one file to (upload=True) or from (upload=False) the device."""
    port, options, target, envars = _ssh_parts(remote_device)
    if upload:
        command = f"sshpass -e scp -P {port} {options} {source} {target}:{dest}"
    else:
        command = f"sshpass -e scp -P {port} {options} {target}:{source} {dest}"
    result = run_monitored_command(command, envars=envars, timeout=timeout)
    return result.success, result.error_message


def _run_local_compile(command: str, timeout: float) -> tuple[bool, str]:
    """Run the compile command locally, capturing its output for diagnostics."""
    try:
        proc = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"compile command timed out after {timeout}s: {command}"
    output = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        return False, f"compile command failed (exit {proc.returncode}):\n{command}\n{output.strip()}"
    return True, output.strip()


def _device_plugins_folder(device: dict) -> str:
    """Return the plugins folder inside the device's workspace."""
    return posixpath.join(device.get("workspace", "/tmp/profiling"), "plugins")


def _upload_to_device_plugins(device: dict, local_path: str) -> tuple[str | None, str]:
    """Upload a local file into the device's plugins folder.

    Args:
        device: Remote device dict (ip/username/password, optional port/workspace).
        local_path: Local file to upload.

    Returns:
        ``(remote_path, "")`` on success, ``(None, error_message)`` on failure.
    """
    remote_folder = _device_plugins_folder(device)
    remote_path = posixpath.join(remote_folder, os.path.basename(local_path))
    ok, err = _run_remote(device, f"mkdir -p {remote_folder}", timeout=30)
    if not ok:
        return None, f"failed to create remote plugin folder {remote_folder}: {err}"
    ok, err = _transfer(device, local_path, remote_path, upload=True)
    if not ok:
        return None, f"failed to upload {os.path.basename(local_path)} to {device['ip']}: {err}"
    return remote_path, ""


def _compile_on_device(device: dict, command_template: str, cu_file: str, so_file: str, timeout: float) -> CompileOutcome:
    """Upload the source and run the compile command on ``device``."""
    remote_so = posixpath.join(_device_plugins_folder(device), os.path.basename(so_file))
    remote_log = remote_so + ".compile.log"

    remote_cu, err = _upload_to_device_plugins(device, cu_file)
    if remote_cu is None:
        return CompileOutcome(ok=False, message=err)

    command = command_template.format(input_file=remote_cu, output_file=remote_so)
    info_print(f"Compiling plugin on {device['ip']}: {command}")
    # Run through a log file so compiler diagnostics survive the ssh round trip.
    subcmd = f"({command}) > {remote_log} 2>&1 && test -f {remote_so}"
    ok, err = _run_remote(device, subcmd, timeout=timeout)
    if not ok:
        # Best effort: fetch the compiler diagnostics; never mask the compile
        # error with a secondary ssh failure.
        log_ok, log_tail = _run_remote(device, f"tail -n 40 {remote_log} 2>/dev/null", timeout=30)
        return CompileOutcome(ok=False, message=f"remote compile failed:\n{command}\n{log_tail if log_ok and log_tail else err}")

    return CompileOutcome(ok=True, message=f"compiled on {device['ip']}: {remote_so}", profiling_so_path=remote_so)


def compile_plugin(profiling_config: dict, cu_file: str, so_file: str) -> CompileOutcome:
    """Compile ``cu_file`` into a plugin according to ``plugin_compiler``.

    Args:
        profiling_config: The loaded profiling config; its top-level ``mode``
            selects native/remote profiling.
        cu_file: Local path of the rendered CUDA source.
        so_file: Local path where the ``.so`` should live locally (also used
            to derive the remote file names).

    Returns:
        A :class:`CompileOutcome`; ``profiling_so_path`` is the path later
        profiling runs must reference (remote when profiling is remote).
    """
    error = validate_plugin_compiler_config(profiling_config)
    if error:
        return CompileOutcome(ok=False, message=error[1])

    plugin_compiler = profiling_config["plugin_compiler"]
    remote_profiling = is_remote_profiling(profiling_config)
    compile_mode = plugin_compiler.get("mode", "native")
    command_template = normalize_command(plugin_compiler["command"])
    timeout = float(plugin_compiler.get("timeout", DEFAULT_COMPILE_TIMEOUT_SECONDS))

    if compile_mode == "native":
        # {input_file}/{output_file} are LOCAL paths.
        command = command_template.format(input_file=cu_file, output_file=so_file)
        info_print(f"Compiling plugin locally: {command}")
        ok, message = _run_local_compile(command, timeout)
        if not ok:
            return CompileOutcome(ok=False, message=message)
        if not os.path.isfile(so_file):
            return CompileOutcome(ok=False, message=f"compile command succeeded but produced no output file: {so_file}")

        if not remote_profiling:
            return CompileOutcome(ok=True, message=message, profiling_so_path=so_file, local_so_path=so_file)

        # native compile + remote profiling: upload the .so to the profiling
        # device; later runs reference the REMOTE path.
        profiling_device = extract_device(profiling_config)
        remote_so, err = _upload_to_device_plugins(profiling_device, so_file)
        if remote_so is None:
            return CompileOutcome(ok=False, message=err)
        info_print(f"Uploaded plugin to the profiling device: {remote_so}")
        return CompileOutcome(ok=True, message=message, profiling_so_path=remote_so, local_so_path=so_file)

    # compile_mode == "remote": compile on the (dedicated or inherited) device.
    compile_device = resolve_compile_device(profiling_config)
    outcome = _compile_on_device(compile_device, command_template, cu_file, so_file, timeout)
    if not outcome.ok:
        return outcome

    if remote_profiling:
        profiling_device = extract_device(profiling_config)
        same_device = (compile_device.get("ip") == profiling_device.get("ip")
                       and int(compile_device.get("port", 22)) == int(profiling_device.get("port", 22)))
        if same_device:
            # The .so already sits on the profiling device; nothing to move.
            return outcome

        # Dedicated compile device != profiling device: bridge the .so via a
        # local copy so profiling can always load it.
        ok, err = _transfer(compile_device, outcome.profiling_so_path, so_file, upload=False)
        if not ok:
            return CompileOutcome(ok=False, message=f"failed to download the compiled plugin from {compile_device['ip']}: {err}")
        remote_so, err = _upload_to_device_plugins(profiling_device, so_file)
        if remote_so is None:
            return CompileOutcome(ok=False, message=err)
        info_print(f"Bridged plugin {compile_device['ip']} -> local -> {profiling_device['ip']}: {remote_so}")
        return CompileOutcome(ok=True,
                              message=outcome.message + f" (bridged to the profiling device: {remote_so})",
                              profiling_so_path=remote_so, local_so_path=so_file)

    # remote compile + native profiling: bring the .so back for local use.
    ok, err = _transfer(compile_device, outcome.profiling_so_path, so_file, upload=False)
    if not ok:
        return CompileOutcome(ok=False, message=f"failed to download the compiled plugin from {compile_device['ip']}: {err}")
    info_print(f"Downloaded compiled plugin to {so_file}")
    return CompileOutcome(ok=True, message=outcome.message + f" (downloaded to {so_file})",
                          profiling_so_path=so_file, local_so_path=so_file)
