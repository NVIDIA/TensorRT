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

"""trtexec-based TensorRT profiling, local or remote (SSH/SCP via sshpass).

The entry point is :func:`run_tensorrt_profiling`. It writes the model and a
generated ``profiling.sh`` into a per-run output folder, executes it (locally
or on the remote device from the profiling config), then parses the trtexec
console log, exported layer info and per-layer profile into a structured
result dict for the LLM. Successful runs are also stored in
``runtime_state.profiling_results`` for later PerfView export.
"""

import json
import os
import re
import shutil
from copy import deepcopy
from datetime import datetime

import numpy as np
import onnx

from perf_agent import runtime_state
from perf_agent.config import is_remote_profiling
from perf_agent.console import info_print
from perf_agent.ids import alloc_new_profiling_id
from perf_agent.plugin_compiler import normalize_command
from perf_agent.shell import CommandResult, run_monitored_command

# trtexec binding dtype names -> numpy dtypes (used for --dumpRawBindingsToFile).
TENSOR_DTYPE_TO_NUMPY = {
    "fp16": np.float16,
    "fp32": np.float32,
    "int8": np.int8,
    "uint8": np.uint8,
    "int32": np.int32,
    "int64": np.int64,
}

# Options that break subgraph profiling and are removed from default options.
SUBGRAPH_UNSUPPORTED_OPTION_PREFIXES = [
    "--loadInputs=",
    "--minShapes=",
    "--optShapes=",
    "--maxShapes=",
    "--inputIOFormats=",
    "--outputIOFormats=",
    "--shapes=",
    "--export",
    "--dump",
    "--skipInference",
]

# Keepalive/timeout options keep ssh from hanging on dead connections; host
# key checks are disabled because profiling devices are reflashed frequently.
SSH_COMMON_OPTIONS = (
    "-oStrictHostKeyChecking=no -oUpdateHostKeys=no -oUserKnownHostsFile=/dev/null "
    "-oServerAliveInterval=15 -oServerAliveCountMax=4 -oConnectTimeout=10"
)

#: Name of the file (inside the remote profiling folder) that records the
#: process-group id of the running profiling script on the device.
REMOTE_PID_FILE_NAME = "run.pid"


def build_remote_launch_command(remote_folder: str, remote_script_path: str, remote_console_log_path: str) -> str:
    """Build the remote shell command that starts profiling *killably*.

    The profiling script is started with ``setsid`` so it owns a fresh, known
    process group whose id is written to ``run.pid``; that group can later be
    killed deterministically with ``kill -- -<pgid>`` (see
    :func:`build_remote_kill_command`) no matter what children (trtexec, ...)
    it spawned. A ``trap`` on the waiting wrapper additionally kills the group
    as soon as sshd signals a lost connection, so a *gracefully* closed ssh
    session cleans up on its own even if the explicit kill never arrives.

    Note: the returned command must not contain single quotes because the ssh
    command template wraps it in single quotes.
    """
    pid_file = f"{remote_folder}/{REMOTE_PID_FILE_NAME}"
    return (
        # `cd` must be a separate statement: `cd X && setsid ... &` would
        # background the whole compound command in a subshell, making $! the
        # subshell pid instead of the setsid session leader.
        f"cd {remote_folder} || exit 1; "
        f"setsid bash {remote_script_path} > {remote_console_log_path} 2>&1 & "
        f"child=$!; echo $child > {pid_file}; "
        f'trap "kill -9 -- -$child 2>/dev/null" HUP INT TERM; '
        f"wait $child"
    )


def build_remote_kill_command(remote_folder: str) -> str:
    """Build the remote shell command that kills a profiling process group.

    Reads the pgid recorded by :func:`build_remote_launch_command`, SIGKILLs
    the whole group and verifies it is gone; exits with status 7 when
    processes survive (e.g. stuck in uninterruptible IO on the GPU driver) so
    the caller can warn the user. A missing pid file is treated as success.

    Note: must not contain single quotes (see build_remote_launch_command).
    """
    pid_file = f"{remote_folder}/{REMOTE_PID_FILE_NAME}"
    return (
        f"if [ -f {pid_file} ]; then "
        f"pgid=$(cat {pid_file}); "
        f"for i in 1 2 3; do kill -9 -- -$pgid 2>/dev/null || break; sleep 1; done; "
        f"if pgrep -g $pgid >/dev/null 2>&1; then exit 7; fi; "
        f"fi"
    )


_ONNX_LAYER_NAME_PATTERN = re.compile(r"\[ONNX Layer: ([^\]]+)\]")
_OUTPUT_BINDING_PATTERN = re.compile(
    r"Writing file for output binding ([^\s]+) \(with datatype ([^\s]+) and dimensions ([^\s]+)\) to ([^\s]+)"
)


def _error_result(message: str, console_log_lines: list[str], model_latency_ms: float, profiling_name: str | None) -> dict:
    """Build the standard error result dict returned to the agent.

    Args:
        message: Concise error reason.
        console_log_lines: The trtexec console log (possibly empty).
        model_latency_ms: Measured latency, or -1 when unavailable.
        profiling_name: The profiling id, or None when never started.

    Returns:
        The error result dict in the run_tensorrt_profiling format.
    """
    return dict(
        status="error",
        message=message,
        console_log_lines=console_log_lines,
        model_latency_ms=model_latency_ms,
        profiling_name=profiling_name,
    )


def _prepare_default_options(profiling_config: dict, is_subgraph_profiling: bool) -> list[str]:
    """Copy the configured default trtexec options and drop unusable ones.

    ``--stronglyTyped`` is always removed here and re-added per platform in
    :func:`_append_precision_options`; subgraph profiling additionally drops
    IO/shape/export related options that only make sense for the full graph.
    """
    default_options = deepcopy(profiling_config.get("default_options", []))

    for i in range(len(default_options) - 1, -1, -1):
        option = default_options[i]
        if option.startswith("--stronglyTyped"):
            info_print(f"Removing option {option} from default options.")
            del default_options[i]

    if is_subgraph_profiling:
        for i in range(len(default_options) - 1, -1, -1):
            option = default_options[i]
            if any(option.startswith(prefix) for prefix in SUBGRAPH_UNSUPPORTED_OPTION_PREFIXES):
                info_print(
                    f"Removing option {option} from default options because it is not supported for subgraph profiling."
                )
                del default_options[i]

    return default_options


def _append_plugin_options(trtexec_options: list[str], plugin_ids: list[str]) -> None:
    """Resolve plugin ids (or direct .so paths) into --staticPlugins options."""
    for plugin_id in plugin_ids:
        if plugin_id in runtime_state.plugins:
            plugin_file = runtime_state.plugins[plugin_id]["so_file"]
        elif os.path.exists(plugin_id):
            plugin_file = os.path.abspath(plugin_id)
        else:
            raise ValueError(f"Plugin {plugin_id} not found.")
        trtexec_options.append(f"--staticPlugins={plugin_file}")


def _append_precision_options(trtexec_options: list[str], platform_suffix: str, build_precisions: list[str]) -> None:
    """Append precision flags: --fp16/--int8 on Orin, --stronglyTyped elsewhere."""
    if platform_suffix.startswith("orin"):
        for precision in build_precisions:
            assert precision in ["fp16", "int8"], (
                f"Precision {precision} is not supported. Only fp16 and int8 are supported."
            )
            trtexec_options.append(f"--{precision}")
    else:
        trtexec_options.append("--stronglyTyped")
        if build_precisions:
            info_print(
                f"Ignoring build_precisions {build_precisions} because they are not supported "
                f"on platform {platform_suffix}. Using stronglyTyped instead."
            )


def _write_profiling_script(script_path: str, pre_definitions: list[str], profiling_command: str, post_definitions: list[str]) -> None:
    """Write the bash profiling script (pre defs, trtexec command, post defs).

    Args:
        script_path: Local path to write the script to.
        pre_definitions: Shell lines run before the profiling command.
        profiling_command: The fully rendered trtexec command line.
        post_definitions: Shell lines run after the profiling command.
    """
    script_lines = [
        "#!/bin/bash",
        "",
        # Authoritative process-group record: the script is started with
        # setsid (remote runs), so $$ is the session/process-group leader that
        # build_remote_kill_command must kill. Written from inside the script
        # so it is correct even if setsid forked. Harmless for local runs.
        f"echo $$ > {REMOTE_PID_FILE_NAME}",
        "",
        "# Pre definitions:",
        *pre_definitions,
        "",
        "# Profiling command:",
        profiling_command,
        "",
        "# Post definitions:",
        *post_definitions,
    ]
    with open(script_path, "w") as f:
        f.write("\n".join(script_lines))


def _extract_output_binding_files(console_log_path: str) -> list[str]:
    """List the binding files trtexec reported dumping in the console log.

    Args:
        console_log_path: Path of the trtexec console log to scan.

    Returns:
        File names (relative to the trtexec working directory) mentioned in
        "Writing file for output binding" lines, in order of appearance.
    """
    if not os.path.exists(console_log_path):
        return []
    file_names: list[str] = []
    with open(console_log_path, "r") as f:
        for line in f:
            if "Writing file for output binding" in line:
                for _, _, _, file_name in _OUTPUT_BINDING_PATTERN.findall(line):
                    file_names.append(file_name)
    return file_names


def _parse_console_log(
    console_log_path: str,
    requires_output_tensors: bool,
    output_folder: str,
) -> tuple[list[str], list[str], float, dict]:
    """Extract errors, median latency and dumped output bindings from the log.

    Args:
        console_log_path: Path of the trtexec console log.
        requires_output_tensors: Whether ``--dumpRawBindingsToFile`` was used,
            i.e. whether the dumped output binding files should be loaded.
        output_folder: Local folder holding the dumped binding files.

    Returns:
        ``(console_log_lines, errors, model_latency_ms, output_tensors_dict)``.
        ``model_latency_ms`` is ``-1`` when trtexec did not report timings.
    """
    console_log_lines = (
        [line.strip() for line in open(console_log_path, "r").readlines()]
        if os.path.exists(console_log_path)
        else []
    )

    output_tensors_dict: dict[str, tuple] = {}
    errors: list[str] = []
    model_latency_ms = -1.0
    inside_error_node_block = False

    for iline, line in enumerate(console_log_lines):
        if inside_error_node_block:
            errors.append(f"{iline}|{line.strip()}")

        if line.find("[I] GPU Compute Time: min =") != -1:
            p = line.find("median = ")
            p += len("median = ")
            e = line.find(" ms", p)
            if p != -1 and e != -1:
                model_latency_ms = float(line[p:e])
        elif line.find(" [E] ") != -1:
            # trtexec wraps the failing node between Begin/End markers; keep
            # every line of that block for the LLM.
            if line.find("--- Begin node ---") != -1:
                inside_error_node_block = True
            elif line.find("--- End node ---") != -1:
                inside_error_node_block = False
            errors.append(f"{iline}|{line.strip()}")

        if requires_output_tensors and line.find("Writing file for output binding") != -1:
            for tensor_name, tensor_dtype, tensor_dims, file_name in _OUTPUT_BINDING_PATTERN.findall(line):
                file_path = os.path.join(output_folder, file_name)
                if not os.path.exists(file_path):
                    errors.append(f"{iline}|Output binding file for '{tensor_name}' is missing locally: {file_path}")
                    continue
                trt_shape = tuple(map(int, tensor_dims.split(".")))
                output_tensors_dict[tensor_name] = (
                    np.fromfile(file_path, dtype=TENSOR_DTYPE_TO_NUMPY[tensor_dtype]),
                    trt_shape,
                )

    return console_log_lines, errors, model_latency_ms, output_tensors_dict


def _build_layer_statistics(layer_info: dict, profile_data: list) -> tuple[list[dict], dict[str, list]]:
    """Join exported layer info with per-layer latency from the profile.

    Returns:
        ``(profiling_layers, node_name_to_kernels_mapping)`` where each layer
        dict carries ``LatencyMs`` and the ONNX node names it was fused from.
    """
    if "Layers" not in layer_info:
        raise ValueError(
            f"Layer info is not a dictionary: {layer_info}, profiling script has generated an invalid layer info file."
        )

    layers_mapping: dict[str, dict] = {}
    for layer in layer_info["Layers"]:
        if not isinstance(layer, dict):
            raise ValueError(
                f"Layer info is not a dictionary: {layer}, do you forgot to add --profilingVerbosity=detailed?"
            )

        layers_mapping[layer["Name"]] = layer

        if "TacticName" not in layer:
            layer["TacticName"] = ""
        if "StreamId" in layer:
            del layer["StreamId"]
        del layer["Name"]

    for profile in profile_data:
        if "name" not in profile:
            continue  # the first profile entry is a summary record
        profile_name = profile["name"]
        if profile_name not in layers_mapping:
            continue  # foreign/renamed layers have no matching layer info
        layers_mapping[profile_name]["LatencyMs"] = profile["medianMs"]

    node_name_to_kernels_mapping: dict[str, list] = {}
    profiling_layers: list[dict] = []
    for _layer_name, layer in layers_mapping.items():
        if "Metadata" in layer:
            onnx_names = _ONNX_LAYER_NAME_PATTERN.findall(layer["Metadata"])
            layer["ONNXNames"] = onnx_names
            del layer["Metadata"]

            for onnx_name in onnx_names:
                node_name_to_kernels_mapping.setdefault(onnx_name, []).append(layer)

        profiling_layers.append(layer)

    return profiling_layers, node_name_to_kernels_mapping


def _remove_profiled_model_weights(onnx_model_save_path: str) -> None:
    """Delete the external weights file saved next to a profiled model.

    Args:
        onnx_model_save_path: The run folder's ``model.onnx``; its
            ``model.data`` sibling is removed when present.

    Returns:
        None.
    """
    weights_path = os.path.join(os.path.dirname(onnx_model_save_path), "model.data")
    if os.path.exists(weights_path):
        os.remove(weights_path)


def run_tensorrt_profiling(
    env,
    agent_name: str,
    model: onnx.ModelProto,
    is_subgraph_profiling: bool,
    purpose: str,
    trt_input_formats: str = "",
    trt_output_formats: str = "",
    trt_dynamic_shape_options: dict[str, str] = {},
    plugins: list[str] = [],
    build_precisions: list[str] = [],
    input_tensors_dict: dict[str, np.ndarray] = {},
    requires_output_tensors: bool = False,
) -> dict:
    """Profile ``model`` with trtexec and return a structured result dict.

    Args:
        env: The :class:`~perf_agent.environment.AgentEnvironment` requesting
            the profiling (used for output folder naming and bookkeeping).
        agent_name: Name of the agent whose config provides the profiling
            settings (command template, timeouts, remote device, ...).
        model: The ONNX model to profile; a copy is saved into the run
            folder and ``model`` itself is not modified.
        is_subgraph_profiling: When true, IO/shape-specific default options
            are stripped since they only apply to the full graph. "Subgraph"
            is relative to the model the user asked to optimize, never
            absolute: profiling that model exactly as given is a full-graph
            run, and profiling anything extracted from it is a subgraph run,
            regardless of the model's own size or origin.
        purpose: Free-text purpose recorded with the profiling result.
        trt_input_formats / trt_output_formats: ``--inputIOFormats`` /
            ``--outputIOFormats`` values, empty to omit.
        trt_dynamic_shape_options: e.g. ``{"min": "x:1x3x224x224", ...}``
            mapped to ``--minShapes=...`` style options.
        plugins: Plugin ids (from BuildPluginV2/V3) or .so paths to load.
        build_precisions: Precisions for Orin platforms (fp16/int8).
        input_tensors_dict: Optional named input tensors, fed to trtexec via
            ``--loadInputs``. Real input data alone does not dump outputs.
        requires_output_tensors: When true, ``--dumpRawBindingsToFile`` is
            added and the inference outputs are returned in
            ``output_tensors_dict``. Dumping the bindings makes the measured
            latency longer, so keep it false for pure performance runs.

    Returns:
        On success: ``status="success"`` with kernels sorted by latency, the
        ONNX-node-to-kernel mapping, console log, median latency and
        ``output_tensors_dict`` (empty unless ``requires_output_tensors``). On
        failure: ``status="error"`` (or ``"interrupted_by_user"``) with the
        collected error messages.
    """
    if agent_name not in runtime_state.agents:
        raise ValueError(f"Agent {agent_name} not found.")
    if not isinstance(model, onnx.ModelProto):
        raise TypeError(
            f"model must be an onnx.ModelProto, got {type(model).__name__}; "
            "load a model file with load_onnx_from_path first."
        )
    # Executed code may pass numpy scalars (an np.bool_ comparison result);
    # these values are recorded and published in JSON events, so keep them
    # plain Python values.
    is_subgraph_profiling = bool(is_subgraph_profiling)
    purpose = str(purpose)

    if runtime_state.interrupt.requested:
        return dict(
            status="error",
            message="The last chat is interrupted by the user.",
            console_log_lines=[],
            model_latency_ms=-1,
            profiling_name=None,
        )

    agent_config = runtime_state.agents[agent_name].config
    profiling_config = agent_config.profiling_config
    timing_cache_file_baseline = agent_config.timing_cache_file
    # No baseline cache yet: this run starts cold and seeds it (see below).
    adopt_timing_cache = not os.path.exists(timing_cache_file_baseline)
    profiling_timeout = profiling_config.get("timeout", 300)

    # Per-run output folder and file layout.
    profiling_id = alloc_new_profiling_id()
    output_folder = os.path.join(agent_config.profiling_folder, env.name, profiling_id)
    onnx_model_save_path = os.path.join(output_folder, "model.onnx")
    layer_info_path = os.path.join(output_folder, "layer_info.json")
    profile_path = os.path.join(output_folder, "profile.json")
    profiling_script_path = os.path.join(output_folder, "profiling.sh")
    console_log_path = os.path.join(output_folder, "console.log")
    timing_cache_file_path = os.path.join(output_folder, "timing.cache")
    inputs_data_folder = os.path.join(output_folder, "inputs")

    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(inputs_data_folder, exist_ok=True)

    # Persist a copy so later PerfView export sees exactly what was profiled
    # (weights in the sibling model.data).
    env.save_onnx_model(model, onnx_model_save_path)

    # The weights are only needed while trtexec runs; unless intermediate
    # models are kept, model.data is removed afterwards. The graph-only
    # model.onnx stays for PerfView export (which never loads weights).
    try:
        # Assemble the run-specific trtexec options.
        trtexec_options: list[str] = []
        if trt_input_formats != "":
            trtexec_options.append(f"--inputIOFormats={trt_input_formats}")
        if trt_output_formats != "":
            trtexec_options.append(f"--outputIOFormats={trt_output_formats}")

        # Input tensors always originate as local numpy arrays, so they are first
        # written to local .bin files. The --loadInputs option is appended later,
        # per execution branch, because the paths trtexec must see differ: local
        # paths for native runs, device-side paths for remote runs (where the
        # files are uploaded next to the model first).
        input_tensor_files: list[tuple[str, str]] = []
        for index, (tensor_name, tensor_value) in enumerate(input_tensors_dict.items()):
            assert isinstance(tensor_value, np.ndarray), f"Input {tensor_name} is not a numpy array."
            input_data_path = os.path.join(inputs_data_folder, f"{index}.bin")
            tensor_value.tofile(input_data_path)
            input_tensor_files.append((tensor_name, input_data_path))

        # Dumping output bindings slows the measured run down, so it is opt-in
        # and independent of whether real input data is supplied.
        if requires_output_tensors:
            trtexec_options.append("--dumpRawBindingsToFile")

        for key, value in trt_dynamic_shape_options.items():
            trtexec_options.append(f"--{key}Shapes={value}")

        _append_plugin_options(trtexec_options, plugins)
        _append_precision_options(trtexec_options, agent_config.platform_suffix, build_precisions)

        default_options = _prepare_default_options(profiling_config, is_subgraph_profiling)
        pre_definitions = profiling_config.get("pre_definitions", [])
        post_definitions = profiling_config.get("post_definitions", [])

        def run_command(command: str, envars: dict = None, timeout: float = 300.0, raise_error_if_timeout_or_error: bool = False) -> CommandResult:
            # Once the user interrupts, skip every remaining shell step (e.g. the
            # scp downloads after a killed remote run) so the pause is prompt.
            if runtime_state.interrupt.requested:
                message = "Aborted: the chat was interrupted by the user."
                if raise_error_if_timeout_or_error:
                    raise RuntimeError(message)
                return CommandResult(success=False, error_message=message, timed_out=False, timeout=timeout)

            return run_monitored_command(
                command,
                envars=envars,
                timeout=timeout,
                cwd=output_folder,
                raise_error_if_timeout_or_error=raise_error_if_timeout_or_error,
            )

        if is_remote_profiling(profiling_config):
            # --- Remote execution: upload model + script, run via ssh, download results.
            # Device information lives in the top-level remote_device section
            # (only present when the profiling mode is remote).
            remote_device = profiling_config["remote_device"]
            username = remote_device["username"]
            ip = remote_device["ip"]
            port = remote_device.get("port", 22)
            envars = os.environ.copy()
            envars["SSHPASS"] = remote_device["password"]

            remote_workspace = os.path.join(
                remote_device.get("workspace", "/tmp/profiling"),
                datetime.now().strftime(f"%Y-%m-%d_%H-%M-%S_{agent_name}_{env.name}_{profiling_id}"),
            )
            ssh_command_template = f"sshpass -e ssh -p {port} {SSH_COMMON_OPTIONS} {username}@{ip} '{{subcmd}}'"
            scp_upload_template = f"sshpass -e scp -P {port} {SSH_COMMON_OPTIONS} {{local}} {username}@{ip}:{{remote}}"
            scp_download_template = f"sshpass -e scp -P {port} {SSH_COMMON_OPTIONS} {username}@{ip}:{{remote}} {{local}}"

            def run_remote_command(subcmd: str, timeout: float = 300, raise_error_if_timeout_or_error: bool = True) -> CommandResult:
                return run_command(
                    ssh_command_template.format(subcmd=subcmd),
                    envars,
                    timeout=timeout,
                    raise_error_if_timeout_or_error=raise_error_if_timeout_or_error,
                )

            def remote_upload(local: str, remote: str, timeout: float = 300) -> CommandResult:
                return run_command(
                    scp_upload_template.format(local=local, remote=remote),
                    envars,
                    timeout=timeout,
                    raise_error_if_timeout_or_error=True,
                )

            def remote_download(remote: str, local: str, timeout: float = 300) -> CommandResult:
                return run_command(
                    scp_download_template.format(remote=remote, local=local),
                    envars,
                    timeout=timeout,
                    raise_error_if_timeout_or_error=True,
                )

            remote_script_path = os.path.join(remote_workspace, "profiling.sh")
            remote_console_log_path = os.path.join(remote_workspace, "console.log")
            remote_onnx_model_path = os.path.join(remote_workspace, "model.onnx")
            remote_layer_info_path = os.path.join(remote_workspace, "layer_info.json")
            remote_profile_json_path = os.path.join(remote_workspace, "profile.json")
            remote_timing_cache_path = os.path.join(remote_workspace, "timing.cache")

            trtexec_options.append(f"--exportLayerInfo={remote_layer_info_path}")
            trtexec_options.append(f"--exportProfile={remote_profile_json_path}")

            # Input tensor files live locally; point trtexec at the device-side
            # copies that are uploaded below.
            remote_inputs_folder = os.path.join(remote_workspace, "inputs")
            if input_tensor_files:
                load_input_options = [
                    f"{tensor_name}:{remote_inputs_folder}/{os.path.basename(local_path)}"
                    for tensor_name, local_path in input_tensor_files
                ]
                trtexec_options.append(f"--loadInputs={','.join(load_input_options)}")

            profiling_command = normalize_command(profiling_config["profiling_command"]).format(
                default_options=" ".join(default_options),
                timing_cache_option=f"--timingCacheFile={remote_timing_cache_path}",
                extra_options=" ".join(trtexec_options),
                onnx_model_path=remote_onnx_model_path,
            )
            _write_profiling_script(profiling_script_path, pre_definitions, profiling_command, post_definitions)

            def kill_remote_profiling_processes() -> None:
                """Kill the remote profiling process group and report the outcome.

                Runs on a fresh ssh connection via run_monitored_command directly,
                deliberately bypassing the user-interrupt gate in run_command:
                this cleanup must run precisely *because* the user interrupted.
                """
                info_print("Killing the remote profiling processes...")
                kill_command = ssh_command_template.format(subcmd=build_remote_kill_command(remote_workspace))
                kill_result = run_monitored_command(kill_command, envars=envars, timeout=60, cwd=output_folder)
                if kill_result.success:
                    info_print("Remote profiling processes are stopped.")
                else:
                    info_print(
                        "Warning: could not confirm the remote profiling processes were killed "
                        f"({kill_result.error_message or 'ssh cleanup failed'}). "
                        "Processes may still be running on the device (e.g. stuck in GPU driver IO); "
                        "please check the device before the next profiling run."
                    )

            profiling_launch_finished = False
            try:
                remote_folders = remote_workspace if not input_tensor_files else f"{remote_workspace} {remote_inputs_folder}"
                run_remote_command(f"mkdir -p {remote_folders}", timeout=30)
                if not adopt_timing_cache:
                    shutil.copy(timing_cache_file_baseline, timing_cache_file_path)
                    remote_upload(timing_cache_file_baseline, remote_timing_cache_path, timeout=30)

                remote_upload(onnx_model_save_path, remote_onnx_model_path, timeout=120)
                # The model is saved with external weights (model.data); trtexec
                # on the device needs that file next to the .onnx as well.
                onnx_external_data_path = os.path.join(os.path.dirname(onnx_model_save_path), "model.data")
                if os.path.exists(onnx_external_data_path):
                    remote_upload(onnx_external_data_path, remote_workspace + "/model.data", timeout=600)
                for _, local_path in input_tensor_files:
                    remote_upload(local_path, f"{remote_inputs_folder}/{os.path.basename(local_path)}", timeout=600)
                remote_upload(profiling_script_path, remote_script_path, timeout=30)
                command_result = run_remote_command(
                    build_remote_launch_command(remote_workspace, remote_script_path, remote_console_log_path),
                    timeout=profiling_timeout,
                    raise_error_if_timeout_or_error=False,
                )
                profiling_launch_finished = True

                # The device may be left with a running process group when the
                # launch was cut short (timeout / user interrupt): kill it before
                # touching the result files.
                if command_result.timed_out or runtime_state.interrupt.requested:
                    kill_remote_profiling_processes()

                try:
                    remote_download(remote_console_log_path, console_log_path, timeout=30)
                    remote_download(remote_layer_info_path, layer_info_path, timeout=30)
                    remote_download(remote_profile_json_path, profile_path, timeout=30)
                    remote_download(remote_timing_cache_path, timing_cache_file_path, timeout=30)
                    # --dumpRawBindingsToFile writes the output binding files into
                    # the remote working directory; fetch them locally so
                    # _parse_console_log can read them for accuracy validation.
                    if requires_output_tensors:
                        for file_name in _extract_output_binding_files(console_log_path):
                            remote_download(
                                os.path.join(remote_workspace, file_name),
                                os.path.join(output_folder, file_name),
                                timeout=600,
                            )
                except Exception as e:
                    # A failed/killed run legitimately lacks result files; keep the
                    # original failure (e.g. the timeout) as the reported cause.
                    if command_result.success:
                        raise
                    info_print(f"Skipping artifact download failure after unsuccessful profiling: {e}")
            except Exception as e:
                command_result = CommandResult(
                    success=False, error_message=str(e), timed_out=False, timeout=profiling_timeout
                )
                if not profiling_launch_finished:
                    # The launch step raised or was aborted mid-flight; make sure
                    # nothing keeps running on the device.
                    kill_remote_profiling_processes()
        else:
            # --- Local execution.
            if not adopt_timing_cache:
                shutil.copy(timing_cache_file_baseline, timing_cache_file_path)

            trtexec_options.append(f"--exportLayerInfo={layer_info_path}")
            trtexec_options.append(f"--exportProfile={profile_path}")

            # Native runs read the input tensor files directly from local disk.
            if input_tensor_files:
                trtexec_options.append(
                    "--loadInputs=" + ",".join(f"{name}:{path}" for name, path in input_tensor_files)
                )

            profiling_command = normalize_command(profiling_config["profiling_command"]).format(
                default_options=" ".join(default_options),
                timing_cache_option=f"--timingCacheFile={timing_cache_file_path}",
                extra_options=" ".join(trtexec_options),
                onnx_model_path=onnx_model_save_path,
            )
            _write_profiling_script(profiling_script_path, pre_definitions, profiling_command, post_definitions)
            command_result = run_command(
                f"bash {profiling_script_path} > {console_log_path} 2>&1", timeout=profiling_timeout
            )
    finally:
        if not agent_config.save_intermediate_models:
            _remove_profiled_model_weights(onnx_model_save_path)

    # The first successful run's cache becomes the session's baseline cache,
    # which every agent of the session reads from then on.
    if adopt_timing_cache and command_result.success and os.path.exists(timing_cache_file_path):
        os.makedirs(os.path.dirname(timing_cache_file_baseline), exist_ok=True)
        shutil.copy(timing_cache_file_path, timing_cache_file_baseline)

    running_success = command_result.success
    running_error_message = command_result.error_message
    if command_result.timed_out:
        running_success = False
        running_error_message = (
            f"Profiling process was killed due to timeout: {command_result.timeout} seconds."
        )

    console_log_lines, errors, model_latency_ms, output_tensors_dict = _parse_console_log(
        console_log_path, requires_output_tensors, output_folder
    )

    if not running_success or len(errors) > 0:
        if runtime_state.interrupt.requested:
            return dict(
                status="interrupted_by_user",
                message="The profiling process is interrupted by the user.",
                console_log_lines=console_log_lines,
                model_latency_ms=model_latency_ms,
                profiling_name=profiling_id,
            )

        return _error_result(
            running_error_message + "\n" + "\n".join(errors),
            console_log_lines,
            model_latency_ms,
            profiling_id,
        )

    # --- Load and join the exported profiling artifacts.
    processing_error_messages: list[str] = []
    try:
        profile_data = json.load(open(profile_path, "r")) if os.path.exists(profile_path) else []
    except Exception as e:
        processing_error_messages.append(f"Error to load profile data: {e}")
        profile_data = []

    try:
        layer_info = json.load(open(layer_info_path, "r")) if os.path.exists(layer_info_path) else []
    except Exception as e:
        processing_error_messages.append(f"Error to load layer info: {e}")
        layer_info = []

    try:
        profiling_layers, node_name_to_kernels_mapping = _build_layer_statistics(layer_info, profile_data)
        profiling_kernels_descending_by_latency = sorted(
            profiling_layers, key=lambda layer: layer.get("LatencyMs", 0), reverse=True
        )

        runtime_state.profiling_results[profiling_id] = dict(
            status="success",
            profiling_kernels_descending_by_latency=profiling_kernels_descending_by_latency,
            node_name_to_kernels_mapping=node_name_to_kernels_mapping,
            console_log_lines=console_log_lines,
            model_latency_ms=model_latency_ms,
            profiling_name=profiling_id,
            onnx_model_save_path=onnx_model_save_path,
            layer_info_path=layer_info_path,
            profile_path=profile_path,
            profiling_path=profiling_script_path,
            timing_cache_file_path=timing_cache_file_path,
            console_log_path=console_log_path,
            agent_name=agent_name,
            env_name=env.name,
            trt_input_formats=trt_input_formats,
            trt_output_formats=trt_output_formats,
            trt_dynamic_shape_options=trt_dynamic_shape_options,
            is_subgraph_profiling=is_subgraph_profiling,
            purpose=purpose,
        )

        return dict(
            status="success",
            profiling_kernels_descending_by_latency=profiling_kernels_descending_by_latency,
            node_name_to_kernels_mapping=node_name_to_kernels_mapping,
            console_log_lines=console_log_lines,
            model_latency_ms=model_latency_ms,
            profiling_name=profiling_id,
            output_tensors_dict=output_tensors_dict,
        )
    except Exception as e:
        processing_error_messages.append(f"Error to process profiling data: {e}")

    return _error_result(
        "Error to process profiling data: " + "\n".join(processing_error_messages),
        console_log_lines,
        model_latency_ms,
        profiling_id,
    )
