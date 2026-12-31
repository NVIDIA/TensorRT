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

"""Per-agent runtime configuration."""

import os
from dataclasses import dataclass

from perf_agent import repo_path


def llm_token_limits_from_env() -> tuple[int, int]:
    """Read the LLM token limits from the environment.

    The single owner of ``LLM_MAX_TOKENS`` (output cap of every request,
    default 128000) and ``LLM_CONTEXT_WINDOW`` (the model's context window,
    default 1000000).

    Returns:
        ``(max_tokens, context_window_tokens)``.

    Raises:
        ValueError: When either variable is not an integer.
    """
    return int(os.environ.get("LLM_MAX_TOKENS", "128000")), int(os.environ.get("LLM_CONTEXT_WINDOW", "1000000"))


def shell_permissive_from_env() -> bool:
    """Whether agents' shell commands run without the ``rm`` confirmation.

    The single owner of ``PERF_AGENT_SHELL_PERMISSIVE``: ``1``/``true``/
    ``yes``/``on`` run every RunBash command directly; anything else (the
    default) asks the user before a command that contains ``rm``.

    Returns:
        True in permissive mode.
    """
    return os.environ.get("PERF_AGENT_SHELL_PERMISSIVE", "").strip().lower() in ("1", "true", "yes", "on")


def trex_auto_render_max_nodes_from_env() -> int:
    """Largest ONNX node count whose TREx graph the profiling page renders on its own.

    The single owner of ``PERF_AGENT_TREX_AUTO_RENDER_MAX_NODES`` (default
    500). Larger models - and every model when the value is ``0`` - render
    the graph only when the user clicks the page's render button.

    Returns:
        The node limit; 0 disables automatic rendering.

    Raises:
        ValueError: When the variable is not a non-negative integer.
    """
    limit = int(os.environ.get("PERF_AGENT_TREX_AUTO_RENDER_MAX_NODES", "500"))
    if limit < 0:
        raise ValueError("PERF_AGENT_TREX_AUTO_RENDER_MAX_NODES must be 0 or a positive integer.")
    return limit


def is_remote_profiling(profiling_config: dict) -> bool:
    """Return whether a profiling config targets a remote device.

    The single owner of the mode contract: ``mode`` defaults to ``"native"``
    and ``"remote"`` means every path in the config refers to the remote
    device.

    Args:
        profiling_config: The parsed config JSON.

    Returns:
        True when the config selects remote profiling.
    """
    return profiling_config.get("mode", "native") == "remote"


def validate_profiling_config(profiling_config: dict) -> str | None:
    """Validate the cross-field constraints of a parsed profiling config.

    Args:
        profiling_config: The parsed config JSON.

    Returns:
        A human-readable error message, or ``None`` when the config is valid.
    """
    if is_remote_profiling(profiling_config):
        remote_device = profiling_config.get("remote_device")
        if not isinstance(remote_device, dict):
            return "Config mode is 'remote' but there is no 'remote_device' section."
        missing = [key for key in ("ip", "username", "password") if not remote_device.get(key)]
        if missing:
            return f"Config mode is 'remote' but 'remote_device' is missing: {', '.join(missing)}."
    return None


def parse_profiling_description(profiling_config: dict) -> tuple[str, str, list[str]]:
    """Extract the platform scope from a profiling config's description block.

    Shared by every frontend so the example-database folders and the
    platform-knowledge selection are derived identically everywhere.

    Args:
        profiling_config: The parsed config JSON.

    Returns:
        ``(profiling_platform, tensorrt_version, profiling_environment)``:
        the platform name with spaces replaced by underscores, the TensorRT
        version (``"no-version"`` when absent) and the description rendered
        as ``key: value`` lines.
    """
    description = profiling_config.get("description", {})
    profiling_platform = description.get("Platform", "").replace(" ", "_")
    tensorrt_version = description.get("TensorRT Version", "no-version")
    profiling_environment = [f"{k}: {v}" for k, v in description.items()]
    return profiling_platform, tensorrt_version, profiling_environment


@dataclass
class Configuration:
    """Everything an agent needs to run: LLM endpoint, folders and profiling.

    One Configuration instance is created for the master agent and deep-copied
    (with agent-specific folders) for each subagent.
    """

    # --- LLM endpoint ---
    api_base: str
    api_key: str
    model: str
    #: Output cap (``max_tokens``) of every request.
    max_tokens: int = 4096
    #: The model's context window in tokens; agents compact their history
    #: before a prompt outgrows it (see :mod:`perf_agent.compaction`).
    context_window_tokens: int = 1000000
    #: Send the system prompt as a role="system" message instead of the
    #: top-level "system" field (required by some backends).
    system_prompt_in_message: bool = True

    # --- Session folders / files ---
    session_agent_id: str = ""
    session_folder: str = "session"
    profiling_folder: str = "session/profiling"
    workspace_folder: str = "session/workspace"
    #: Full message-level history (assistant/tool/user messages) for replay.
    history_raw_file: str = "history-raw.jsonl"
    #: Display-level history (what the UI showed) for session reload.
    history_show_file: str = "history-show.jsonl"
    examples_folder: str = repo_path("examples")

    # --- Profiling ---
    #: Parsed JSON profiling config (trtexec command template, remote device, ...).
    profiling_config: dict = None
    #: "key: value" description lines shown to the agent in its system prompt.
    profiling_environment: list = None
    #: The session's baseline trtexec timing cache, shared by all its agents:
    #: the first successful profiling run seeds it, later runs start from a
    #: copy of it.
    timing_cache_file: str = ""
    #: Keep each profiling run's model weights (``model.data``) in the
    #: session folder; by default they are deleted once trtexec finishes.
    save_intermediate_models: bool = False
    #: Platform family used to select base knowledge and precision flags:
    #: one of "thor", "orin8x", "orin10x", "x86".
    platform_suffix: str = ""
