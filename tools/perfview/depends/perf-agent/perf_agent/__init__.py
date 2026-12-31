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

"""Perf Agent - an LLM-driven ONNX/TensorRT performance optimization agent.

Package layout:
    console        Shared console printing helpers (rich / plain fallback).
    ids            Thread-safe ID allocators for agents / envs / profilings / plugins.
    network        Local IP detection and UDP-based example-server discovery.
    history        Chat history repair utilities.
    shell          Monitored subprocess execution with timeout / interrupt support.
    runtime_state  Process-wide mutable registries (agents, plugins, interrupt state).
    environment    Python execution environments that hold ONNX models for the agent.
    profiling      trtexec-based profiling (local and remote via SSH).
    examples       Optimization example database (local folder or remote server).
    llm            Streaming chat-completion client (OpenAI-compatible endpoint).
    config         Per-agent runtime configuration dataclass.
    platforms      Platform family resolution (thor / orin8x / orin10x / x86).
    agent          The agent chat loop and interrupt control.
    definitions    Agent system-prompt loading and Jinja2 rendering.
    tools          Tool registry (JSON schemas + execution bindings).
    session        The optimization session orchestrating master/sub agents.
    web            FastAPI/WebSocket front-end.
    terminal       Terminal (autorun) front-end.
    cli            Command line entry point.
"""

__version__ = "1.0.0"

from pathlib import Path as _Path

#: Absolute repository root; every bundled resource (agents/, examples/,
#: functions/ templates, configs/, sessions/) is addressed through it so all
#: entry points are location-independent without touching the working
#: directory. For a non-editable install the resources are not bundled and
#: this points inside site-packages - the preflight reports the missing
#: agents/ folder with a clear message in that case.
REPO_ROOT = _Path(__file__).resolve().parent.parent


def repo_path(*parts: str) -> str:
    """Return an absolute path under the repository root.

    Args:
        parts: Path components relative to the repository root.

    Returns:
        The joined absolute path as a string.
    """
    return str(REPO_ROOT.joinpath(*parts))
