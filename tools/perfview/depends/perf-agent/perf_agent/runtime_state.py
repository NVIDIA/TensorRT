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

"""Process-wide mutable registries shared across modules.

Centralizing these registries here keeps the dependency graph acyclic:
:mod:`perf_agent.environment` / :mod:`perf_agent.profiling` and
:mod:`perf_agent.agent` all need each other's objects at runtime, but only
ever import this module for the shared state.
"""

import threading
from typing import TYPE_CHECKING, Any, Dict

if TYPE_CHECKING:
    from perf_agent.session import OptimizationSession
    from perf_agent.agent import Agent

#: All live agents in this process, keyed by agent name (e.g. ``agent_001``).
agents: Dict[str, "Agent"] = {}

#: Successfully compiled TensorRT plugins, keyed by plugin id
#: (e.g. ``plugin_001``); values hold ``so_file`` / ``cu_file`` paths etc.
plugins: Dict[str, dict] = {}

#: Successful profiling runs, keyed by profiling id (e.g. ``profile_001``).
profiling_results: Dict[str, dict] = {}

#: The running OptimizationSession; set at session startup. Agents use it to
#: pick up pending user messages between LLM rounds (steering).
session: "OptimizationSession | None" = None


class InterruptState:
    """User-interrupt scope: the stop request and the chats it applies to.

    ``event`` is passed into streaming LLM requests so they can stop early;
    ``requested`` stays true until the agent loop acknowledges the interrupt
    (see ``perf_agent.agent.clean_interrupt_states``). The scope also counts
    its running (possibly nested) chat loops, so a request that arrives while
    none runs can be ignored instead of poisoning the next chat.
    """

    def __init__(self):
        """Create an idle scope (nothing requested, no chat running).

        Returns:
            None.
        """
        self.event = threading.Event()
        self.requested = False
        self._active_chats = 0
        self._active_chats_lock = threading.Lock()

    def request(self) -> None:
        """Request an interrupt of the chats in this scope.

        Returns:
            None.
        """
        self.requested = True
        self.event.set()

    def clear(self) -> None:
        """Acknowledge (reset) a requested interrupt.

        Returns:
            None.
        """
        self.requested = False
        self.event.clear()

    def begin_chat(self) -> None:
        """Mark that a chat loop of this scope started (nested chats stack).

        Returns:
            None.
        """
        with self._active_chats_lock:
            self._active_chats += 1

    def end_chat(self) -> None:
        """Mark that a chat loop of this scope finished.

        Returns:
            None.
        """
        with self._active_chats_lock:
            self._active_chats = max(0, self._active_chats - 1)

    def has_active_chat(self) -> bool:
        """Tell whether a chat loop of this scope is running.

        Returns:
            True while at least one chat of this scope runs.
        """
        with self._active_chats_lock:
            return self._active_chats > 0


#: Interrupt scope of the workflow - every agent of the run shares it, and
#: ESC / Stop / send-now target it. Read-only /ask forks get their own scope.
interrupt = InterruptState()


def get_agent(agent_name: str) -> "Agent | None":
    """Return a live agent by name, or None."""
    return agents.get(agent_name)


def register_agent(agent: Any) -> None:
    """Register a live agent under its name."""
    agents[agent.name] = agent


def unregister_agent(agent_name: str) -> None:
    """Remove an agent from the registry (missing names are ignored)."""
    agents.pop(agent_name, None)
