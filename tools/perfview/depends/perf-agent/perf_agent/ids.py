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

"""Thread-safe ID allocators for the entities created during a session.

Each allocator produces zero-padded sequential names such as ``agent_001``,
``env_002`` and so on. IDs are unique within a single process run; they are
not persisted across restarts.
"""

import threading


class IdAllocator:
    """Allocate sequential ``<prefix>_NNN`` identifiers in a thread-safe way."""

    def __init__(self, prefix: str):
        self._prefix = prefix
        self._counter = 0
        self._lock = threading.Lock()

    def next(self) -> str:
        """Return the next identifier.

        Returns:
            ``<prefix>_NNN``.
        """
        with self._lock:
            self._counter += 1
            return f"{self._prefix}_{self._counter:03d}"

    def reserve(self, number: int) -> None:
        """Make sure later identifiers are numbered above ``number``.

        Args:
            number: The highest number already in use.

        Returns:
            None.
        """
        with self._lock:
            self._counter = max(self._counter, number)


_session_agent_ids = IdAllocator("agent")
_env_ids = IdAllocator("env")
_profiling_ids = IdAllocator("profile")
_plugin_ids = IdAllocator("plugin")
_fork_ids = IdAllocator("fork")


def alloc_new_session_agent_id() -> str:
    """Return the next unique agent id (``agent_NNN``)."""
    return _session_agent_ids.next()


def reserve_session_agent_ids(number: int) -> None:
    """Skip agent ids up to ``agent_<number>`` (taken by restored agents).

    Args:
        number: The highest agent number already in use.

    Returns:
        None.
    """
    _session_agent_ids.reserve(number)


def alloc_new_env_id() -> str:
    """Return the next unique environment id (``env_NNN``)."""
    return _env_ids.next()


def alloc_new_profiling_id() -> str:
    """Return the next unique profiling id (``profile_NNN``)."""
    return _profiling_ids.next()


def alloc_new_plugin_id() -> str:
    """Return the next unique plugin id (``plugin_NNN``)."""
    return _plugin_ids.next()


def alloc_new_fork_id() -> str:
    """Return the next unique fork suffix (``fork_NNN``)."""
    return _fork_ids.next()
