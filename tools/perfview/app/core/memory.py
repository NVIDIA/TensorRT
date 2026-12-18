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

"""Return freed heap memory to the operating system after heavy work.

After a large model build the Python objects are freed by refcounting, but
glibc keeps the released heap pages mapped in the worker, so a long-lived
worker stays at its build high-water mark (observed ~180 MB extra per worker)
and that memory later lands in swap. malloc_trim(0) hands the free pages back.
It does not walk Python objects, and ctypes releases the GIL during the call,
so unlike gc.collect() it cannot stall the worker's health-check thread.
"""
import ctypes
import ctypes.util

try:
    _libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
    _malloc_trim = _libc.malloc_trim
    _malloc_trim.argtypes = [ctypes.c_size_t]
    _malloc_trim.restype = ctypes.c_int
except (OSError, AttributeError):
    # Non-glibc platforms (macOS, musl) have no malloc_trim: trimming is a no-op.
    _malloc_trim = None


def release_free_memory() -> bool:
    """Ask glibc to return free heap pages to the OS (malloc_trim(0)).

    Returns:
        True when glibc released some memory, False when nothing was released
        or malloc_trim is unavailable on this platform.
    """
    if _malloc_trim is None:
        return False
    return bool(_malloc_trim(0))
