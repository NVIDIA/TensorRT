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

"""Platform family resolution.

The platform suffix selects the platform knowledge prompt file
(``agents/knowledge/<suffix>.md``) and the trtexec precision
option handling (Orin platforms use ``--fp16/--int8``, everything else uses
``--stronglyTyped``).
"""


def resolve_platform_suffix(profiling_platform: str, tensorrt_version: str) -> str:
    """Map a profiling platform name + TensorRT version to a platform family.

    Args:
        profiling_platform: The ``description.Platform`` value from the
            profiling config, e.g. ``"NVIDIA OrinX Linux"``.
        tensorrt_version: The ``description."TensorRT Version"`` value,
            e.g. ``"10.13.3.7"``.

    Returns:
        One of ``"orin8x"``, ``"orin10x"``, ``"thor"``, ``"x86"``.

    Raises:
        ValueError: For an Orin platform with an unknown TensorRT major version.
    """
    platform_lower = profiling_platform.lower()
    if platform_lower.find("orin") != -1:
        if tensorrt_version.startswith("8."):
            return "orin8x"
        if tensorrt_version.startswith("10."):
            return "orin10x"
        raise ValueError(f"Invalid TensorRT version: {tensorrt_version}")

    if platform_lower.find("thor") != -1:
        return "thor"

    # Unknown platforms are treated as x86 hosts.
    return "x86"
