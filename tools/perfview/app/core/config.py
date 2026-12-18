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

"""Server configuration: environment variables, storage roots and path helpers."""
import os

# Server identity, reported by GET /api/server/info (the CLI's preflight
# uses it to confirm the address really is a PerfView server).
SERVER_NAME = "PerfView"
SERVER_VERSION = "2.1.0"

DATA_ROOT = os.path.abspath(os.getenv("PERFVIEW_DATA_ROOT", "./datas"))
REFERENCE_DATA_ROOT = os.path.abspath(os.getenv("PERFVIEW_REFERENCE_DATA_ROOT", "./datas/reference"))
ONNX_LAYOUT_CACHING_ROOT = os.path.join(DATA_ROOT, "caching", "onnx_layout")
TEMP_DIR = os.path.join(DATA_ROOT, "temp")
FILES_ROOT = os.path.join(DATA_ROOT, "files")
VIEWS_ROOT = os.path.join(DATA_ROOT, "views")

for _path in (DATA_ROOT, REFERENCE_DATA_ROOT, ONNX_LAYOUT_CACHING_ROOT, TEMP_DIR, FILES_ROOT, VIEWS_ROOT):
    os.makedirs(_path, exist_ok=True)

# Import-time config dump only in verbose mode; the launcher (app.serve)
# prints a clean summary banner instead.
if os.getenv("PERFVIEW_VERBOSE") == "1":
    print(f"REFERENCE_DATA_ROOT: {REFERENCE_DATA_ROOT}")
    print(f"DATA_ROOT: {DATA_ROOT}")
    print(f"TEMP_DIR: {TEMP_DIR}")


def stored_file_path(file_id: int) -> str:
    """Absolute path of an uploaded file managed by the files table.

    Args:
        file_id: Primary key of the files row.

    Returns:
        Absolute path under FILES_ROOT named by the zero-padded 12-digit id.
    """
    return os.path.join(FILES_ROOT, f"{file_id:012d}")


def view_folder(view_id: int) -> str:
    """Absolute path of the working folder of a view.

    Args:
        view_id: Primary key of the views row.

    Returns:
        Absolute path under VIEWS_ROOT named by the zero-padded 12-digit id.
    """
    return os.path.join(VIEWS_ROOT, f"{view_id:012d}")
