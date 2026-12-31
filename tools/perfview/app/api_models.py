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

"""Typed request bodies for the JSON API.

Every JSON POST endpoint takes one of these models: FastAPI validates the
payload up front, so a missing or mistyped field produces a standard
`{"status": "failed", "message": ...}` response (see app.main handlers)
instead of an opaque KeyError 500. The models also make /docs usable.
"""
from typing import List, Optional

from pydantic import BaseModel


# ---- files ----

class CreateFileFromLocalPathRequest(BaseModel):
    """Register a file already on the server's reference filesystem by absolute path."""
    path: str


class CreateFileFromUrlRequest(BaseModel):
    """Download a URL and store it as a file."""
    file_url: str
    file_name: Optional[str] = None
    folder: str = "default"
    description: Optional[str] = None


class CreateFileFromSshRequest(BaseModel):
    """Copy a remote file over ssh/scp and store it as a file."""
    ip: str
    path: str
    password: str
    file_name: Optional[str] = None
    folder: str = "default"
    description: Optional[str] = None


class GenerateFromLogfileRequest(BaseModel):
    """Generate layer-info/profile files from a stored TensorRT build log."""
    build_log_file_id: int


# ---- views ----

class ListViewsForDownloadRequest(BaseModel):
    """Select views to export, by id or by virtual folder."""
    view_id: Optional[int] = None
    folder: Optional[str] = None
    limit: int = 100


class ListViewsByKeywordRequest(BaseModel):
    """Paginated keyword search over views, optionally filtered by view type."""
    keywords: str = ""
    page: int = 0
    pagesize: int = 20
    view_type: Optional[str] = None


class ViewReference(BaseModel):
    """Reference to a view, either local (view_id) or on a remote server (view_url)."""
    type: Optional[str] = None
    view_id: Optional[int] = None
    view_url: Optional[str] = None


class GetViewsInfoRequest(BaseModel):
    """Resolve info for a source view and an optional comparison view."""
    source_view: Optional[ViewReference] = None
    comparison_view: Optional[ViewReference] = None


class AttachFileRequest(BaseModel):
    """Attach an uploaded file to a view."""
    file_id: int


# ---- issues ----

class CreateIssueRequest(BaseModel):
    """Create an issue on a view."""
    view_id: int
    keywords: str
    description: str
    creator: str
    perf_impact: Optional[float] = None
    associate_nodes: dict


class UpdateIssueRequest(BaseModel):
    """Update an existing issue."""
    issue_id: int
    keywords: str
    description: str
    creator: str
    perf_impact: Optional[float] = None
    associate_nodes: dict


# ---- profiling ----

class ExecuteGraphCodeRequest(BaseModel):
    """Compile subgraph DSL code, optionally loading the resulting ONNX graph."""
    code: str
    load_onnx: bool = False
    name: str


class SubgraphTabRequest(BaseModel):
    """Save the DSL code of a named subgraph tab."""
    code: str
    name: str


class ProfileNameRequest(BaseModel):
    """Address a profiling run by name."""
    name: str


class RunPipelineRequest(BaseModel):
    """Compile DSL code and run the profiling pipeline script on a remote device."""
    code: str
    name: str
    profiling_script: str
    force: bool = False


class ConsoleLogRequest(BaseModel):
    """Fetch a slice of a profiling run's console log."""
    name: str
    start_pos: int = 0
    num_lines: int = 100


class RemoveProfilingFileRequest(BaseModel):
    """Remove one output file from a profiling run."""
    profile_name: str
    file_name: str


# ---- perf agent ----

class SubmitAgentTaskRequest(BaseModel):
    """Launch a perf-agent optimization task on the selected nodes (1-based ids).

    Where the agent runs follows the configuration's top-level "mode":
    "native" uploads the repo/model/configuration/startup_script into
    agent_installation_folder ON THE BOARD (host/user/password) and executes
    the script there; "remote" prepares the same workspace locally on this
    server and runs the script here (the agent then reaches the board via
    the configuration's remote_device). The script sources the python
    environment itself - nothing is installed automatically.
    """
    llm_base_url: str
    llm_model: str
    llm_key: str
    host: str
    port: int
    user: str
    password: str
    configuration: str
    startup_script: str
    select_node_ids: List[int]
    agent_installation_folder: str = ""
