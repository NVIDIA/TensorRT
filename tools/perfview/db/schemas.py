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

from typing import Optional

from pydantic import BaseModel

class FileBase(BaseModel):
    """Fields required to create a stored-file row."""
    virtual_folder: str
    name: str
    signature: str
    description: str
    size_bytes: int

class File(FileBase):
    """ORM-compatible file schema (readable from model attributes)."""
    class Config:
        from_attributes = True

class ViewBase(BaseModel):
    """Fields required to create a view row (meta_data is a JSON string)."""
    name: str
    virtual_folder: str
    view_type: str
    meta_data: str

class View(ViewBase):
    """ORM-compatible view schema (readable from model attributes)."""
    class Config:
        from_attributes = True

class IssueBase(BaseModel):
    """Fields required to create an issue row (associate_nodes is a JSON string)."""
    keywords: str
    description: str
    view_id: int
    creator: str
    perf_impact: Optional[float] = None
    associate_nodes: str

class Issue(IssueBase):
    """ORM-compatible issue schema (readable from model attributes)."""
    class Config:
        from_attributes = True