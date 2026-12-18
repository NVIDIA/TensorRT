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

"""Static entry pages."""
import json

from fastapi import APIRouter
from fastapi.responses import FileResponse, Response

from app.core.common import success
from app.core.config import SERVER_NAME, SERVER_VERSION

router = APIRouter(tags=["pages"])


@router.get("/api/server/info")
async def server_info():
    """Identify this server: name and version, for clients' preflight checks.

    The perfview CLI calls this before doing any real work to verify both
    that the configured address is reachable and that it actually is a
    PerfView server (and not some other service answering on that port).

    Returns:
        Success envelope {"status": "ok", "data": {"name": "PerfView",
        "version": str}}.
    """
    return success(name=SERVER_NAME, version=SERVER_VERSION)


@router.get("/static/version.js")
def frontend_version_script():
    """Serve the pages' version globals, generated from SERVER_VERSION.

    Pages load this classic script BEFORE their other scripts/modules, so
    both inline scripts and ES modules can rely on its globals:
    window.PERFVIEW_VERSION and window.pv_storage_key(name), which prefixes
    every browser-storage key with the version ("v<version>:<name>") so data
    written by one PerfView version is never read by another - a version
    bump simply starts from clean defaults instead of migrating.

    Returns:
        The JavaScript source (application/javascript).
    """
    source = f"""window.PERFVIEW_VERSION = {json.dumps(SERVER_VERSION)};

/**
 * Build the version-prefixed localStorage key for a storage entry
 * ("v<version>:<name>").
 *
 * @param {{string}} name - The bare storage entry name.
 * @returns {{string}} The key including the version prefix.
 */
window.pv_storage_key = function(name){{
    return "v" + window.PERFVIEW_VERSION + ":" + name;
}};
"""
    return Response(source, media_type="application/javascript")


@router.get("/")
def show_home():
    """Serve the home page (static/index.html).

    Returns:
        FileResponse streaming static/index.html.
    """
    return FileResponse("static/index.html")


@router.get("/views")
def show_views():
    """Serve the view list page (static/views.html).

    Returns:
        FileResponse streaming static/views.html.
    """
    return FileResponse("static/views.html")


@router.get("/create")
def show_create():
    """Serve the view creation page (static/create_view.html).

    Returns:
        FileResponse streaming static/create_view.html.
    """
    return FileResponse("static/create_view.html")


@router.get("/help")
def show_help():
    """Serve the help page (static/help.html): quick start, best practices and FAQ.

    Returns:
        FileResponse streaming static/help.html.
    """
    return FileResponse("static/help.html")
