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

"""View lifecycle: creation, update, listing, rendering and derived reports."""
import json
import os
import re
from html import escape
from urllib.parse import quote

import onnx
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

import app.services.node_tree
import app.services.subgraph_export
import app.services.health_check
from app.api_models import (
    AttachFileRequest,
    GetViewsInfoRequest,
    ListViewsByKeywordRequest,
    ListViewsForDownloadRequest,
)
from app.core.common import ApiError, failed, format_date, success
from app.core.config import stored_file_path, view_folder
from app.services.node_tree import build_nodes_tree
from app.services.subgraph_export import extract_all_subgraphs
from app.services.health_check import HealthChecker
from app.services.pipeline_runner import repair_view_profiling_runs
from app.services.subgraph_extract import extract_model_subgraph_in_subprocess
from app.services.storage import attachment_meta
from app.services.views import (
    ONNX_VIEW_TYPES,
    get_remote_view_info_implement,
    get_view_info_implement,
    make_onnx_view,
    make_trex_view,
    load_view_json_cache,
    resolve_view_model,
    stamp_zip_cache,
    store_view_json_cache,
    update_onnx_view,
    view_cache_key,
    zip_cache_matches,
)
from db import dao
from db.session import default_db_depends

router = APIRouter(tags=["views"])

_template_cache = {}


def _load_template(path):
    """Static page templates are read once per process (invalidated by mtime).

    Args:
        path: Filesystem path of the HTML template to load.

    Returns:
        The template file's content as a string, served from the in-process
        cache unless the file's mtime changed since it was cached.
    """
    mtime = os.path.getmtime(path)
    cached = _template_cache.get(path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    with open(path, "r") as f:
        content = f.read()
    _template_cache[path] = (mtime, content)
    return content


def _view_summary(view):
    """Convert a View ORM instance into its list-API summary dict.

    Args:
        view: View ORM instance (db row).

    Returns:
        Dict with keys idd (the view id), name, virtual_folder, view_type,
        meta_data (decoded JSON dict, {} when empty) and create_time /
        update_time formatted as "YYYY-mm-dd HH:MM:SS" strings.
    """
    return dict(
        idd=view.id,
        name=view.name,
        virtual_folder=view.virtual_folder,
        view_type=view.view_type,
        meta_data=json.loads(view.meta_data) if view.meta_data else {},
        create_time=format_date(view.create_time),
        update_time=format_date(view.update_time)
    )


@router.post("/api/views/create")
async def create_view(request: Request, db: Session = default_db_depends):
    """Create a view from a JSON metadata body ("view_type": "onnx" or "trex"); returns view_id (and metrics for onnx).

    Args:
        request: Incoming HTTP request whose JSON body is the view metadata,
            including "view_type" ("onnx" or "trex") and the file references
            the builder needs (model, layerinfo, profile, ...).
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {...}}: for "trex" the data
        is {"view_id": int}; for "onnx" it is the result of make_onnx_view
        (view_id plus build metrics). A failure envelope is returned for an
        unknown view_type.
    """
    metadata = await request.json()
    view_type = metadata.get("view_type")
    # View building loads the full model and runs the layout subprocess; it can
    # take minutes, so it must not run on the event loop.
    if view_type == "onnx":
        result = await run_in_threadpool(make_onnx_view, db, metadata)
    elif view_type == "trex":
        view_id = await run_in_threadpool(make_trex_view, db, metadata)
        result = dict(view_id=view_id)
    else:
        return failed(f"Unknown view type: {view_type}.")

    return success(**result)


@router.post("/api/views/{view_id}/update")
async def update_view(request: Request, view_id: int, db: Session = default_db_depends):
    """Rebuild an existing onnx view with new metadata (null fields keep the previous value).

    Args:
        request: Incoming HTTP request whose JSON body is the new view
            metadata; "view_type" must be "onnx".
        view_id: Id of the view to rebuild.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {...}} with the result of
        update_onnx_view, or a failure envelope for an unsupported view_type.
    """
    metadata = await request.json()
    view_type = metadata.get("view_type")
    if view_type == "onnx":
        result = await run_in_threadpool(update_onnx_view, db, view_id, metadata)
        return success(**result)
    return failed(f"Unsupported view type: {view_type}.")


@router.post("/api/views/download-list")
async def list_views_for_download(params: ListViewsForDownloadRequest, db: Session = default_db_depends):
    """List views selected by view_id or folder (limit capped at 100); returns view summaries and the total count.

    Args:
        params: ListViewsForDownloadRequest with optional view_id, optional
            folder (at least one required) and limit (clamped to 1..100).
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"views": [...], "count":
        int}} where each view summary holds idd, name, virtual_folder,
        view_type, meta_data, create_time and update_time; or a failure
        envelope when neither view_id nor folder is provided.
    """
    if params.view_id is None and params.folder is None:
        return failed("Must be fed at least one parameter.")

    limit = max(min(params.limit, 100), 1)
    views, count = dao.find_view_for_download(db, params.view_id, params.folder, limit=limit)
    return success(views=[_view_summary(view) for view in views], count=count)


@router.post("/api/views/search")
async def list_views_by_keyword(params: ListViewsByKeywordRequest, db: Session = default_db_depends):
    """Paginated keyword search over views for the views listing page.

    Args:
        params: ListViewsByKeywordRequest with keywords, page (0-based,
            clamped to >= 0), pagesize (clamped to 1..50) and an optional
            view_type filter.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"views": [...], "count":
        int}} where each row holds idd, name, virtual_folder, view_type,
        description, create_time and update_time (a lightweight summary:
        the full metadata is intentionally not shipped to the list page).
    """
    page = max(0, params.page)
    pagesize = max(1, min(params.pagesize, 50))
    views, count = dao.find_view_by_keyword(db, params.keywords, page, pagesize, params.view_type)

    rows = []
    for view in views:
        try:
            description = (json.loads(view.meta_data) or {}).get("description", "") if view.meta_data else ""
        except ValueError:
            description = ""
        rows.append(dict(
            idd=view.id,
            name=view.name,
            virtual_folder=view.virtual_folder,
            view_type=view.view_type,
            description=description,
            create_time=format_date(view.create_time),
            update_time=format_date(view.update_time),
        ))
    return success(views=rows, count=count)


@router.post("/api/views/{view_id}/delete")
async def delete_view(view_id: int, db: Session = default_db_depends):
    """Soft-delete a view: marks views.status as "delete" and nothing else.

    No database rows, stored files or on-disk view data are removed; the
    view simply disappears from every listing and lookup. Restoring is a
    matter of resetting the status column.

    Args:
        view_id: Id of the view to delete.
        db: Database session.

    Returns:
        Success envelope with empty data; failed envelope when the view
        does not exist (or was already deleted).
    """
    view_instance = dao.find_view_by_id(db, view_id)
    if view_instance is None:
        return failed(f"Unknown view_id: {view_id}")

    dao.delete_view(db, view_instance)
    db.commit()
    return success()


@router.post("/api/views/{view_id}/info")
def get_view_info(view_id: int, db: Session = default_db_depends):
    """Return a view's info with file ids expanded to file metadata dicts.

    Args:
        view_id: Id of the view to describe.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {...}} whose data is the
        dict built by get_view_info_implement (view fields and metadata with
        referenced file ids expanded into file metadata dicts).

    Raises:
        ApiError: propagated from get_view_info_implement when the view or a
            referenced file cannot be resolved (rendered as the failed
            envelope by the global handler).
    """
    return success(**get_view_info_implement(view_id, db))


@router.post("/api/views/info-batch")
async def get_views_info(params: GetViewsInfoRequest, db: Session = default_db_depends):
    """Resolve a source view and an optional comparison view, each addressed by view_id or a remote view_url.

    Remote views are forked: their files are copied into this server first.

    Args:
        params: GetViewsInfoRequest with source_view (required; type
            "view_id" or "view_url") and optional comparison_view (type
            "view_id", "view_url" or "empty").
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"source_view": {...},
        "comparison_view": {...}|null}} with each resolved view's info dict,
        or a failure envelope when source_view is missing or a type is
        unsupported.

    Raises:
        ApiError: when resolving the source or comparison view fails (the
            message says which one), rendered as the failed envelope by the
            global handler.
    """
    source_view = params.source_view
    comparison_view = params.comparison_view

    if source_view is None:
        return failed("Missing parameter source_view")

    source_view_type = source_view.type
    if source_view_type not in ["view_url", "view_id"]:
        if source_view_type == "empty":
            return failed("Missing parameter source_view. It is empty.")
        return failed(f"Unsupported view type: {source_view_type}")

    comparison_view_type = comparison_view.type if comparison_view is not None else None
    if comparison_view_type not in ["view_url", "view_id", "empty", None]:
        return failed(f"Unsupported view type: {comparison_view_type}")

    source_view_response = None
    try:
        if source_view_type == "view_id":
            source_view_response = get_view_info_implement(source_view.view_id, db)
        elif source_view_type == "view_url":
            source_view_response = await get_remote_view_info_implement(source_view.view_url, db)
    except ApiError as e:
        raise ApiError(f"Failed to get source view: {e.message}")

    comparison_view_response = None
    try:
        if comparison_view_type == "view_id":
            comparison_view_response = get_view_info_implement(comparison_view.view_id, db)
        elif comparison_view_type == "view_url":
            comparison_view_response = await get_remote_view_info_implement(comparison_view.view_url, db)
    except ApiError as e:
        raise ApiError(f"Failed to get comparison view: {e.message}")

    db.commit()
    return success(
        source_view=source_view_response,
        comparison_view=comparison_view_response
    )


@router.post("/api/views/{view_id}/metadata")
def get_view_metadata(view_id: int, db: Session = default_db_depends):
    """Return the raw metadata dict stored on a view.

    Args:
        view_id: Id of the view.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {...}} whose data is the
        view's stored meta_data JSON decoded to a dict ({} when empty), or a
        failure envelope when view_id is unknown.
    """
    view_instance = dao.find_view_by_id(db, view_id)
    if view_instance is None:
        return failed(f"Unknown view_id: {view_id}")

    meta_data = json.loads(view_instance.meta_data) if view_instance.meta_data else {}
    return success(**meta_data)


@router.post("/api/views/{view_id}/health-check")
async def health_check(view_id: int, db: Session = default_db_depends):
    """Run (or return the cached) HealthChecker analysis of the view's model; returns the issue list.

    Results are cached in the view folder's health_check.json, keyed by the
    view's model file and the checker implementation (see view_cache_key),
    so updating the view to another model rebuilds them.

    Args:
        view_id: Id of the view whose ONNX model is analyzed.
        db: Database session used to resolve the view's model path.

    Returns:
        Success envelope {"status": "ok", "data": {"issues": [...]}} with the
        HealthChecker issue list.

    Raises:
        ApiError: propagated from resolve_view_model when the view or its
            model cannot be resolved.
    """
    _, view_meta_data, model_path = resolve_view_model(db, view_id)
    health_check_path = os.path.join(view_folder(view_id), "health_check.json")
    cache_key = view_cache_key(view_meta_data["model"], app.services.health_check)
    issues = load_view_json_cache(health_check_path, cache_key)
    if issues is not None:
        return success(issues=issues)

    def run_check():
        """Load the model (without external data) and run all health checks.

        Returns:
            The HealthChecker.check_all() issue list.
        """
        model_proto = onnx.load(model_path, load_external_data=False)
        checker = HealthChecker(model_proto)
        return checker.check_all()

    issues = await run_in_threadpool(run_check)
    store_view_json_cache(health_check_path, cache_key, issues)

    return success(issues=issues)


@router.post("/api/views/{view_id}/model-tree")
async def get_model_tree(view_id: int, db: Session = default_db_depends):
    """Build (or return the cached) hierarchical node tree of the view's model for UI navigation.

    Results are cached in the view folder's model_tree.json, keyed by the
    view's model file and the generator implementation (see
    view_cache_key), so updating the view to another model rebuilds them.

    Args:
        view_id: Id of the view whose ONNX model is inspected.
        db: Database session used to resolve the view's model path.

    Returns:
        Success envelope {"status": "ok", "data": {"tree": {...}}} with the
        hierarchical node tree built by build_nodes_tree.

    Raises:
        ApiError: propagated from resolve_view_model when the view or its
            model cannot be resolved.
    """
    _, view_meta_data, model_path = resolve_view_model(db, view_id)
    model_tree_path = os.path.join(view_folder(view_id), "model_tree.json")
    cache_key = view_cache_key(view_meta_data["model"], app.services.node_tree)
    tree = load_view_json_cache(model_tree_path, cache_key)
    if tree is not None:
        return success(tree=tree)

    def build_tree():
        """Load the model (without external data) and build its node tree.

        Returns:
            The hierarchical node tree from build_nodes_tree.
        """
        model_proto = onnx.load(model_path, load_external_data=False)
        return build_nodes_tree(model_proto)

    tree = await run_in_threadpool(build_tree)
    store_view_json_cache(model_tree_path, cache_key, tree)

    return success(tree=tree)


@router.post("/api/views/{view_id}/subgraphs/extract")
async def extract_subgraphs_basedon_layerinfo(view_id: int, db: Session = default_db_depends):
    """Export every engine layer's subgraph into a cached zip; returns the download URL.

    The zip is cached in the view folder, keyed (in its archive comment) by
    the view's model and layerinfo files, the name prefix and the extractor
    implementation, so it is rebuilt whenever an update changes any of them.

    Args:
        view_id: Id of the view; its metadata must reference a layerinfo file.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"file_url":
        "/api/views/<view_id>/subgraphs/download"}}, or a failure envelope
        when the layerinfo file is missing or extraction fails.

    Raises:
        ApiError: propagated from resolve_view_model when the view or its
            model cannot be resolved.
    """
    view_instance, view_meta_data, model_path = resolve_view_model(db, view_id)
    layerinfo_file_id = view_meta_data.get("layerinfo", None)
    if layerinfo_file_id is None:
        return failed("Can not found layerinfo file in the view meta data.")

    layerinfo_path = stored_file_path(layerinfo_file_id)
    if not os.path.exists(layerinfo_path):
        return failed(f"Can not found the layerinfo file in the file system: {layerinfo_file_id}")

    output_file_path = os.path.join(view_folder(view_id), "subgraphs_extracted_by_layerinfo.zip")
    prefix_name = view_meta_data.get("name")
    if prefix_name is None or prefix_name == "":
        prefix_name = f"view{view_id}"
    cache_key = view_cache_key(view_meta_data["model"], layerinfo_file_id, prefix_name,
                               app.services.subgraph_export)

    if not zip_cache_matches(output_file_path, cache_key):
        ok = await run_in_threadpool(
            extract_all_subgraphs, prefix_name, model_path, layerinfo_path, output_file_path,
            automatic_complete_subgraph=True)
        if not ok:
            return failed(f"Failed to extract subgraphs based on layerinfo: view id is {view_id}")
        stamp_zip_cache(output_file_path, cache_key)

    return success(file_url=f"/api/views/{view_id}/subgraphs/download")


@router.get("/api/views/{view_id}/subgraphs/download")
def download_view_subgraphs(view_id: str):
    """Download the previously extracted subgraphs zip of a view.

    Args:
        view_id: Id of the view as a path string (must parse as int).

    Returns:
        FileResponse streaming subgraphs_extracted_by_layerinfo.zip as
        "view<id>_subgraphs.zip", or a plain-text error response when the id is
        invalid or the zip does not exist (404).
    """
    try:
        view_id = int(view_id)
    except Exception:
        return PlainTextResponse(f"Unknown view_id: {view_id}")

    output_file_path = os.path.join(view_folder(view_id), "subgraphs_extracted_by_layerinfo.zip")
    if not os.path.exists(output_file_path):
        return PlainTextResponse(f"Can not found subgraphs file from view: {view_id}", 404)

    return FileResponse(output_file_path, 200, filename=f"view{view_id}_subgraphs.zip")


@router.get("/view/{view_id}")
def show_view(view_id: str, db: Session = default_db_depends):
    """Serve the HTML page of a view (onnx or trex template with the view's data paths injected).

    Opening an onnx view also repairs it: profiling runs whose owner process
    no longer exists (e.g. after a server restart) are marked as errored, so
    their tabs never stay "running" forever.

    Args:
        view_id: Id of the view as a path string (must parse as int).
        db: Database session.

    Returns:
        HTMLResponse with static/onnx.html or static/trex.html, its meta tags
        rewritten to point at the view's graph JSON / SVG data plus view-id
        and view-name; or a plain-text error response for an invalid/unknown id
        or an unsupported view type (404).
    """
    try:
        view_id = int(view_id)
    except Exception:
        return PlainTextResponse(f"Unknown view_id: {view_id}")

    view_instance = dao.find_view_by_id(db, view_id)
    if view_instance is None:
        return PlainTextResponse(f"Unknown view_id: {view_id}")

    view_type = view_instance.view_type
    view_name = escape(view_instance.name or "", quote=True)
    if view_type in ONNX_VIEW_TYPES:
        repair_view_profiling_runs(view_id)
        content = _load_template("static/onnx.html")
        graph_json_path = os.path.join("/datas", "views", f"{view_id:012d}", "model.graph.json")
        content = content.replace('<meta name="onnx-json-url" content=""/>', f'<meta name="onnx-json-url" content="{graph_json_path}" />\n\t<meta name="view-id" content="{view_id}" />\n\t<meta name="view-name" content="{view_name}" />')
        return HTMLResponse(content)
    elif view_type == "trex":
        content = _load_template("static/trex.html")
        view_svg_path = os.path.join("/datas", "views", f"{view_id:012d}", "view.svg")
        content = content.replace('<meta name="view-svg-path" content=""/>', f'<meta name="view-svg-path" content="{view_svg_path}" />\n\t<meta name="view-id" content="{view_id}" />\n\t<meta name="view-name" content="{view_name}" />')
        return HTMLResponse(content)

    return PlainTextResponse(f"Unsupported view type: {view_type}", 404)


@router.get("/related_trex_view/{view_id}")
async def related_trex_view(view_id: int, db: Session = default_db_depends):
    """Redirect to the trex view related to an onnx view, creating it on first access.

    The created trex view reuses the onnx view's layerinfo/profile files and
    its id is remembered in the onnx view's metadata by make_trex_view.

    Args:
        view_id: Id of the onnx view.
        db: Database session.

    Returns:
        RedirectResponse to "/view/<related trex view id>", or a plain-text error
        response for an unknown id, a non-onnx view type or a creation
        failure (500).
    """
    view_instance = dao.find_view_by_id(db, view_id)
    if view_instance is None:
        return PlainTextResponse(f"Unknown view_id: {view_id}")

    if view_instance.view_type not in ONNX_VIEW_TYPES:
        return PlainTextResponse(f"Unknown view type: {view_instance.view_type}.")

    view_meta_data = json.loads(view_instance.meta_data)
    related_view_id = view_meta_data.get("related_trex_view_id", None)
    if related_view_id is not None:
        return RedirectResponse(f"/view/{related_view_id}")

    meta_data = dict(
        layerinfo=view_meta_data.get("layerinfo", None),
        profile=view_meta_data.get("profile", None),
        folder=view_instance.virtual_folder,
        description=f"Related to {view_id}",
        name=view_instance.name,
        view_type="trex",
        related_view_id=view_id
    )
    try:
        view_id = await run_in_threadpool(make_trex_view, db, meta_data, view_instance)
    except ApiError as e:
        return PlainTextResponse(f"Failed to create the related trex view: {e.message}", 500)
    return RedirectResponse(f"/view/{view_id}")


@router.get("/subgraph/{view_id}")
def subgraph(view_id: int, layerids: str, db: Session = default_db_depends):
    """Stream an ONNX subgraph of the view's model containing the comma-separated 1-based layer ids.

    Args:
        view_id: Id of the view whose model is sliced.
        layerids: Query parameter, comma-separated 1-based node ids (digits
            and commas only).
        db: Database session.

    Returns:
        StreamingResponse with the extracted .onnx subgraph as an attachment
        named "<model base>-sg<count>.onnx", or a plain-text error response for
        invalid/empty layerids (403/404) or an unresolvable view (404).
    """
    if layerids is None or not re.fullmatch(r"\d+(?:,\d+)*", layerids):
        return PlainTextResponse(f"Invalid layerids: {layerids}", 403)

    try:
        view_instance, meta_data, model_path = resolve_view_model(db, view_id)
        model_instance = dao.find_file_by_id(db, meta_data["model"])
    except ApiError as e:
        return PlainTextResponse(e.message, 404)

    layerids = set(map(int, layerids.split(",")))
    if len(layerids) == 0:
        return PlainTextResponse(f"Empty layerids. view_id = {view_id}", 404)

    bio, filesize, _missing_weights = extract_model_subgraph_in_subprocess(model_path, layerids)
    file_name = os.path.splitext(model_instance.name)[0] + "-sg" + str(len(layerids)) + ".onnx"
    return StreamingResponse(bio, headers={
        "Content-Length": str(filesize),
        "Content-Disposition": "attachment; filename*=utf-8''" + quote(file_name, safe=""),
    })


@router.post("/api/views/{view_id}/files/attach")
async def attach_file_to_view(view_id: int, params: AttachFileRequest, db: Session = default_db_depends):
    """Append an uploaded file's metadata to the view's attachments list.

    Args:
        view_id: Id of the view receiving the attachment.
        params: AttachFileRequest with file_id of the stored file to attach.
        db: Database session.

    Returns:
        Empty success envelope {"status": "ok", "data": {}}, or a failure
        envelope when the file or the view does not exist.
    """
    file_instance = dao.find_file_by_id(db, params.file_id)
    if file_instance is None:
        return failed(f"Can not found file by file_id: {params.file_id}")

    view_instance = dao.find_view_by_id(db, view_id)
    if view_instance is None:
        return failed(f"Unknown view_id: {view_id}")

    view_meta_data = json.loads(view_instance.meta_data)
    if "attachments" not in view_meta_data:
        view_meta_data["attachments"] = []

    view_meta_data["attachments"].append(attachment_meta(file_instance))
    view_instance.meta_data = json.dumps(view_meta_data)
    db.commit()
    return success()
