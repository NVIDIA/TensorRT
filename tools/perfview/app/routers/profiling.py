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

"""Interactive subgraph editing and remote profiling pipelines."""
import json
import os
import shutil
import time
import traceback
from datetime import datetime
from urllib import parse as urlparse

import aiofiles
import asyncio
import onnx
from fastapi import APIRouter, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api_models import (
    ConsoleLogRequest,
    ExecuteGraphCodeRequest,
    ProfileNameRequest,
    RemoveProfilingFileRequest,
    RunPipelineRequest,
    SubgraphTabRequest,
)
from app.core.common import failed, format_date, is_safe_name, success
from app.core.config import view_folder
from app.core.fileio import LockedFile
from app.core.memory import release_free_memory
from app.services.code_compiler import generate_onnx_from_code
from app.services.graph_layout import dump_onnx
from app.services.pipeline_runner import PROFILING_TERMINAL_STATUSES, async_pipeline_runner, write_profiling_status
from app.services.views import resolve_view_model
from db.session import default_db_depends

router = APIRouter(tags=["profiling"])


def _profiling_folder(view_id: int, name: str = None) -> str:
    """Build the on-disk profiling folder path for a view (optionally for one tab).

    Args:
        view_id: Id of the view whose profiling folder is requested.
        name: Optional subgraph tab name; when given, the returned path points
            at that tab's subfolder.

    Returns:
        Absolute path "<view_folder>/profiling" or
        "<view_folder>/profiling/<name>".
    """
    folder = os.path.join(view_folder(view_id), "profiling")
    if name is not None:
        folder = os.path.join(folder, name)
    return folder


def _list_attached_files(attached_folder):
    """List the files in a tab's attached folder as {name, size, create_time} dicts.

    Args:
        attached_folder: Path of the tab's "attached" folder; a missing folder
            yields an empty list.

    Returns:
        List of dicts with name, size (bytes) and create_time (the file's
        mtime formatted as "YYYY-mm-dd HH:MM:SS").
    """
    attached_files = []
    if os.path.exists(attached_folder):
        for file in os.listdir(attached_folder):
            path = os.path.join(attached_folder, file)
            attached_files.append(dict(
                name=file, size=os.path.getsize(path),
                create_time=format_date(datetime.fromtimestamp(os.path.getmtime(path)))
            ))
    return attached_files


@router.post("/api/views/{view_id}/subgraph/execute")
async def execute_graph_code(view_id: int, params: ExecuteGraphCodeRequest, db: Session = default_db_depends):
    """Compile subgraph DSL code (optionally against the view's model) and save it into the named tab.

    On success returns the dumped model graph, console output and code_metas;
    compile errors come back with running_status "error" plus the traceback.

    Args:
        view_id: Id of the view the subgraph tab belongs to.
        params: ExecuteGraphCodeRequest with code (the DSL source), load_onnx
            (compile against the view's model when true) and name (the tab
            name, must pass is_safe_name validation).
        db: Database session used to resolve the view's model path.

    Returns:
        Success envelope {"status": "ok", "data": {...}}: on compile success
        data holds running_status "success", model (the dumped graph JSON),
        console_output and code_metas; on compile error it holds
        running_status "error", message, traceback and console_output. A
        failure envelope is returned for an invalid tab name.
    """
    code = params.code
    load_onnx = params.load_onnx
    name = params.name.strip()
    if not is_safe_name(name):
        return failed("Invalid name: " + name)

    model_proto = None
    if load_onnx:
        _, _, model_path = resolve_view_model(db, view_id)
        model_proto = await run_in_threadpool(onnx.load, model_path, load_external_data=False)

    output = await run_in_threadpool(generate_onnx_from_code, code, model_proto)
    del model_proto
    if output["status"] == "success":
        profiling_folder = _profiling_folder(view_id, name)
        model_file = os.path.join(profiling_folder, "model.onnx")
        os.makedirs(profiling_folder, exist_ok=True)
        await run_in_threadpool(onnx.save, output["model"], model_file)
        output["model"] = await run_in_threadpool(dump_onnx, output["model"])
        # Both protos (loaded and compiled) are freed now: return their pages.
        await run_in_threadpool(release_free_memory)

        code_file = os.path.join(profiling_folder, "code.txt")
        with LockedFile(code_file, "w") as f:
            f.write(code)

        meta_file = os.path.join(profiling_folder, "meta.json")
        if not os.path.exists(meta_file):
            with LockedFile(meta_file, "w") as f:
                json.dump(dict(profiling_files=[]), f)

        os.makedirs(os.path.join(profiling_folder, "attached"), exist_ok=True)
        os.makedirs(os.path.join(profiling_folder, "inputs"), exist_ok=True)
        os.makedirs(os.path.join(profiling_folder, "outputs"), exist_ok=True)

        return success(
            running_status="success",
            model=output["model"],
            console_output=output["console_output"],
            code_metas=output["code_metas"]
        )

    await run_in_threadpool(release_free_memory)
    return success(
        running_status="error",
        message=output["message"],
        traceback=output["traceback"],
        console_output=output["console_output"]
    )


@router.post("/api/views/{view_id}/subgraph/metas")
async def get_subgraph_metas(view_id: int, request: Request, db: Session = default_db_depends):
    """Return every subgraph tab of the view with its code, profiling files and attached files.

    Args:
        view_id: Id of the view whose tabs are listed.
        request: Incoming HTTP request (unused).
        db: Database session (unused).

    Returns:
        Success envelope {"status": "ok", "data": {"meta": {...}}} mapping
        each tab name to {"code": str, "profiling_files": [...],
        "attached_files": [{name, size, create_time}, ...]}; an empty mapping
        when no profiling folder or meta.json exists.
    """
    profiling_folder = _profiling_folder(view_id)
    meta_file = os.path.join(profiling_folder, "meta.json")
    subgraph_meta = {}
    if not os.path.exists(profiling_folder) or not os.path.exists(meta_file):
        return success(meta=subgraph_meta)

    with LockedFile(meta_file, "r") as f:
        try:
            profiling = json.load(f)
        except Exception:
            traceback.print_exc()
            profiling = {"tabs": []}

    for tab in (profiling.get("tabs") or []):
        tab_name = tab["name"]
        # Tolerate partially created tabs instead of failing the whole view.
        code = ""
        code_file = os.path.join(profiling_folder, tab_name, "code.txt")
        if os.path.exists(code_file):
            with LockedFile(code_file, "r") as f:
                code = f.read()

        meta = {"profiling_files": []}
        tab_meta_file = os.path.join(profiling_folder, tab_name, "meta.json")
        if os.path.exists(tab_meta_file):
            with LockedFile(tab_meta_file, "r") as f:
                meta = json.load(f)

        subgraph_meta[tab_name] = dict(
            code=code,
            profiling_files=meta.get("profiling_files", []),
            attached_files=_list_attached_files(os.path.join(profiling_folder, tab_name, "attached"))
        )
    return success(meta=subgraph_meta)


@router.post("/api/views/{view_id}/subgraph/tabs/create")
async def create_subgraph_tab(view_id: int, params: SubgraphTabRequest, db: Session = default_db_depends):
    """Create a named subgraph tab with the given DSL code and register it in the view's tab list.

    Args:
        view_id: Id of the view the tab is created on.
        params: SubgraphTabRequest with code (the DSL source saved to the
            tab's code.txt) and name (the tab name, must pass is_safe_name
            validation).
        db: Database session (unused).

    Returns:
        Empty success envelope {"status": "ok", "data": {}}, or a failure
        envelope for an invalid tab name.
    """
    code = params.code
    name = params.name.strip()
    if not is_safe_name(name):
        return failed("Invalid name: " + name)

    profiling_folder = _profiling_folder(view_id)
    code_file = os.path.join(profiling_folder, name, "code.txt")
    os.makedirs(os.path.dirname(code_file), exist_ok=True)
    with LockedFile(code_file, "w") as f:
        f.write(code)

    profiling = {"tabs": []}
    meta_file = os.path.join(profiling_folder, "meta.json")
    if os.path.exists(meta_file):
        with LockedFile(meta_file, "r") as f:
            try:
                profiling = json.load(f)
            except Exception:
                traceback.print_exc()
                profiling = {"tabs": []}

    # Saving onto an existing tab only rewrites its code: the tab list holds
    # each name once, so a later delete really removes the tab.
    if all(tab["name"] != name for tab in profiling["tabs"]):
        profiling["tabs"].append(dict(name=name))
    with LockedFile(meta_file, "w") as f:
        json.dump(profiling, f)

    return success()


@router.post("/api/views/{view_id}/subgraph/tabs/delete")
async def delete_subgraph_code(view_id: int, params: ProfileNameRequest, db: Session = default_db_depends):
    """Delete a subgraph tab's folder and remove it from the view's tab list.

    Args:
        view_id: Id of the view the tab belongs to.
        params: ProfileNameRequest with name, the tab to delete (must pass
            is_safe_name validation).
        db: Database session (unused).

    Returns:
        Empty success envelope {"status": "ok", "data": {}}, or a failure
        envelope for an invalid tab name.
    """
    name = params.name.strip()
    if not is_safe_name(name):
        return failed("Invalid name: " + name)

    profiling_folder = _profiling_folder(view_id, name)
    meta_file = os.path.join(_profiling_folder(view_id), "meta.json")
    if os.path.exists(profiling_folder):
        shutil.rmtree(profiling_folder)

    # The tab folder can exist before the view-level meta.json is written;
    # with no meta there is nothing to unlink from, so the delete is a no-op.
    if not os.path.exists(meta_file):
        return success()

    with LockedFile(meta_file, "r") as f:
        profiling = json.load(f)

    # Drop every entry of the name: meta.json files written before create
    # stopped duplicating entries can list a tab several times.
    profiling["tabs"] = [tab for tab in profiling["tabs"] if tab["name"] != name]

    with LockedFile(meta_file, "w") as f:
        json.dump(profiling, f)

    return success()


@router.post("/api/views/{view_id}/profiling/status")
async def get_profiling_pipeline_status(view_id: int, params: ProfileNameRequest, db: Session = default_db_depends):
    """Return the status/message of the named tab's profiling pipeline (retries briefly on read contention).

    Args:
        view_id: Id of the view the tab belongs to.
        params: ProfileNameRequest with name, the tab whose pipeline status is
            read (must pass is_safe_name validation).
        db: Database session (unused).

    Returns:
        Success envelope {"status": "ok", "data": {...}} with the contents of
        the tab's status.json (typically status and message keys), or a
        failure envelope for an invalid name, when no pipeline was started or
        when the status file stays unreadable after 5 retries.
    """
    name = params.name.strip()
    if not is_safe_name(name):
        return failed("Invalid name: " + name)

    status_file = os.path.join(_profiling_folder(view_id, name), "status.json")
    if not os.path.exists(status_file):
        return failed("No profiling pipeline is started.")

    def read_status():
        """Read and decode the tab's status.json under the file lock.

        Returns:
            The decoded status dict.
        """
        with LockedFile(status_file, "r") as f:
            return json.load(f)

    for i in range(5):
        try:
            status = await run_in_threadpool(read_status)
            return success(**status)
        except Exception:
            await asyncio.sleep(0.5)

    return failed("Can not read status file.")


@router.post("/api/views/{view_id}/profiling/run")
async def run_profiling_pipeline(view_id: int, params: RunPipelineRequest, db: Session = default_db_depends):
    """Queue a profiling pipeline run for a subgraph tab.

    If a run is already active, returns flag "exist_profiling_pipeline" unless
    force is set, in which case the running pipeline is terminated first.

    Args:
        view_id: Id of the view the tab belongs to.
        params: RunPipelineRequest with code (the DSL source), name (the tab
            name, must pass is_safe_name validation), profiling_script (the
            script to run on the remote device) and force (terminate an
            already running pipeline before starting).
        db: Database session used to resolve the view's model path.

    Returns:
        Empty success envelope {"status": "ok", "data": {}} once the run is
        queued, {"status": "ok", "data": {"flag": "exist_profiling_pipeline"}}
        when a run is active and force is false, or a failure envelope for an
        invalid tab name.
    """
    code = params.code
    name = params.name.strip()
    force = params.force
    profiling_script = params.profiling_script.strip()
    if not is_safe_name(name):
        return failed("Invalid name: " + name)

    _, _, model_path = resolve_view_model(db, view_id)

    current_profiling_folder = _profiling_folder(view_id, name)
    control_signal_file = os.path.join(current_profiling_folder, "control_signal.json")
    status_file = os.path.join(current_profiling_folder, "status.json")
    if os.path.exists(status_file):
        if not force:
            try:
                with LockedFile(status_file, "r") as f:
                    status = json.load(f)
                    if status["status"] not in PROFILING_TERMINAL_STATUSES:
                        return success(flag="exist_profiling_pipeline")
            except Exception:
                pass
        else:
            def terminate_and_wait():
                """Write the terminate signal and poll (up to 5 s) for the pipeline to finish.

                Returns:
                    True when the previous run reached a terminal state.
                """
                with LockedFile(control_signal_file, "w") as f:
                    json.dump(dict(terminate_pipeline=True), f)

                for i in range(5):
                    try:
                        with LockedFile(status_file, "r") as f:
                            status = json.load(f)
                            if status.get("status") in PROFILING_TERMINAL_STATUSES:
                                return True
                    except Exception:
                        # The old worker may be mid-write; keep polling.
                        pass
                    time.sleep(1)
                return False

            if not await run_in_threadpool(terminate_and_wait):
                # Racing a still-running worker would corrupt its console/status.
                return failed("The previous profiling run is still terminating, please retry in a moment.")

    view_profiling_folder = _profiling_folder(view_id)
    profiling_outputs = os.path.join(current_profiling_folder, "outputs")
    if os.path.exists(profiling_outputs):
        shutil.rmtree(profiling_outputs)

    os.makedirs(current_profiling_folder, exist_ok=True)
    os.makedirs(profiling_outputs, exist_ok=True)
    internal_console_file = os.path.join(profiling_outputs, "console.log")

    # Until the runner spawns the worker, this uvicorn worker owns the run
    # (it sits in its in-memory queue).
    write_profiling_status(status_file, "preparing", "Startup...")

    # Reset the control file here (the worker only reads it): a Stop issued
    # before the worker spawns must not be wiped out by the worker.
    with LockedFile(control_signal_file, "w") as f:
        json.dump({}, f)

    with LockedFile(internal_console_file, "w") as f:
        # create an empty file to store console logs.
        pass

    async_pipeline_runner.commit_profiling(
        view_id=view_id,
        onnx_path=model_path,
        code=code,
        profile_name=name,
        status_file=status_file,
        view_folder=view_folder(view_id),
        current_profiling_folder=current_profiling_folder,
        view_profiling_folder=view_profiling_folder,
        profiling_script=profiling_script,
        internal_console_file=internal_console_file,
        control_signal_file=control_signal_file
    )
    return success()


@router.post("/api/views/{view_id}/profiling/terminate")
async def terminate_pipeline(view_id: int, params: ProfileNameRequest, db: Session = default_db_depends):
    """Signal the named tab's pipeline to terminate; returns the profiling files recorded so far.

    Args:
        view_id: Id of the view the tab belongs to.
        params: ProfileNameRequest with name, the tab whose pipeline should
            terminate.
        db: Database session (unused).

    Returns:
        Success envelope {"status": "ok", "data": {"profiling_files": [...]}}
        with the profiling_files list from the tab's meta.json (empty when
        none is recorded).
    """
    name = params.name.strip()
    if not is_safe_name(name):
        return failed("Invalid name: " + name)

    profiling_folder = _profiling_folder(view_id, name)
    control_file = os.path.join(profiling_folder, "control_signal.json")
    with LockedFile(control_file, "w") as f:
        json.dump(dict(terminate_pipeline=True), f)

    profiling_files = []
    meta_file = os.path.join(profiling_folder, "meta.json")
    if os.path.exists(meta_file):
        with LockedFile(meta_file, "r") as f:
            meta_data = json.load(f)

        if "profiling_files" in meta_data:
            profiling_files = meta_data["profiling_files"]

    return success(profiling_files=profiling_files)


@router.post("/api/views/{view_id}/profiling/console-log")
async def get_profiling_console_log(view_id: int, params: ConsoleLogRequest, db: Session = default_db_depends):
    """Read up to num_lines console-log lines starting at byte offset start_pos; returns lines and the new offset.

    Args:
        view_id: Id of the view the tab belongs to.
        params: ConsoleLogRequest with name (the tab name), start_pos (byte
            offset to start reading from, default 0) and num_lines (maximum
            lines to read, default 100).
        db: Database session (unused).

    Returns:
        Success envelope {"status": "ok", "data": {"current_pos": int,
        "lines": [str, ...]}} where current_pos is the byte offset to pass on
        the next call, or a failure envelope when the console log file does
        not exist.
    """
    start_pos = params.start_pos
    num_lines = params.num_lines
    name = params.name.strip()
    if not is_safe_name(name):
        return failed("Invalid name: " + name)

    internal_console_file = os.path.join(_profiling_folder(view_id, name), "outputs", "console.log")

    if not os.path.exists(internal_console_file):
        return failed(f"Can not found console log file by path: {view_id}/{name}")

    current_pos = start_pos
    lines = []

    try:
        with LockedFile(internal_console_file, "r") as f:
            f.seek(start_pos)
            for i in range(num_lines):
                line = f.readline()
                if len(line) == 0:
                    break

                lines.append(line)

            current_pos = f.tell()
    except Exception:
        traceback.print_exc()

    return success(current_pos=current_pos, lines=lines)


@router.get("/api/views/{view_id}/profiling/files/{name}/{file}")
async def get_profiling_file(view_id: int, name: str, file: str, db: Session = default_db_depends):
    """Download an output file of a profiling tab ("ONNX View" maps to the compiled model.onnx).

    Args:
        view_id: Id of the view the tab belongs to.
        name: Tab name (must pass is_safe_name validation).
        file: Output file name inside the tab's outputs folder, or the special
            value "ONNX View" for the tab's compiled model.onnx.
        db: Database session (unused).

    Returns:
        FileResponse streaming the file as "<name>_<file>" (or
        "<name>_model.onnx"), or a plain-text error response for invalid names
        (403) or a missing file (404).
    """
    if not is_safe_name(name):
        return PlainTextResponse("Invalid name: " + name, 403)

    if not is_safe_name(file):
        return PlainTextResponse("Invalid file name: " + file, 403)

    if file == "ONNX View":
        profiling_file = os.path.join(_profiling_folder(view_id, name), "model.onnx")
        file = f"{name}_model.onnx"
    else:
        profiling_file = os.path.join(_profiling_folder(view_id, name), "outputs", file)
        file = f"{name}_{file}"

    if not os.path.exists(profiling_file):
        return PlainTextResponse(f"Can not found file for view_id: {view_id}, name: {name}", 404)

    return FileResponse(profiling_file, 200, filename=file)


@router.post("/api/views/{view_id}/profiling/files/upload")
async def upload_profiling_file(view_id: int, request: Request, file: UploadFile, db: Session = default_db_depends):
    """Attach an uploaded file to a profiling tab (FileName/ProfileName headers); returns the attached file list.

    Args:
        view_id: Id of the view the tab belongs to.
        request: Incoming HTTP request carrying url-encoded FileName and
            ProfileName headers (both must pass is_safe_name validation;
            FileName defaults to the upload's filename).
        file: Multipart-form uploaded file, streamed into the tab's
            "attached" folder in 16 KiB chunks.
        db: Database session (unused).

    Returns:
        Success envelope {"status": "ok", "data": {"files": [...]}} with the
        tab's attached files ({name, size, create_time} dicts), or a failure
        envelope when the upload is missing, a name is invalid or the tab's
        profiling folder does not exist.
    """
    if file is None:
        return failed("Missing the uploaded file.")

    file_name = urlparse.unquote(request.headers.get("FileName", file.filename))
    profile_name = urlparse.unquote(request.headers.get("ProfileName", "")).strip()
    if not is_safe_name(profile_name):
        return failed("Invalid profile_name: " + profile_name)

    if not is_safe_name(file_name):
        return failed("Invalid profile_name: " + file_name)

    profiling_folder = _profiling_folder(view_id, profile_name)
    if not os.path.exists(profiling_folder):
        return failed(f"Can not found profiling by view_id: {view_id} and profile_name: {profile_name}")

    attached_folder = os.path.join(profiling_folder, "attached")
    os.makedirs(attached_folder, exist_ok=True)

    CHUNK_SIZE = 1024 * 1024
    output_file = os.path.join(attached_folder, file_name)
    async with aiofiles.open(output_file, 'wb') as f:
        while chunk := await file.read(CHUNK_SIZE):
            await f.write(chunk)

    return success(files=_list_attached_files(attached_folder))


@router.post("/api/views/{view_id}/profiling/files/remove")
async def remove_profiling_file(view_id: int, params: RemoveProfilingFileRequest, db: Session = default_db_depends):
    """Remove an attached file from a profiling tab; returns the remaining attached file list.

    Args:
        view_id: Id of the view the tab belongs to.
        params: RemoveProfilingFileRequest with profile_name (the tab) and
            file_name (the attached file to remove); both must pass
            is_safe_name validation.
        db: Database session (unused).

    Returns:
        Success envelope {"status": "ok", "data": {"files": [...]}} with the
        remaining attached files ({name, size, create_time} dicts), or a
        failure envelope when a name is invalid or the tab's profiling folder
        does not exist.
    """
    profile_name = params.profile_name.strip()
    file_name = params.file_name.strip()
    if not is_safe_name(profile_name):
        return failed("Invalid profile_name: " + profile_name)

    if not is_safe_name(file_name):
        return failed("Invalid file_name: " + file_name)

    profiling_folder = _profiling_folder(view_id, profile_name)
    if not os.path.exists(profiling_folder):
        return failed(f"Can not found profiling meta by name: {profile_name}")

    attached_folder = os.path.join(profiling_folder, "attached")
    attach_file_path = os.path.join(attached_folder, file_name)
    if os.path.exists(attach_file_path):
        os.remove(attach_file_path)

    return success(files=_list_attached_files(attached_folder))
