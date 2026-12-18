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

"""File management: uploads, imports from external sources and downloads."""
import hashlib
import json
import os
import re
import traceback
from tempfile import NamedTemporaryFile
from urllib import parse as urlparse

import aiofiles
from fastapi import APIRouter, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api_models import (
    CreateFileFromLocalPathRequest,
    CreateFileFromSshRequest,
    CreateFileFromUrlRequest,
    GenerateFromLogfileRequest,
)
from app.core.common import failed, format_date, success
from app.core.config import REFERENCE_DATA_ROOT, TEMP_DIR
from app.core.fileio import (
    LockedFile,
    download_file_from_ssh,
    extract_file_name_by_ssh,
    extract_file_name_by_url,
    make_signature,
    signature_file,
)
from app.parsers.trt_build_log import parse_layer_info_and_performance_and_model
from app.services.storage import (
    create_file_from_url_implement,
    get_file_instance,
    register_file,
    uploaded_file_meta,
)
from db import dao
from db.session import default_db_depends

router = APIRouter(tags=["files"])


def _reference_real_path(path):
    """Resolve a path against REFERENCE_DATA_ROOT, following every symlink.

    The only server-side files PerfView may link into its storage are the
    ones under the reference data root; resolving symlinks first means a
    link inside the root that points elsewhere is rejected as well.

    Args:
        path: A path relative to REFERENCE_DATA_ROOT, or an absolute path.

    Returns:
        The real (symlink-free) absolute path when it lies inside the
        reference data root, otherwise None.
    """
    reference_root = os.path.realpath(REFERENCE_DATA_ROOT)
    real_path = os.path.realpath(os.path.join(reference_root, path))
    if os.path.commonpath([reference_root, real_path]) != reference_root:
        return None
    return real_path


def _upload_headers(request: Request, default_name):
    """Read the url-encoded file_name/folder/description request headers; returns (file_name, folder, description).

    Args:
        request: Incoming HTTP request carrying the optional headers.
        default_name: Fallback file name used when the file_name header is
            absent.

    Returns:
        Tuple (file_name, folder, description) of unquoted strings; folder
        defaults to "default" and description to "".
    """
    file_name = urlparse.unquote(request.headers.get("file_name", default_name))
    folder = urlparse.unquote(request.headers.get("folder", "default"))
    description = urlparse.unquote(request.headers.get("description", ""))
    return file_name, folder, description


@router.post("/api/files/import/local-path")
async def create_file_from_local_path(request: Request, params: CreateFileFromLocalPathRequest, db: Session = default_db_depends):
    """Register a file under REFERENCE_DATA_ROOT (by relative path) as a stored file via symlink; returns its metadata.

    Args:
        request: Incoming HTTP request; optional file_name/folder/description
            headers override the defaults.
        params: CreateFileFromLocalPathRequest whose path is relative to
            REFERENCE_DATA_ROOT and must not contain "..".
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"file": {...}}} where file
        holds file_id, file_name, size_bytes, create_time, update_time,
        virtual_folder and description, or a failure envelope when the path is
        invalid or the local file does not exist.
    """
    path = params.path
    # Guard against escaping REFERENCE_DATA_ROOT: reject "..", and reject
    # absolute inputs (os.path.join(root, "/etc/passwd") == "/etc/passwd").
    if path.find("..") != -1 or os.path.isabs(path):
        return failed(f"Invalid local_path: {path}")

    abs_local_path = _reference_real_path(path)
    if abs_local_path is None:
        return failed(f"Invalid local_path: {path}")
    if not os.path.isfile(abs_local_path):
        return failed(f"Not found the local file: {abs_local_path}")

    file_name, folder, description = _upload_headers(request, os.path.basename(abs_local_path))
    # Hashing a multi-GB model is blocking; keep it off the event loop.
    signature = await run_in_threadpool(signature_file, abs_local_path)
    instance = register_file(
        db, abs_local_path,
        name=file_name, folder=folder, description=description,
        signature=signature,
        size_bytes=os.path.getsize(abs_local_path),
        link=True,
    )
    db.commit()
    return success(file=uploaded_file_meta(instance))


@router.post("/api/files/upload/multipart")
async def create_file_by_upload(request: Request, file: UploadFile, db: Session = default_db_depends):
    """Store a multipart-uploaded file (name/folder/description from headers); returns its metadata.

    The upload is streamed to a temp file in 16 KiB chunks while md5-hashing,
    then registered under its md5+size signature.

    Args:
        request: Incoming HTTP request; optional file_name/folder/description
            headers override the defaults.
        file: Multipart-form uploaded file.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"file": {...}}} where file
        holds file_id, file_name, size_bytes, create_time, update_time,
        virtual_folder and description, or a failure envelope when the upload
        is missing.
    """
    if file is None:
        return failed("Missing the uploaded file.")

    total_file_size = 0
    CHUNK_SIZE = 1024 * 1024
    hasher = hashlib.md5()
    with NamedTemporaryFile(delete=False, dir=TEMP_DIR) as tf:
        async with aiofiles.open(tf.name, 'wb') as f:
            while chunk := await file.read(CHUNK_SIZE):
                total_file_size += len(chunk)
                hasher.update(chunk)
                await f.write(chunk)

    file_name, folder, description = _upload_headers(request, file.filename)
    instance = register_file(
        db, tf.name,
        name=file_name, folder=folder, description=description,
        signature=make_signature(hasher.hexdigest(), total_file_size),
        size_bytes=total_file_size,
    )
    db.commit()
    return success(file=uploaded_file_meta(instance))


@router.post("/api/files/upload")
async def create_file_by_upload_directio(request: Request, db: Session = default_db_depends):
    """Store a file streamed as the raw request body (metadata from filename/folder/description headers).

    Args:
        request: Incoming HTTP request whose raw body is the file content;
            url-encoded filename/folder/description headers provide the
            metadata (defaults: "", "default", "").
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"file": {...}}} where file
        holds file_id, file_name, size_bytes, create_time, update_time,
        virtual_folder and description.
    """
    total_file_size = 0
    hasher = hashlib.md5()
    with NamedTemporaryFile(delete=False, dir=TEMP_DIR) as tf:
        async with aiofiles.open(tf.name, 'wb') as f:
            async for chunk in request.stream():
                total_file_size += len(chunk)
                hasher.update(chunk)
                await f.write(chunk)

    file_name = urlparse.unquote(request.headers.get("filename", ""))
    folder = urlparse.unquote(request.headers.get("folder", "default"))
    description = urlparse.unquote(request.headers.get("description", ""))
    instance = register_file(
        db, tf.name,
        name=file_name, folder=folder, description=description,
        signature=make_signature(hasher.hexdigest(), total_file_size),
        size_bytes=total_file_size,
    )
    db.commit()
    return success(file=uploaded_file_meta(instance))


@router.post("/api/files/by-signature/{signature}")
async def find_file_by_signature(signature: str, db: Session = default_db_depends):
    """Look up a stored file by its md5+size signature; data.file is null when not found.

    Args:
        signature: File signature string (md5 hex digest combined with the
            size in bytes) to search for.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"file": {...}|null}}; when
        found, file holds file_id, file_name, size_bytes, create_time,
        update_time, virtual_folder and description.
    """
    file = dao.find_file_by_signature(db, signature)
    if file is None:
        return success(file=None)

    return success(file=uploaded_file_meta(file))


@router.post("/api/files/import/url")
async def create_file_from_url(params: CreateFileFromUrlRequest, db: Session = default_db_depends):
    """Download file_url and register it as a stored file; returns file_id and file_name.

    Args:
        params: CreateFileFromUrlRequest with file_url, optional file_name
            (derived from the URL when omitted), folder (default "default")
            and optional description (defaults to "From URL: <file_url>").
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"file_id": int,
        "file_name": str}} for the stored file.
    """
    description = params.description if params.description is not None else f"From URL: {params.file_url}"
    created = await create_file_from_url_implement(params.file_url, params.file_name, params.folder, description, db)
    return success(**created)


@router.post("/api/files/import/ssh")
async def create_file_from_ssh(params: CreateFileFromSshRequest, db: Session = default_db_depends):
    """Copy a remote file via scp (password auth) and store it; returns file_id and file_name.

    Args:
        params: CreateFileFromSshRequest with ip, path (remote "user@host:path"
            style ssh path), password, optional file_name (derived from the
            ssh path when omitted), folder (default "default") and optional
            description (defaults to "From SSH: <path>").
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"file_id": int,
        "file_name": str}}, or a failure envelope when the download fails.
    """
    ip = params.ip
    sshpath = params.path
    password = params.password
    file_name = params.file_name
    if file_name is None or file_name == "":
        file_name = extract_file_name_by_ssh(sshpath)

    folder = params.folder
    description = params.description if params.description is not None else f"From SSH: {sshpath}"

    with NamedTemporaryFile(delete=False, dir=TEMP_DIR) as tf:
        signature = await run_in_threadpool(download_file_from_ssh, sshpath, ip, password, tf.name)
        if signature is None:
            return failed(f"Download failed from SSH: {sshpath}")

    instance = register_file(
        db, tf.name,
        name=file_name, folder=folder, description=description,
        signature=signature[0], size_bytes=signature[1],
    )
    db.commit()
    return success(file_id=instance.id, file_name=file_name)


@router.get("/api/files/{file_id}/download")
def download(file_id: int, db: Session = default_db_depends):
    """Download a stored file's content, using its original name as the attachment filename.

    Args:
        file_id: Id of the stored file to download.
        db: Database session.

    Returns:
        FileResponse streaming the file content with its stored name as the
        download filename, or an HTML 404 response when the file is unknown.
    """
    file = get_file_instance(db, file_id)
    if file is None:
        return HTMLResponse(f"Unknown file: {file_id}", 404)

    path, instance = file
    return FileResponse(path, 200, filename=instance.name)


@router.post("/api/files/{file_id}/info")
async def get_info_from_file_id(file_id: int, db: Session = default_db_depends):
    """Return the metadata (name, folder, description, size, times) of a stored file.

    Args:
        file_id: Id of the stored file.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {...}} with file_name,
        file_id, description, virtual_folder, create_time, update_time
        (formatted date strings) and size_bytes, or a failure envelope when
        the file is unknown.
    """
    file = get_file_instance(db, file_id)
    if file is None:
        return failed(f"Unknown file: {file_id}")

    path, instance = file
    return success(file_name=instance.name, file_id=instance.id, description=instance.description, virtual_folder=instance.virtual_folder, create_time=format_date(instance.create_time), update_time=format_date(instance.update_time), size_bytes=instance.size_bytes)


@router.get("/api/files/{file_id}/logfile/{type}")
async def get_logfile_data(file_id: int, type: str, db: Session = default_db_depends):
    """Extract data from a stored log file; type "command" returns the trtexec command line found in it.

    Args:
        file_id: Id of the stored log file.
        type: Extraction type; only "command" is supported, which extracts the
            command line from the first "&&&& PASSED"/"&&&& RUNNING" marker.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"cmd": str}} with the
        extracted command line, or a failure envelope when the file or the
        command marker cannot be found, or the type is unknown.
    """
    logfile = get_file_instance(db, file_id)
    if logfile is None:
        return failed(f"Can not found the logfile: {file_id}")

    logfile_path, logfile_instance = logfile
    if not os.path.exists(logfile_path):
        return failed(f"Can not found the file: {file_id}")

    with LockedFile(logfile_path, "r") as f:
        content = f.read()

    if type == "command":
        cmds = re.findall("&&&& PASSED (.*)|&&&& RUNNING (.*)", content)
        if len(cmds) == 0:
            return failed(f"Can not found the command in file: {file_id}")

        cmd = cmds[0]
        cmd = cmd[0] if cmd[0] != "" else cmd[1]
        p = cmd.find("# ")
        if p != -1:
            cmd = cmd[p+2:]
        return success(cmd=cmd)
    return failed(f"Unknown type: {type}")


def _register_parsed_profile_outputs(db: Session, source_instance, layers, profile):
    """Store parsed layer/profile JSON derived from a source file.

    Each non-None payload is written to a temp JSON file and registered as a
    stored file named "<source base>.<layers|profile>.json" in the source
    file's virtual folder.

    Args:
        db: Database session.
        source_instance: File ORM row of the source file the data was parsed
            from (provides the base name, folder and description).
        layers: Parsed layer-info data, or None to skip.
        profile: Parsed profile (performance) data, or None to skip.

    Returns:
        The response payload {"layers": meta|None, "profile": meta|None},
        where meta is the uploaded-file metadata dict (file_id, file_name,
        size_bytes, create_time, update_time, virtual_folder, description).
    """
    base_name = os.path.splitext(source_instance.name)[0]
    output = {"layers": None, "profile": None}
    for key, data in (("layers", layers), ("profile", profile)):
        if data is None:
            continue

        with NamedTemporaryFile(delete=False, dir=TEMP_DIR) as data_file:
            with LockedFile(data_file.name, "w") as f:
                json.dump(data, f, indent=4)

        instance = register_file(
            db, data_file.name,
            name=f"{base_name}.{key}.json",
            folder=source_instance.virtual_folder,
            description=source_instance.description,
            signature=signature_file(data_file.name),
            size_bytes=os.path.getsize(data_file.name),
        )
        output[key] = uploaded_file_meta(instance)
    return output


@router.post("/api/files/profile-layers/from-logfile")
async def generate_profile_layers_from_logfile(params: GenerateFromLogfileRequest, db: Session = default_db_depends):
    """Parse a stored TensorRT build log into layers/profile JSON files (and link the ONNX model when found).

    Returns the metadata of the generated files under data.layers,
    data.profile and optionally data.onnx. When the log names a model path
    that does not exist on this server (e.g. a path on the profiling board),
    the model is not linked and the path is reported in data.onnx_missing.

    Args:
        params: GenerateFromLogfileRequest with build_log_file_id, the id of
            the stored build log.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"layers": meta|null,
        "profile": meta|null, "onnx": meta, "onnx_missing": str}} (onnx only
        when the log names an existing model path, onnx_missing only when the
        named path does not exist), where meta is the uploaded-file metadata dict;
        or a failure envelope when the log file is missing, parsing fails or
        the referenced ONNX model is not a regular file under the reference
        data root (the same rule as /api/files/import/local-path).
    """
    build_log_file = get_file_instance(db, params.build_log_file_id)
    if build_log_file is None:
        return failed("Failed to read file: build_log_file_id")

    build_log_path, build_log_instance = build_log_file
    try:
        layers, profile, onnx_path = await run_in_threadpool(
            parse_layer_info_and_performance_and_model, build_log_path)
    except Exception as e:
        traceback.print_exc()
        return failed("Failed to parse the build log file: " + str(e))

    onnx_missing = None
    if onnx_path is not None and not os.path.exists(onnx_path):
        # Typically a path on the profiling board: nothing to link, but tell
        # the client so the user knows to set the model manually.
        onnx_missing, onnx_path = onnx_path, None

    if onnx_path is not None:
        # The log names a path on this server: link it only under the same
        # rule as import/local-path (a regular file inside the reference data
        # root), or any readable server file would become downloadable.
        model_path = _reference_real_path(onnx_path)
        if model_path is None or not os.path.isfile(model_path):
            return failed("The ONNX model named by the build log is not a file under the reference data root: "
                          + onnx_path)
        onnx_path = model_path

    output = await run_in_threadpool(_register_parsed_profile_outputs, db, build_log_instance, layers, profile)
    if onnx_missing is not None:
        output["onnx_missing"] = onnx_missing

    if onnx_path is not None:
        base_name = os.path.splitext(build_log_instance.name)[0]
        # Hashing a multi-GB model is blocking; keep it off the event loop.
        signature = await run_in_threadpool(signature_file, onnx_path)
        instance = register_file(
            db, onnx_path,
            name=base_name + ".onnx",
            folder=build_log_instance.virtual_folder,
            description=build_log_instance.description,
            signature=signature,
            size_bytes=os.path.getsize(onnx_path),
            link=True,
        )
        output["onnx"] = uploaded_file_meta(instance)
    db.commit()
    return success(**output)
