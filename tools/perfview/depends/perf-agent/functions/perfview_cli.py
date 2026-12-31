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

"""Thin HTTP client for a running PerfView server (v2 /api routes).

Mirrors the PerfView repository's cli/perfview/cli.py; failures raise
RuntimeError (not SystemExit) so the agent's tool error handling can catch
and report them.
"""
import hashlib
import json
import os
import sys
import traceback
from email.message import Message

import requests

# Empty when the launcher did not export PERFVIEW_SERVER - callers must
# check before building URLs.
SERVER_URL = os.getenv("PERFVIEW_SERVER", "")

EMPTY_PROFILE = {
    "layerinfo_file": None,
    "profile_file": None,
    "build_log_file": None,
    "trtperf_file": None,
    "dlsim_xlsx_file": None,
    "name": None,
}


def signature_file(file_path):
    """Compute the server-side deduplication signature of a file: md5 hex digest + zero-padded size.

    Args:
        file_path: Path of the local file to hash (read in 64 KiB chunks).

    Returns:
        The md5 hex digest concatenated with the file size zero-padded to 16
        digits.
    """
    hasher = hashlib.md5()
    file_size = 0
    with open(file_path, "rb") as f:
        while chunk := f.read(1024 * 64):
            file_size += len(chunk)
            hasher.update(chunk)

    return hasher.hexdigest() + f"{file_size:016d}"


def parse_response(response, url):
    """The server answers with {"status", "data"/"message"} on every status code.

    Args:
        response: requests.Response object to decode.
        url: Requested URL, used only in error messages.

    Returns:
        The "data" payload when the body is JSON with status "ok"; None when
        the body is not JSON or the status is not "ok" (an error is printed).
    """
    string_response = str(response.content, encoding="utf-8")
    try:
        data = json.loads(string_response)
    except ValueError:
        print(f"Failed to request {url}: HTTP {response.status_code}, {string_response[:500]}")
        return None

    if data.get("status", "failed") == "ok":
        return data["data"]

    print(f"Failed to request {url}, error: {data.get('message', 'unknown error.')}")
    return None


def _progress_chunks(chunks, title, total):
    """Pass chunks through unchanged and show transfer progress on stderr."""
    print(f"{title} ({total} bytes)", file=sys.stderr)
    if not total or not sys.stderr.isatty():
        yield from chunks
        return

    transferred = 0
    percent = -1
    try:
        for chunk in chunks:
            yield chunk
            transferred += len(chunk)
            current = min(100, transferred * 100 // total)
            if current != percent:
                percent = current
                print(f"\r  {percent:3d}%", file=sys.stderr, end="", flush=True)
    finally:
        if percent >= 0:
            print(file=sys.stderr)


def upload_file(url, local_file, headers, chunk_size=4096*100):
    """Stream local_file to url as the raw request body and return the parsed response data.

    Args:
        url: Server endpoint POSTed to with the raw file body.
        local_file: Path of the local file to upload.
        headers: Request headers (used by the server for folder, description
            and filename).
        chunk_size: Read/upload chunk size in bytes.

    Returns:
        The response's "data" payload, or None on failure (see
        parse_response).
    """
    file_size = os.path.getsize(local_file)
    name = os.path.basename(local_file)
    with open(local_file, "rb") as fhandle:
        chunks = iter(lambda: fhandle.read(chunk_size), b"")
        body = _progress_chunks(chunks, f"Uploading {name}", file_size)
        response = requests.post(url, data=body, headers=headers)
        return parse_response(response, url)


def request_info(url, data=None):
    """POST a JSON body to url; returns the response's data payload or None on failure.

    Args:
        url: Server endpoint to POST to.
        data: JSON-serializable request body, or None for an empty body.

    Returns:
        The response's "data" payload, or None on failure (see
        parse_response).
    """
    return parse_response(requests.post(url, json=data), url)


def upload_file_if_not_exist(file_uri, remote_virtual_folder="default", description="", file_name=None):
    """Ensure a file exists on the server and return its metadata dict (with file_id).

    file_uri may be an http(s) URL, a "local:<path>" path on the server, or a
    local file (deduplicated by signature before uploading). None passes
    through as {"file_id": None}.

    Args:
        file_uri: File source: http(s) URL, "local:<server path>", local file
            path, or None.
        remote_virtual_folder: Server-side virtual folder for the file.
        description: Description stored with the file on the server.
        file_name: Server-side file name for uploads; defaults to the local
            basename.

    Returns:
        The server file metadata dict (contains "file_id"), or
        {"file_id": None} when file_uri is None.

    Raises:
        RuntimeError: when the local file does not exist or a server
            request fails.
    """
    if file_uri is None:
        return dict(file_id=None)

    if file_uri.startswith("http"):
        response = request_info(f"{SERVER_URL}/api/files/import/url", dict(
            file_url=file_uri,
            folder=remote_virtual_folder,
            description=description
        ))
        if not (response is not None):
            raise RuntimeError(f"Failed to create file from url: {file_uri}")
        return response

    if file_uri.startswith("local:"):
        response = request_info(f"{SERVER_URL}/api/files/import/local-path", dict(
            path=file_uri[len("local:"):]
        ))
        if not (response is not None):
            raise RuntimeError(f"Failed to create file from local path: {file_uri}")
        return response["file"]

    if not (os.path.exists(file_uri)):

        raise RuntimeError(f"File not found: {file_uri}")
    signature = signature_file(file_uri)
    response = request_info(f"{SERVER_URL}/api/files/by-signature/{signature}")
    if not (response is not None):
        raise RuntimeError(f"Failed to send request to server: {SERVER_URL}.")
    server_file = response["file"]
    if server_file is None:
        if file_name is None:
            file_name = os.path.basename(file_uri)

        response = upload_file(f"{SERVER_URL}/api/files/upload", file_uri, dict(
            folder=remote_virtual_folder,
            description=description,
            filename=file_name
        ))
        if not (response is not None):
            raise RuntimeError(f"Failed to upload file to server: {SERVER_URL}.")
        server_file = response["file"]
    else:
        print(f"Skip to upload {file_uri} due to an existing remote file 'id={server_file['file_id']}, signature={signature}' has been found.")
    return server_file


def extract_json_from_logfile(logfile):
    """Ask the server to derive layer/profile JSON files from an uploaded build log; returns (layers, profile) metadata.

    Args:
        logfile: Server file metadata dict of the build log (needs
            "file_id").

    Returns:
        Tuple (layers, profile) of server file metadata dicts for the
        generated layer-info and profile JSON files.

    Raises:
        RuntimeError: when the server request fails.
    """
    response = request_info(f"{SERVER_URL}/api/files/profile-layers/from-logfile", dict(
        build_log_file_id=logfile["file_id"]
    ))
    if not (response is not None):
        raise RuntimeError(f"Failed to generate profile layers from logfile: {logfile}")
    return response["layers"], response["profile"]


def extract_json_from_dlsim_xlsx(dlsim_xlsx):
    """Ask the server to derive layer/profile JSON files from an uploaded DLSim xlsx; returns (layers, profile) metadata.

    Args:
        dlsim_xlsx: Server file metadata dict of the DLSim xlsx (needs
            "file_id").

    Returns:
        Tuple (layers, profile) of server file metadata dicts for the
        generated layer-info and profile JSON files.

    Raises:
        RuntimeError: when the server request fails.
    """
    response = request_info(f"{SERVER_URL}/api/files/profile-layers/from-xlsx", dict(
        dlsim_file_id=dlsim_xlsx["file_id"]
    ))
    if not (response is not None):
        raise RuntimeError(f"Failed to generate profile layers from dlsim_xlsx: {dlsim_xlsx}")
    return response["layers"], response["profile"]


def extract_json_from_trtperf(trtperf):
    """Ask the server to derive layer/profile JSON files from an uploaded trtperf csv; returns (layers, profile) metadata.

    Args:
        trtperf: Server file metadata dict of the trtperf csv (needs
            "file_id").

    Returns:
        Tuple (layers, profile) of server file metadata dicts for the
        generated layer-info and profile JSON files.

    Raises:
        RuntimeError: when the server request fails.
    """
    response = request_info(f"{SERVER_URL}/api/files/profile-layers/from-csv", dict(
        trtperf_file_id=trtperf["file_id"]
    ))
    if not (response is not None):
        raise RuntimeError(f"Failed to generate profile layers from trtperf: {trtperf}")
    return response["layers"], response["profile"]


def _file_id(file_meta):
    """Return the file_id of a file metadata dict, or None when absent.

    Args:
        file_meta: File metadata dict from the server, or None.

    Returns:
        The integer file id, or None.
    """
    return file_meta["file_id"] if file_meta else None


def _resolve_profile_files(view_name, profile, folder):
    """Upload the raw artifacts of one profile and derive layerinfo/profile JSON.

    Pre-generated layerinfo/profile JSON files WIN when provided (they carry
    the authoritative latency data); deriving from the build log, trtperf CSV
    or DLSim xlsx is the fallback for callers that only have raw artifacts.

    Args:
        view_name: View name, used in the uploaded files' descriptions.
        profile: Profile dict with layerinfo_file, profile_file,
            build_log_file, trtperf_file, dlsim_xlsx_file and name entries
            (values may be None).
        folder: Server-side virtual folder for the uploaded files.

    Returns:
        Dict with keys "layerinfo", "profile", "buildlog" and "trtperf", each
        a server file metadata dict ({"file_id": None} for absent inputs).
    """
    build_log_file = upload_file_if_not_exist(profile["build_log_file"], remote_virtual_folder=folder, description=f"build_log_file for view: {view_name}")
    trtperf_file = upload_file_if_not_exist(profile["trtperf_file"], remote_virtual_folder=folder, description=f"trtperf_file for view: {view_name}")
    dlsim_xlsx_file = upload_file_if_not_exist(profile["dlsim_xlsx_file"], remote_virtual_folder=folder, description=f"dlsim_xlsx_file for view: {view_name}")

    if profile["layerinfo_file"] is not None or profile["profile_file"] is not None:
        layerinfo_file = upload_file_if_not_exist(profile["layerinfo_file"], remote_virtual_folder=folder, description=f"layerinfo_file for view: {view_name}")
        profile_file = upload_file_if_not_exist(profile["profile_file"], remote_virtual_folder=folder, description=f"profile_file for view: {view_name}")
    elif profile["build_log_file"] is not None:
        layerinfo_file, profile_file = extract_json_from_logfile(build_log_file)
    elif profile["trtperf_file"] is not None:
        layerinfo_file, profile_file = extract_json_from_trtperf(trtperf_file)
    elif profile["dlsim_xlsx_file"] is not None:
        layerinfo_file, profile_file = extract_json_from_dlsim_xlsx(dlsim_xlsx_file)
    else:
        layerinfo_file = dict(file_id=None)
        profile_file = dict(file_id=None)

    return dict(
        layerinfo=layerinfo_file,
        profile=profile_file,
        buildlog=build_log_file,
        trtperf=trtperf_file,
    )


def _upload_view_inputs(view_name, onnx_model, profile0, profile1, remote_virtual_folder, files):
    """Upload all inputs of an onnx view and assemble the create/update payload.

    Args:
        view_name: View name, used in file descriptions and the payload.
        onnx_model: ONNX model file uri accepted by upload_file_if_not_exist.
        profile0: Main profile dict (see _resolve_profile_files).
        profile1: Compared profile dict, or None for an empty profile.
        remote_virtual_folder: Base server-side virtual folder; the model and
            profiles go into onnx_model/profile0/profile1 subfolders.
        files: Optional list of additional file uris attached to the view.

    Returns:
        Payload dict for the server's create_view/update_view endpoints with
        view_type "onnx", all uploaded file ids, both profile names, folder,
        name, ignore_cache=False and the attachment id list.
    """
    if profile1 is None:
        profile1 = dict(EMPTY_PROFILE)

    onnx_model_file = upload_file_if_not_exist(onnx_model, remote_virtual_folder=f"{remote_virtual_folder}/onnx_model", description=f"onnx_model for view: {view_name}")
    resolved0 = _resolve_profile_files(view_name, profile0, f"{remote_virtual_folder}/profile0")
    resolved1 = _resolve_profile_files(view_name, profile1, f"{remote_virtual_folder}/profile1")

    file_ids = []
    for file in files or []:
        file = upload_file_if_not_exist(file, remote_virtual_folder=remote_virtual_folder, description=f"file for view: {view_name}")
        file_ids.append(file["file_id"])

    payload = dict(
        view_type="onnx",
        model=_file_id(onnx_model_file),
        layerinfo=_file_id(resolved0["layerinfo"]),
        profile=_file_id(resolved0["profile"]),
        buildlog=_file_id(resolved0["buildlog"]),
        trtperf=_file_id(resolved0["trtperf"]),
        profile_name=profile0["name"],
        layerinfo_compared=_file_id(resolved1["layerinfo"]),
        profile_compared=_file_id(resolved1["profile"]),
        buildlog_compared=_file_id(resolved1["buildlog"]),
        trtperf_compared=_file_id(resolved1["trtperf"]),
        profile_name_compared=profile1["name"],
        folder=remote_virtual_folder,
        name=view_name,
        ignore_cache=False,
        attachments=file_ids
    )
    return payload


def create_view(view_name, onnx_model, profile0, profile1=None, remote_virtual_folder="default", description="no description", files=None):
    """Upload all inputs and create an onnx view on the server; returns the view URL.

    A kernel-match report is requested when both profiles have layer info.

    Args:
        view_name: Name of the new view.
        onnx_model: ONNX model file uri accepted by upload_file_if_not_exist.
        profile0: Main profile dict (see _resolve_profile_files).
        profile1: Compared profile dict, or None.
        remote_virtual_folder: Server-side virtual folder of the view.
        description: View description.
        files: Optional list of additional file uris attached to the view.

    Returns:
        URL of the created view ("<server>/view/<id>").

    Raises:
        RuntimeError: when an upload or the create_view request fails.
    """
    payload = _upload_view_inputs(view_name, onnx_model, profile0, profile1, remote_virtual_folder, files)
    payload["description"] = description
    payload["with_kernel_match_report"] = payload["layerinfo"] is not None and payload["layerinfo_compared"] is not None

    view = request_info(f"{SERVER_URL}/api/views/create", data=payload)
    if not (view is not None):
        raise RuntimeError(f"Failed to create view: {view_name}")
    return f"{SERVER_URL}/view/{view['view_id']}"


def update_view(view_name, onnx_model, view_id, profile0, profile1=None, remote_virtual_folder="default", description="no description", files=None):
    """Upload all inputs and update an existing onnx view; returns the view URL.

    Args:
        view_name: New name of the view.
        onnx_model: ONNX model file uri accepted by upload_file_if_not_exist.
        view_id: Id of the existing view to update.
        profile0: Main profile dict (see _resolve_profile_files).
        profile1: Compared profile dict, or None.
        remote_virtual_folder: Server-side virtual folder of the view.
        description: View description.
        files: Optional list of additional file uris attached to the view.

    Returns:
        URL of the updated view ("<server>/view/<id>").

    Raises:
        RuntimeError: when an upload or the update_view request fails.
    """
    payload = _upload_view_inputs(view_name, onnx_model, profile0, profile1, remote_virtual_folder, files)
    payload["description"] = description

    view = request_info(f"{SERVER_URL}/api/views/{view_id}/update", data=payload)
    if not (view is not None):
        raise RuntimeError(f"Failed to create view: {view_name}")
    return f"{SERVER_URL}/view/{view['view_id']}"


def create_trex(view_name, layers, profile, remote_virtual_folder="default", description="no description"):
    """Upload layers/profile files and create a trex view; returns the view URL.

    Args:
        view_name: Name of the new view.
        layers: Layer-info JSON file uri accepted by upload_file_if_not_exist.
        profile: Profile JSON file uri, or None.
        remote_virtual_folder: Server-side virtual folder of the view.
        description: View description.

    Returns:
        URL of the created view ("<server>/view/<id>").

    Raises:
        RuntimeError: when an upload or the create_view request fails.
    """
    layers_file = upload_file_if_not_exist(layers, remote_virtual_folder=remote_virtual_folder, description=f"layerinfo_file for view: {view_name}")
    profile_file = upload_file_if_not_exist(profile, remote_virtual_folder=remote_virtual_folder, description=f"profile for view: {view_name}")

    view = request_info(f"{SERVER_URL}/api/views/create", data=dict(
        view_type="trex",
        layerinfo=layers_file["file_id"],
        profile=profile_file["file_id"],
        folder=remote_virtual_folder,
        description=description,
        name=view_name
    ))
    if not (view is not None):
        raise RuntimeError(f"Failed to create view: {view_name}")
    return f"{SERVER_URL}/view/{view['view_id']}"


def upload_file_to_view(view_id, file, name, folder, desc):
    """Upload a file and attach it to a view; returns its download URL.

    Args:
        view_id: Id of the view to attach the file to.
        file: File uri accepted by upload_file_if_not_exist.
        name: Server-side file name (None keeps the local basename).
        folder: Server-side virtual folder for the file.
        desc: File description.

    Returns:
        Download URL of the uploaded file ("<server>/api/files/<file_id>/download").

    Raises:
        RuntimeError: when the upload fails.
    """
    file = upload_file_if_not_exist(file, remote_virtual_folder=folder, description=desc, file_name=name)
    request_info(f"{SERVER_URL}/api/views/{view_id}/files/attach", data=dict(
        file_id=file["file_id"],
    ))
    return f"{SERVER_URL}/api/files/{file['file_id']}/download"


def request_file(url, folder, file_prefix, title_prefix, chunk_size=4096*100):
    """Download url into folder as "<file_prefix>_<server file name>" and return success.

    The server file name is taken from the content-disposition header and
    the folder is created when missing.

    Args:
        url: Download URL.
        folder: Local destination folder.
        file_prefix: Prefix prepended to the server file name.
        title_prefix: Prefix for the progress message (e.g. "2/5").
        chunk_size: Streaming chunk size in bytes.

    Returns:
        True on success; False when the response status is not 200 or an
        exception occurs (printed).
    """
    try:
        response = requests.get(url, stream=True)
        if response.status_code != 200:
            msg = json.loads(str(response.content, encoding="utf-8"))["detail"]
            print(f"Download failed, {msg}")
            return False

        content_iter = response.iter_content(chunk_size=chunk_size)
        content_length = int(response.headers["Content-Length"])
        disposition = Message()
        disposition["Content-Disposition"] = response.headers.get("content-disposition", "")
        file_name = os.path.basename((disposition.get_filename() or "download").replace("\\", "/"))
        if file_name in ("", ".", "..") or "\x00" in file_name:
            raise ValueError("Invalid download filename")
        local_file_name = f"{file_prefix}_{file_name}"
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, local_file_name)
        with open(path, "wb") as file:
            for chunk in _progress_chunks(content_iter, f"{title_prefix} {file_name}", content_length):
                file.write(chunk)

        return True
    except Exception:
        traceback.print_exc()
    return False


def _download_subfolder(root, name):
    """Resolve a server-provided folder beneath the chosen local root."""
    if not isinstance(name, str) or "\x00" in name:
        raise ValueError("Invalid folder name")
    name = name.replace("\\", "/")
    root = os.path.realpath(root)
    destination = os.path.realpath(os.path.join(root, name))
    if os.path.isabs(name) or os.path.commonpath([root, destination]) != root:
        raise ValueError(f"Folder escapes the download directory: {name}")
    return destination


def download_views(view_id: int, folder: str, download_attachment: bool, download_meta_data: bool, local: str):
    """Download the model, profile files and optionally metadata/attachments of the selected onnx views into local.

    Lists up to 100 views by id or folder, skips non-onnx view types, and
    saves each view's files under "<local>/<virtual_folder>" with
    zero-padded view-id prefixes; profile files go into per-profile-name
    subfolders.

    Args:
        view_id: Id of a single view to download, or None to select by
            folder.
        folder: Server-side virtual folder to download, used when view_id is
            None.
        download_attachment: Whether to also download the views' attachments.
        download_meta_data: Whether to write each view's metadata as
            "<id>_metadata.json".
        local: Local root directory for the downloads.

    Raises:
        RuntimeError: when listing the views fails.
    """
    resp = request_info(f"{SERVER_URL}/api/views/download-list", data=dict(
        view_id=view_id,
        folder=folder,
        limit=100
    ))
    if not (resp is not None):
        raise RuntimeError("Failed to list views for download.")
    views = resp["views"]
    total_views = len(views)
    for index_view, view in enumerate(views):
        idd = view["idd"]
        view_type = view["view_type"]
        if view_type not in ["onnx", "onnx_with_kernel_match"]:
            print(f"Skip view {idd} due to the type {view_type} is unsupported.")
            continue

        meta_data = view["meta_data"]
        virtual_folder = view.get("virtual_folder", "download_files")
        onnx_model = meta_data.get("model")
        profile_name = meta_data.get("profile_name") or "major"
        profile_name_compared = meta_data.get("profile_name_compared") or "compared"
        attachments = [file["file_id"] for file in meta_data.get("attachments", [])]

        # Validate every destination before writing any file for this view.
        try:
            dst_root = _download_subfolder(local, virtual_folder)
            profile_dirs = {
                name: _download_subfolder(dst_root, name)
                for name in (profile_name, profile_name_compared)
            }
        except ValueError as error:
            raise RuntimeError(f"Invalid download folder for view {idd}: {error}") from error
        os.makedirs(dst_root, exist_ok=True)

        print(f"Download view {idd} to folder: {dst_root}")
        progress_title_prefix = f"{index_view + 1}/{total_views}"

        if download_meta_data:
            meta_data_file = os.path.join(dst_root, f"{idd:012d}_metadata.json")
            with open(meta_data_file, "w") as f:
                json.dump(meta_data, f)

        request_file(f"{SERVER_URL}/api/files/{onnx_model}/download", dst_root, f"{idd:012d}_model", title_prefix=progress_title_prefix)
        for local_profile_name, keys in [
            (profile_name, ["layerinfo", "profile", "buildlog", "trtperf"]),
            (profile_name_compared, ["layerinfo_compared", "profile_compared", "buildlog_compared", "trtperf_compared"]),
        ]:
            for key in keys:
                file_id = meta_data.get(key)
                if file_id is not None:
                    request_file(f"{SERVER_URL}/api/files/{file_id}/download", profile_dirs[local_profile_name], f"{idd:012d}_{key}", title_prefix=progress_title_prefix)

        if download_attachment:
            for file_id in attachments:
                request_file(f"{SERVER_URL}/api/files/{file_id}/download", dst_root, f"{idd:012d}_attachment", title_prefix=progress_title_prefix)
        elif len(attachments) > 0:
            print(f"Skip {len(attachments)} attachments from view {idd}, if it is not expected for you, please use --attachment option.")
