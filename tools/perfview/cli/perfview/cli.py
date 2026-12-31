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

"""Thin HTTP client for a running PerfView server."""
import hashlib
import json
import os
import sys
import traceback
from email.message import Message

import requests

from perfview import console

#: Persistent CLI configuration (currently just the server URL).
CONFIG_DIR = os.path.expanduser("~/.perfview")
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")


def load_config():
    """Read ~/.perfview/config.json.

    Returns:
        The parsed configuration dict; {} when the file is absent or invalid.
    """
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            config = json.load(f)
        return config if isinstance(config, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(config):
    """Write the configuration dict to ~/.perfview/config.json.

    Args:
        config: The full configuration dict to store.

    Returns:
        None.
    """
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)


def resolve_server():
    """Resolve the target server: environment first, then the stored config.

    Returns:
        Tuple (url, source): the server URL (may be "") and where it came
        from ("environment", "config" or "unset").
    """
    env = os.getenv("PERFVIEW_SERVER", "").strip()
    if env != "":
        return env.rstrip("/"), "environment"
    stored = str(load_config().get("server", "") or "").strip()
    if stored != "":
        return stored.rstrip("/"), "config"
    return "", "unset"


# The target PerfView server. There is deliberately NO built-in default:
# PERFVIEW_SERVER wins when set, otherwise ~/.perfview/config.json; when
# neither is configured, require_server() asks once and the answer is stored
# by preflight_server() after the first successful identity check.
SERVER_URL, SERVER_SOURCE = resolve_server()


def _persist_server(url):
    """Store the server URL in ~/.perfview/config.json for later runs.

    A failure to write (read-only home, permissions) is reported as a
    warning and the run continues: the URL still works for this invocation.

    Args:
        url: The verified server URL to store.

    Returns:
        None.
    """
    config = load_config()
    config["server"] = url
    try:
        save_config(config)
    except OSError as e:
        console.warn(f"Could not save {CONFIG_FILE} ({e.__class__.__name__}) - set PERFVIEW_SERVER to avoid the prompt.")
        return
    console.success(f"Saved to {CONFIG_FILE} - the PERFVIEW_SERVER environment variable overrides it.")


def preflight_server():
    """Verify the configured server is reachable AND really is PerfView.

    Calls GET /api/server/info before any real work: a connection problem
    produces a friendly diagnosis instead of a raw traceback, and a server
    that answers but is not PerfView (someone else's service on that port,
    or a PerfView too old to have the endpoint) is reported clearly. A URL
    that was just typed at the first-use prompt is persisted to
    ~/.perfview/config.json only after this check passes, so a mistyped
    address is never stored.

    Returns:
        The server's version string.

    Raises:
        SystemExit: when the server is unreachable or fails the identity
            check.
    """
    global SERVER_SOURCE
    url = f"{SERVER_URL}/api/server/info"
    try:
        response = requests.get(url, timeout=8)
    except requests.RequestException as e:
        console.error(f"Cannot reach {SERVER_URL} ({e.__class__.__name__}).")
        console.info("Check the address and port, that the PerfView server is running,")
        console.info("and your network/VPN. Update the address by re-exporting")
        console.info(f"PERFVIEW_SERVER or editing {CONFIG_FILE}.")
        raise SystemExit(2)
    identity = {}
    try:
        # Anything may be listening on that port: the body can be valid JSON
        # without being the expected {"status": ..., "data": {...}} envelope,
        # so never call .get on an unchecked shape.
        envelope = response.json()
        if isinstance(envelope, dict) and envelope.get("status") == "ok":
            data = envelope.get("data")
            identity = data if isinstance(data, dict) else {}
    except ValueError:
        pass
    if identity.get("name") != "PerfView":
        console.error(f"{SERVER_URL} answered, but it does not identify as a PerfView server.")
        console.info("The address may point at a different service, or at a PerfView older")
        console.info("than v2.0.0 (no /api/server/info). Double-check the URL and port.")
        raise SystemExit(2)
    console.success(f"Connected · PerfView v{identity.get('version', '?')}")
    if SERVER_SOURCE == "prompt":
        _persist_server(SERVER_URL)
        SERVER_SOURCE = "config"
    return identity.get("version", "?")


def _post(url, **kwargs):
    """requests.post with transport failures turned into friendly errors.

    Args:
        url: The URL to POST to.
        **kwargs: Forwarded to requests.post.

    Returns:
        The requests.Response.

    Raises:
        SystemExit: on connection errors/timeouts, after printing a hint.
    """
    try:
        # Bounded connect, unbounded read: a black-holed connection fails
        # fast, while long server-side work (view builds) is never cut off.
        kwargs.setdefault("timeout", (8, None))
        return requests.post(url, **kwargs)
    except requests.RequestException as e:
        console.error(f"Lost the connection to {SERVER_URL} ({e.__class__.__name__}).")
        console.info("The server may have restarted or the network dropped - retry the command.")
        raise SystemExit(2)


def require_server():
    """Ensure a server is configured, asking interactively on first use.

    When neither PERFVIEW_SERVER nor the stored config provides a URL, the
    user is prompted once; the answer is normalized (http:// is assumed when
    no scheme is given) and used for this run. preflight_server() persists
    it to ~/.perfview/config.json once the server passes the identity check,
    so a mistyped address is never stored. The PERFVIEW_SERVER environment
    variable always overrides the stored value. Without an interactive stdin
    (pipes, cron, CI) no prompt is shown - piped data must never be consumed
    as a server URL - and the run aborts with a configuration hint instead.

    Returns:
        None. SERVER_URL is guaranteed to be non-empty afterwards.

    Raises:
        SystemExit: when no server is configured and stdin is not
            interactive or no URL is entered.
    """
    global SERVER_URL, SERVER_SOURCE
    if SERVER_URL.strip() != "":
        return
    if not sys.stdin.isatty():
        console.error("No PerfView server is configured and stdin is not interactive.")
        console.info(f"Set the PERFVIEW_SERVER environment variable or write {CONFIG_FILE}.")
        raise SystemExit(2)
    console.missing_server_hint()
    try:
        answer = input("    Server URL (e.g. http://10.0.0.1:19220): ").strip()
    except (EOFError, KeyboardInterrupt):
        answer = ""
        print()
    if answer == "":
        console.error("No server given - aborting.")
        raise SystemExit(2)
    if not (answer.startswith("http://") or answer.startswith("https://")):
        answer = "http://" + answer
    SERVER_URL, SERVER_SOURCE = answer.rstrip("/"), "prompt"

EMPTY_PROFILE = {
    "layerinfo_file": None,
    "profile_file": None,
    "build_log_file": None,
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
    # errors="replace": a non-UTF-8 body (proxy error page) must fall through
    # to the printed failure below, not raise an uncaught UnicodeDecodeError.
    string_response = str(response.content, encoding="utf-8", errors="replace")
    try:
        data = json.loads(string_response)
    except ValueError:
        console.error(f"Failed to request {url}: HTTP {response.status_code}, {string_response[:500]}")
        return None

    if data.get("status", "failed") == "ok":
        return data["data"]

    console.error(f"Failed to request {url}, error: {data.get('message', 'unknown error.')}")
    return None


def upload_file(url, local_file, headers, chunk_size=4096*100):
    """Stream local_file to url as the raw request body with a progress bar; returns the parsed response data.

    The progress bar is always closed, even when the connection drops
    mid-upload and _post exits after printing its friendly error.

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
        bar = console.progress_bar(f"Uploading {name}", file_size)

        def streaming_file():
            """Yield file chunks while advancing the enclosing progress bar.

            Returns:
                Generator yielding bytes chunks of at most chunk_size read
                from the enclosing file handle until EOF.
            """
            while True:
                chunk = fhandle.read(chunk_size)
                bar.update(len(chunk))
                if len(chunk) == 0:
                    break
                yield chunk

        try:
            response = _post(url, data=streaming_file(), headers=headers)
        finally:
            bar.close()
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
    return parse_response(_post(url, json=data), url)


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
        SystemExit: when the local file does not exist or a server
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
            raise SystemExit(f"Failed to create file from url: {file_uri}")
        return response

    if file_uri.startswith("local:"):
        response = request_info(f"{SERVER_URL}/api/files/import/local-path", dict(
            path=file_uri[len("local:"):]
        ))
        if not (response is not None):
            raise SystemExit(f"Failed to create file from local path: {file_uri}")
        return response["file"]

    if not (os.path.exists(file_uri)):

        raise SystemExit(f"File not found: {file_uri}")
    signature = signature_file(file_uri)
    response = request_info(f"{SERVER_URL}/api/files/by-signature/{signature}")
    if not (response is not None):
        raise SystemExit(f"Failed to send request to server: {SERVER_URL}.")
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
            raise SystemExit(f"Failed to upload file to server: {SERVER_URL}.")
        server_file = response["file"]
    else:
        console.info(f"Reusing the already-uploaded copy of {os.path.basename(str(file_uri))} (file id {server_file['file_id']}).")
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
        SystemExit: when the server request fails.
    """
    response = request_info(f"{SERVER_URL}/api/files/profile-layers/from-logfile", dict(
        build_log_file_id=logfile["file_id"]
    ))
    if not (response is not None):
        raise SystemExit(f"Failed to generate profile layers from logfile: {logfile}")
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
    the authoritative latency data); deriving from the build log is the
    fallback for callers that only have raw artifacts.

    Args:
        view_name: View name, used in the uploaded files' descriptions.
        profile: Profile dict with layerinfo_file, profile_file,
            build_log_file and name entries (values may be None).
        folder: Server-side virtual folder for the uploaded files.

    Returns:
        Dict with keys "layerinfo", "profile" and "buildlog", each
        a server file metadata dict ({"file_id": None} for absent inputs).
    """
    build_log_file = upload_file_if_not_exist(profile["build_log_file"], remote_virtual_folder=folder, description=f"build_log_file for view: {view_name}")

    if profile["layerinfo_file"] is not None or profile["profile_file"] is not None:
        layerinfo_file = upload_file_if_not_exist(profile["layerinfo_file"], remote_virtual_folder=folder, description=f"layerinfo_file for view: {view_name}")
        profile_file = upload_file_if_not_exist(profile["profile_file"], remote_virtual_folder=folder, description=f"profile_file for view: {view_name}")
    elif profile["build_log_file"] is not None:
        layerinfo_file, profile_file = extract_json_from_logfile(build_log_file)
    else:
        layerinfo_file = dict(file_id=None)
        profile_file = dict(file_id=None)

    return dict(
        layerinfo=layerinfo_file,
        profile=profile_file,
        buildlog=build_log_file,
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
        profile_name=profile0["name"],
        layerinfo_compared=_file_id(resolved1["layerinfo"]),
        profile_compared=_file_id(resolved1["profile"]),
        buildlog_compared=_file_id(resolved1["buildlog"]),
        profile_name_compared=profile1["name"],
        folder=remote_virtual_folder,
        name=view_name,
        ignore_cache=False,
        attachments=file_ids
    )
    return payload


def create_view(view_name, onnx_model, profile0, profile1=None, remote_virtual_folder="default", description="no description", files=None):
    """Upload all inputs and create an onnx view on the server; returns the view URL.

    A kernel-match report is requested only when both profiles provide both
    the layer-info and the profile JSON (the server rejects partial inputs);
    a warning explains the skip when only the layer infos are present.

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
        SystemExit: when an upload or the create_view request fails.
    """
    payload = _upload_view_inputs(view_name, onnx_model, profile0, profile1, remote_virtual_folder, files)
    payload["description"] = description
    # The server requires ALL FOUR profile files for a kernel match report;
    # requesting one with only the layer infos would be rejected with a 400.
    payload["with_kernel_match_report"] = all(
        payload[key] is not None
        for key in ("layerinfo", "profile", "layerinfo_compared", "profile_compared"))
    if not payload["with_kernel_match_report"] and (
            payload["layerinfo"] is not None and payload["layerinfo_compared"] is not None):
        # Don't downgrade silently: two layer infos used to imply the report.
        console.warn("Kernel match report skipped: it also needs the profile JSON of both profiles (--profile / --profile2).")

    view = request_info(f"{SERVER_URL}/api/views/create", data=payload)
    if not (view is not None):
        raise SystemExit(f"Failed to create view: {view_name}")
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
        SystemExit: when an upload or the update_view request fails.
    """
    payload = _upload_view_inputs(view_name, onnx_model, profile0, profile1, remote_virtual_folder, files)
    payload["description"] = description

    view = request_info(f"{SERVER_URL}/api/views/{view_id}/update", data=payload)
    if not (view is not None):
        raise SystemExit(f"Failed to update view {view_id}: {view_name}")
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
        SystemExit: when an upload or the create_view request fails.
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
        raise SystemExit(f"Failed to create view: {view_name}")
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
        SystemExit: when the upload fails.
    """
    file = upload_file_if_not_exist(file, remote_virtual_folder=folder, description=desc, file_name=name)
    attached = request_info(f"{SERVER_URL}/api/views/{view_id}/files/attach", data=dict(
        file_id=file["file_id"],
    ))
    if attached is None:
        raise SystemExit(f"Failed to attach file {file['file_id']} to view {view_id}.")
    return f"{SERVER_URL}/api/files/{file['file_id']}/download"


def request_file(url, folder, file_prefix, title_prefix, chunk_size=4096*100):
    """Download url into folder as "<file_prefix>_<server file name>" with a progress bar; returns success.

    The server file name is taken from the content-disposition header and
    the folder is created when missing. Connection problems are reported as
    a friendly one-line error (like uploads), not a traceback, and the
    progress bar is always closed.

    Args:
        url: Download URL.
        folder: Local destination folder.
        file_prefix: Prefix prepended to the server file name.
        title_prefix: Prefix for the progress bar title (e.g. "2/5").
        chunk_size: Streaming chunk size in bytes.

    Returns:
        True on success; False when the response status is not 200 or an
        exception occurs (printed).
    """
    try:
        response = requests.get(url, stream=True)
        if response.status_code != 200:
            body = response.text
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = None
            # The body may be any shape (envelope, FastAPI detail, HTML).
            msg = (parsed.get("message") or parsed.get("detail")) if isinstance(parsed, dict) else None
            console.error(f"Download failed (HTTP {response.status_code}): {msg or body[:300]}")
            return False

        content_iter = response.iter_content(chunk_size=chunk_size)
        content_length = int(response.headers["Content-Length"])
        disposition = Message()
        disposition["Content-Disposition"] = response.headers.get("content-disposition", "")
        file_name = disposition.get_filename() or "download"
        # FileResponse uses RFC 2231 filename* for non-ASCII names. Treat
        # either form as a filename, never a server-selected local path.
        file_name = os.path.basename(file_name.replace("\\", "/"))
        if file_name in ("", ".", "..") or "\x00" in file_name:
            raise ValueError("Invalid download filename")
        local_file_name = f"{file_prefix}_{file_name}"
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, local_file_name)
        progress = console.progress_bar(f"{title_prefix} {file_name}", content_length)

        try:
            with open(path, "wb") as file:
                for chunk in content_iter:
                    file.write(chunk)
                    progress.update(len(chunk))
        finally:
            progress.close()

        return True
    except requests.RequestException as e:
        console.error(f"Download failed: lost the connection to {SERVER_URL} ({e.__class__.__name__}).")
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

    Returns:
        The number of files whose download failed (0 = everything
        succeeded); failed files are reported by request_file as they occur
        and the remaining files are still attempted.

    Raises:
        SystemExit: when listing the views fails.
    """
    resp = request_info(f"{SERVER_URL}/api/views/download-list", data=dict(
        view_id=view_id,
        folder=folder,
        limit=100
    ))
    if not (resp is not None):
        raise SystemExit("Failed to list views for download.")
    views = resp["views"]
    total_views = len(views)
    failed_files = 0
    for index_view, view in enumerate(views):
        idd = view["idd"]
        view_type = view["view_type"]
        if view_type not in ["onnx", "onnx_with_kernel_match"]:
            console.warn(f"Skipping view {idd}: unsupported view type '{view_type}'.")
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
            raise SystemExit(f"Invalid download folder for view {idd}: {error}") from error
        os.makedirs(dst_root, exist_ok=True)

        console.step(f"Downloading view {idd} into {dst_root}")
        progress_title_prefix = f"{index_view + 1}/{total_views}"

        if download_meta_data:
            meta_data_file = os.path.join(dst_root, f"{idd:012d}_metadata.json")
            with open(meta_data_file, "w") as f:
                json.dump(meta_data, f)

        if not request_file(f"{SERVER_URL}/api/files/{onnx_model}/download", dst_root, f"{idd:012d}_model", title_prefix=progress_title_prefix):
            failed_files += 1
        for local_profile_name, keys in [
            (profile_name, ["layerinfo", "profile", "buildlog"]),
            (profile_name_compared, ["layerinfo_compared", "profile_compared", "buildlog_compared"]),
        ]:
            for key in keys:
                file_id = meta_data.get(key)
                if file_id is not None:
                    if not request_file(f"{SERVER_URL}/api/files/{file_id}/download", profile_dirs[local_profile_name], f"{idd:012d}_{key}", title_prefix=progress_title_prefix):
                        failed_files += 1

        if download_attachment:
            for file_id in attachments:
                if not request_file(f"{SERVER_URL}/api/files/{file_id}/download", dst_root, f"{idd:012d}_attachment", title_prefix=progress_title_prefix):
                    failed_files += 1
        elif len(attachments) > 0:
            console.info(f"Skipped {len(attachments)} attachment(s) of view {idd}; pass --attachment to include them.")
    return failed_files
