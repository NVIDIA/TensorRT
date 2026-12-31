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

"""Chat-agent conversations attached to a view, plus the run-python tool.

The browser talks to the LLM directly (the API key never reaches this
server); this router only persists conversations (chat_sessions /
chat_messages) and provides the backend tool endpoints the agent can call.
"""
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
import zipfile

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.common import failed, format_date, is_safe_name, success
from app.core.config import TEMP_DIR
from app.services.views import resolve_view_model
from db import dao
from db.models import SessionLocal
from db.session import default_db_depends

router = APIRouter(tags=["chat"])

# Hard bounds for the run-python tool.
PYTHON_TOOL_TIMEOUT_SECONDS = 60
PYTHON_TOOL_MAX_OUTPUT = 20000
# One snippet at a time: chat snippets routinely load the view's model, so a
# single in-flight child bounds peak memory the way the old implementation
# did implicitly (it blocked the event loop for the whole run).
PYTHON_TOOL_GATE = asyncio.Semaphore(1)


class CreateChatSessionRequest(BaseModel):
    """Body of the create-session endpoint: the client-generated UUID and title."""
    session_id: str
    title: str = "New chat"


class RenameChatSessionRequest(BaseModel):
    """Body of the rename endpoint: the new session title."""
    title: str


class AppendChatMessageRequest(BaseModel):
    """Body of the append-message endpoint.

    message is the full OpenAI-style message object (role/content/
    tool_calls/tool_call_id); it is stored verbatim as JSON so a reloaded
    session keeps complete tool context.
    """
    message: dict


class RunPythonRequest(BaseModel):
    """Body of the run-python tool endpoint: the code to execute."""
    code: str


class CreateArtifactRequest(BaseModel):
    """Body of the artifact-from-path endpoint.

    source_path is an absolute path on the PerfView server (file or
    directory); name overrides the bundle's download name.
    """
    source_path: str
    name: str = ""


def _artifacts_root() -> str:
    """The artifact store under the configured temp folder (created lazily).

    Returns:
        Absolute path of <TEMP_DIR>/chat_artifacts.
    """
    root = os.path.join(TEMP_DIR, "chat_artifacts")
    os.makedirs(root, exist_ok=True)
    return root


def _artifact_files(folder: str):
    """List an artifact folder's files recursively as {name, size_bytes} dicts.

    Args:
        folder: Absolute artifact directory path.

    Returns:
        Sorted list of dicts with paths relative to the artifact folder.
    """
    files = []
    for path, entry in sorted(_walk_artifact_files(folder), key=lambda item: item[1]):
        if os.path.isfile(path):
            files.append(dict(name=entry, size_bytes=os.path.getsize(path)))
    return files


def _artifact_payload(artifact) -> dict:
    """Serialize an artifact row for API responses.

    Args:
        artifact: models.ChatArtifact instance.

    Returns:
        Dict with token, name, the permanent download url and the file list.
    """
    return dict(
        token=artifact.token,
        name=artifact.name,
        url=f"/api/chat/artifacts/{artifact.token}",
        files=_artifact_files(artifact.path) if os.path.isdir(artifact.path) else [],
    )


def _session_to_dict(session) -> dict:
    """Serialize a chat_sessions row for API responses.

    Args:
        session: models.ChatSession instance.

    Returns:
        Dict with session_id, title and create/update times.
    """
    return dict(
        session_id=session.session_id,
        title=session.title,
        create_time=format_date(session.create_time) if session.create_time else None,
        update_time=format_date(session.update_time) if session.update_time else None,
    )


@router.post("/api/views/{view_id}/chat/sessions/create")
async def create_chat_session(view_id: int, params: CreateChatSessionRequest, db: Session = default_db_depends):
    """Create a chat session for a view.

    Args:
        view_id: Id of the owning view.
        params: CreateChatSessionRequest with the client UUID and title.
        db: Database session.

    Returns:
        Success envelope with the serialized session, or a failure envelope
        when the session_id is invalid or already exists.
    """
    if not is_safe_name(params.session_id):
        return failed("Invalid session_id: " + params.session_id)
    if dao.find_chat_session(db, params.session_id) is not None:
        return failed(f"Chat session already exists: {params.session_id}")
    session = dao.create_chat_session(db, params.session_id, view_id, params.title)
    db.commit()
    return success(**_session_to_dict(session))


@router.post("/api/views/{view_id}/chat/sessions")
async def list_chat_sessions(view_id: int, db: Session = default_db_depends):
    """List a view's chat sessions, most recently updated first.

    Args:
        view_id: Id of the owning view.
        db: Database session.

    Returns:
        Success envelope {"sessions": [...]} with serialized sessions.
    """
    sessions = dao.list_chat_sessions(db, view_id)
    return success(sessions=[_session_to_dict(session) for session in sessions])


@router.post("/api/views/{view_id}/chat/sessions/{session_id}/rename")
async def rename_chat_session(view_id: int, session_id: str, params: RenameChatSessionRequest,
                              db: Session = default_db_depends):
    """Rename a chat session.

    Args:
        view_id: Id of the owning view (path context only).
        session_id: Chat session UUID.
        params: RenameChatSessionRequest with the new title.
        db: Database session.

    Returns:
        Success envelope with the updated session, or a failure envelope
        when the session is unknown.
    """
    if not is_safe_name(session_id):
        return failed("Invalid session_id: " + session_id)
    session = dao.update_chat_session_title(db, session_id, params.title.strip()[:120] or "New chat")
    if session is None:
        return failed(f"Unknown chat session: {session_id}")
    db.commit()
    return success(**_session_to_dict(session))


@router.post("/api/views/{view_id}/chat/sessions/{session_id}/delete")
async def delete_chat_session(view_id: int, session_id: str, db: Session = default_db_depends):
    """Delete a chat session and all of its messages.

    Args:
        view_id: Id of the owning view (path context only).
        session_id: Chat session UUID.
        db: Database session.

    Returns:
        Success envelope {"deleted": true}, or a failure envelope when the
        session is unknown.
    """
    if not is_safe_name(session_id):
        return failed("Invalid session_id: " + session_id)
    if not dao.delete_chat_session(db, session_id):
        return failed(f"Unknown chat session: {session_id}")
    db.commit()
    return success(session_id=session_id, deleted=True)


@router.post("/api/views/{view_id}/chat/sessions/{session_id}/messages/append")
async def append_chat_message(view_id: int, session_id: str, params: AppendChatMessageRequest,
                              db: Session = default_db_depends):
    """Append one message to a chat session.

    Args:
        view_id: Id of the owning view (path context only).
        session_id: Chat session UUID.
        params: AppendChatMessageRequest with the OpenAI-style message dict.
        db: Database session.

    Returns:
        Success envelope {"message_id": int}, or a failure envelope when the
        session is unknown or the message has no role.
    """
    if not is_safe_name(session_id):
        return failed("Invalid session_id: " + session_id)
    if dao.find_chat_session(db, session_id) is None:
        return failed(f"Unknown chat session: {session_id}")
    role = params.message.get("role")
    if role not in ("user", "assistant", "tool", "system"):
        return failed("The message must carry a role of user/assistant/tool/system.")
    message = dao.append_chat_message(db, session_id, role, json.dumps(params.message))
    db.commit()
    return success(message_id=message.id)


@router.post("/api/views/{view_id}/chat/sessions/{session_id}/messages")
async def list_chat_messages(view_id: int, session_id: str, db: Session = default_db_depends):
    """List a chat session's messages in conversation order.

    Args:
        view_id: Id of the owning view (path context only).
        session_id: Chat session UUID.
        db: Database session.

    Returns:
        Success envelope {"messages": [...]} where each element is the
        stored OpenAI-style message object (unparsable rows are skipped).
    """
    if not is_safe_name(session_id):
        return failed("Invalid session_id: " + session_id)
    if dao.find_chat_session(db, session_id) is None:
        return failed(f"Unknown chat session: {session_id}")
    messages = []
    for row in dao.list_chat_messages(db, session_id):
        try:
            messages.append(json.loads(row.content))
        except Exception:
            continue
    return success(messages=messages)


def _execute_python_snippet(code: str, workdir: str, env: dict, log_path: str):
    """Run a chat-tool python snippet to completion in its own process group.

    Synchronous by design: the caller dispatches it to a worker thread, and
    because that one thread owns the child's whole lifecycle (spawn, timeout,
    kill, reap), the child cannot outlive the run even when the awaiting
    request task is cancelled mid-flight (chat Stop button, client
    disconnect, server reload). The interpreter runs unbuffered (-u) so
    prints and tracebacks land in the log in true chronological order.
    Combined stdout/stderr is spooled to log_path on disk - a snippet
    printing gigabytes fills a temp file, not server RAM. On EVERY exit path
    (normal end, timeout, unexpected error) the child's process group is
    SIGKILLed, so helper processes the snippet spawned cannot linger and
    keep holding memory (helpers that detach into their own session are the
    one thing beyond this guarantee).

    Args:
        code: Python source to run via `python -u -c`.
        workdir: Working directory for the child.
        env: Environment for the child.
        log_path: File path (outside workdir, so the snippet cannot list or
            clobber it) receiving combined stdout+stderr.

    Returns:
        Tuple (exit_code, output): the child's return code (negative when
        signal-killed, None when the run hit PYTHON_TOOL_TIMEOUT_SECONDS)
        and the spooled output capped at PYTHON_TOOL_MAX_OUTPUT + 1 chars.
    """
    with open(log_path, "w+", encoding="utf-8", errors="replace") as log_file:
        process = subprocess.Popen(
            [sys.executable, "-u", "-c", code], cwd=workdir, env=env,
            stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
        exit_code = None
        try:
            exit_code = process.wait(PYTHON_TOOL_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # every process in the group already exited
            except OSError:
                process.kill()  # exotic killpg failure: still stop the child
            if process.poll() is None:
                process.wait()
        log_file.seek(0)
        return exit_code, log_file.read(PYTHON_TOOL_MAX_OUTPUT + 1)


@router.post("/api/views/{view_id}/chat/tools/run-python")
async def run_python_tool(view_id: int, params: RunPythonRequest, db: Session = default_db_depends):
    """Execute a python snippet on the server as a chat-agent tool.

    The code runs in a fresh subprocess (its own session and process group)
    with a temporary working directory and a hard timeout, so all memory it
    allocates is returned to the OS as soon as the run ends; the whole group
    is SIGKILLed on every exit path - normal end, timeout, or a cancelled
    request - so helpers the snippet spawned cannot linger and hold memory.
    Runs are serialized by PYTHON_TOOL_GATE so concurrent chat sessions
    cannot multiply a model-sized peak RSS, and the pooled DB connection is
    returned before the run so waiting requests cannot pin the pool.
    Environment: PERFVIEW_MODEL_PATH (the view's model), PERFVIEW_VIEW_ID,
    and PERFVIEW_OUTPUT_DIR - a persistent folder whose files survive the
    run and are auto-published as a download artifact. Combined
    stdout/stderr is spooled to a file under TEMP_DIR (never buffered
    unbounded in server memory, and on the data volume rather than a
    possibly tmpfs-backed /tmp) and returned truncated to
    PYTHON_TOOL_MAX_OUTPUT characters.

    Args:
        view_id: Id of the view whose model path is exposed to the code.
        params: RunPythonRequest with the code string.
        db: Database session used to resolve the model path and register
            the artifact (released back to the pool while the code runs).

    Returns:
        Success envelope {"output": str, "exit_code": int, "truncated": bool,
        "artifact": {token, name, url, files} | null}, or a failure envelope
        on timeout / empty code.
    """
    if params.code.strip() == "":
        return failed("The code must not be empty.")

    model_path = None
    try:
        _, _, model_path = resolve_view_model(db, view_id)
    except Exception:
        model_path = None

    env = dict(os.environ)
    if model_path is not None:
        env["PERFVIEW_MODEL_PATH"] = str(model_path)
    # Let the snippet call back into this server's API when it needs to.
    env["PERFVIEW_VIEW_ID"] = str(view_id)
    # Persistent output folder: files written here survive the run and are
    # auto-published with a permanent download URL.
    token = uuid.uuid4().hex
    output_dir = os.path.join(_artifacts_root(), token)
    os.makedirs(output_dir, exist_ok=True)
    env["PERFVIEW_OUTPUT_DIR"] = output_dir

    # The run below can hold this request for up to the full timeout: give
    # the pooled DB connection back first so queued runs cannot pin the
    # whole pool (the session transparently reconnects when the artifact is
    # registered afterwards).
    db.close()

    try:
        with tempfile.TemporaryDirectory(prefix="perfview_chat_py_", dir=TEMP_DIR,
                                         ignore_cleanup_errors=True) as tempdir:
            # Spool stdout/stderr to a file instead of capture_output: a
            # snippet printing gigabytes must fill a temp file on disk, not
            # server RAM. The log sits next to (not inside) the child's cwd
            # so the snippet cannot see or clobber its own capture file.
            log_path = os.path.join(tempdir, "output.log")
            workdir = os.path.join(tempdir, "work")
            os.mkdir(workdir)
            async with PYTHON_TOOL_GATE:
                exit_code, output = await asyncio.to_thread(
                    _execute_python_snippet, params.code, workdir, env, log_path)
    except BaseException:
        # Cancelled request (Stop button, disconnect) or a spawn failure:
        # the worker thread still kills and reaps the child on its own -
        # here, just never leak the artifact folder.
        shutil.rmtree(output_dir, ignore_errors=True)
        raise

    if exit_code is None:
        shutil.rmtree(output_dir, ignore_errors=True)
        return failed(f"The code did not finish within {PYTHON_TOOL_TIMEOUT_SECONDS} seconds.")

    truncated = len(output) > PYTHON_TOOL_MAX_OUTPUT
    if truncated:
        output = output[:PYTHON_TOOL_MAX_OUTPUT] + "\n... (output truncated)"

    artifact_payload = None
    if _artifact_files(output_dir):
        artifact = dao.create_chat_artifact(db, token=token, view_id=view_id,
                                            name="outputs", path=output_dir)
        db.commit()
        artifact_payload = _artifact_payload(artifact)
    else:
        shutil.rmtree(output_dir, ignore_errors=True)
    return success(output=output, exit_code=exit_code, truncated=truncated,
                   artifact=artifact_payload)


@router.post("/api/views/{view_id}/chat/artifacts/create")
async def create_chat_artifact_from_path(view_id: int, params: CreateArtifactRequest,
                                         db: Session = default_db_depends):
    """Publish a server file or directory as a permanently downloadable artifact.

    The source is copied into the artifact store (<temp>/chat_artifacts/
    <token>/), so later changes or deletion of the original do not affect
    the download. Directories are copied and listed recursively; downloads
    bundle multiple files as a zip.

    Args:
        view_id: Id of the owning view.
        params: CreateArtifactRequest with the absolute source_path and an
            optional download name.
        db: Database session.

    Returns:
        Success envelope with token, name, url and the file list, or a
        failure envelope when the path does not exist.
    """
    source = params.source_path.strip()
    if source == "" or not os.path.exists(source):
        return failed(f"No such file or directory on the server: {source}")

    token = uuid.uuid4().hex
    folder = os.path.join(_artifacts_root(), token)
    os.makedirs(folder, exist_ok=True)
    base = os.path.basename(os.path.normpath(source)) or "artifact"
    if os.path.isdir(source):
        shutil.copytree(source, os.path.join(folder, base))
    else:
        shutil.copy2(source, os.path.join(folder, base))
    name = params.name.strip() or base
    artifact = dao.create_chat_artifact(db, token=token, view_id=view_id, name=name, path=folder)
    db.commit()
    return success(**_artifact_payload(artifact))


def _walk_artifact_files(folder: str):
    """Yield (absolute_path, archive_name) for every file under folder.

    Args:
        folder: Artifact directory to walk recursively.

    Returns:
        Generator of tuples for zip bundling.
    """
    for root, _dirs, files in os.walk(folder):
        for file in sorted(files):
            path = os.path.join(root, file)
            yield path, os.path.relpath(path, folder)


@router.get("/api/chat/artifacts/{token}")
async def download_chat_artifact(token: str):
    """Download an artifact bundle: a single file directly, several as a zip.

    The zip is cached beside the artifact folder and rebuilt when any
    member is newer. Download URLs never expire.

    Args:
        token: Artifact token from the mint step.

    Returns:
        FileResponse with the file or the zip bundle; a failure envelope
        when the token is unknown or the folder disappeared.
    """
    if not is_safe_name(token):
        return failed("Invalid token.")
    session = SessionLocal()
    try:
        artifact = dao.find_chat_artifact(session, token)
    finally:
        session.close()
    if artifact is None or not os.path.isdir(artifact.path):
        return failed(f"Unknown artifact: {token}")

    entries = list(_walk_artifact_files(artifact.path))
    if len(entries) == 0:
        return failed("The artifact folder is empty.")
    if len(entries) == 1:
        path, arcname = entries[0]
        return FileResponse(path, filename=os.path.basename(arcname))

    zip_path = os.path.join(_artifacts_root(), f"{token}.zip")
    newest = max(os.path.getmtime(path) for path, _ in entries)
    if not os.path.exists(zip_path) or os.path.getmtime(zip_path) < newest:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path, arcname in entries:
                bundle.write(path, arcname)
    zip_name = artifact.name if artifact.name.endswith(".zip") else f"{artifact.name}.zip"
    return FileResponse(zip_path, filename=zip_name)


@router.get("/api/chat/artifacts/{token}/{filename}")
async def download_chat_artifact_file(token: str, filename: str):
    """Download one named top-level file of an artifact bundle.

    Args:
        token: Artifact token from the mint step.
        filename: Top-level file name inside the bundle (path-safe).

    Returns:
        FileResponse with the file; a failure envelope for unknown tokens,
        unsafe names or missing files.
    """
    if not is_safe_name(token) or not is_safe_name(filename):
        return failed("Invalid token or filename.")
    session = SessionLocal()
    try:
        artifact = dao.find_chat_artifact(session, token)
    finally:
        session.close()
    if artifact is None or not os.path.isdir(artifact.path):
        return failed(f"Unknown artifact: {token}")
    path = os.path.join(artifact.path, filename)
    if not os.path.isfile(path):
        return failed(f"No such file in the artifact: {filename}")
    return FileResponse(path, filename=filename)
