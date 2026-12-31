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

"""Perf-agent optimization tasks running on remote boards.

Task sessions are managed entirely in the agent_tasks database table: the
submit endpoint creates the row and queues a worker, the worker writes every
state transition, the stop endpoint flips terminate_requested, and clients
follow progress through a Server-Sent-Events stream instead of polling.
"""
import asyncio
import json
import uuid
from datetime import datetime

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api_models import SubmitAgentTaskRequest
from app.core.common import failed, format_date, is_safe_name, success
from app.services.perf_agent import agent_run_mode
from app.services.pipeline_runner import async_pipeline_runner
from app.services.views import resolve_view_model
from db import dao
from db.models import SessionLocal
from db.session import default_db_depends

router = APIRouter(tags=["agent"])

# Statuses after which a task row never changes again.
TERMINAL_STATUSES = {"completed", "stopped", "error"}


def _task_to_dict(task) -> dict:
    """Serialize an agent_tasks row for API responses.

    Args:
        task: models.AgentTask instance.

    Returns:
        Dict with task_id, status, status_message, history (list of
        {time, status, message} log entries), launched_url,
        terminate_requested and create/update times (ISO-formatted).
    """
    try:
        history = json.loads(task.history) if task.history else []
        if not isinstance(history, list):
            history = []
    except Exception:
        history = []
    return dict(
        task_id=task.task_id,
        status=task.status,
        status_message=task.message,
        history=history,
        launched_url=task.launched_url,
        terminate_requested=bool(task.terminate_requested),
        config=task.config,
        create_time=format_date(task.create_time) if task.create_time else None,
        update_time=format_date(task.update_time) if task.update_time else None,
    )


def _redact_configuration(configuration: str) -> str:
    """Mask every nested "password" value inside a configuration JSON string.

    The agent configuration can carry profiling-device credentials
    (remote_device.password, plugin_compiler.remote_device.password), so the
    snapshot stored for the session detail page masks every "password" key
    recursively. Only the stored copy is redacted; the submitted original is
    still uploaded to the board untouched.

    Args:
        configuration: The configuration JSON string as submitted.

    Returns:
        The re-serialized JSON with password values replaced by "***", or
        the input unchanged when it is not parsable (the submit endpoint
        rejects that case before storing anything).
    """
    def scrub(node):
        """Return a copy of node with every dict "password" value masked.

        Args:
            node: Any JSON value (dict/list/scalar).

        Returns:
            The masked copy (scalars pass through unchanged).
        """
        if isinstance(node, dict):
            return {key: ("***" if key == "password" else scrub(value)) for key, value in node.items()}
        if isinstance(node, list):
            return [scrub(item) for item in node]
        return node

    try:
        return json.dumps(scrub(json.loads(configuration)), indent=4)
    except Exception:
        return configuration


@router.post("/api/views/{view_id}/agent/tasks/submit")
async def submit_agent_perf_optimization_task(view_id: int, params: SubmitAgentTaskRequest, request: Request, db: Session = default_db_depends):
    """Create a perf-agent task session and queue its worker; returns the task_id.

    Validates the submission (a parsable JSON configuration, the workspace
    folder, the startup script, and the board credentials when the config
    mode is "native"), records the session in the agent_tasks table with a
    redacted configuration snapshot (never the password or the LLM key),
    and enqueues the worker process.

    Args:
        view_id: Id of the view whose ONNX model the agent will optimize.
        params: SubmitAgentTaskRequest with the selected node ids (1-based),
            board credentials, workspace folder, LLM settings, the agent
            configuration JSON and the startup script.
        db: Database session used to resolve the model and store the task.

    Returns:
        Success envelope {"status": "ok", "data": {"task_id": str}}, or a
        failure envelope describing the first invalid field.
    """
    try:
        json.loads(params.configuration)
    except Exception as e:
        return failed(f"The configuration is not valid JSON: {e}")
    # The configuration's top-level mode is the AGENT's point of view:
    # "native" = agent on the board (PerfView needs the board's ssh
    # credentials to upload and launch), "remote" = agent on this x86
    # server (the board lives in the config's remote_device instead).
    # agent_run_mode() is the single owner of this decision - the worker
    # (pipeline_runner) resolves the runner class with the very same call, so
    # an unrecognized mode can never skip validation here and still take the
    # ssh path there.
    agent_mode = agent_run_mode(params.configuration)
    if agent_mode != "remote":
        if params.host.strip() == "":
            return failed("Missing required parameter: host (the board's IP address; the config mode is 'native', so the agent runs on the board).")
        if params.user.strip() == "":
            return failed("Missing required parameter: user (the board's SSH user).")
    if params.agent_installation_folder.strip() == "":
        return failed("Missing required parameter: agent_installation_folder (the task workspace folder).")
    if params.startup_script.strip() == "":
        return failed("Missing required parameter: startup_script (the launch script).")

    _, _, model_path = resolve_view_model(db, view_id)

    # Second-resolution timestamp + 8 hex chars of a UUID: concurrent
    # submissions (any number of users, same second) never collide.
    task_id = f"{view_id:012d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}_{len(params.select_node_ids)}_nodes"
    # The full submission is recorded for the session detail page; only the
    # secrets (SSH password and LLM API key) are excluded.
    redacted_config = json.dumps(dict(
        host=params.host,
        port=params.port,
        user=params.user,
        agent_installation_folder=params.agent_installation_folder,
        llm_base_url=params.llm_base_url,
        llm_model=params.llm_model,
        select_node_count=len(params.select_node_ids),
        select_node_ids=params.select_node_ids,
        configuration=_redact_configuration(params.configuration),
        startup_script=params.startup_script,
    ))
    dao.create_agent_task(db, task_id=task_id, view_id=view_id, config=redacted_config)
    db.commit()

    # The server URL as the client reached it - exported to the board so the
    # agent can call back into this PerfView instance.
    perfview_server = str(request.base_url).rstrip("/")
    # Deep link back to the launching page with the session's node selection
    # highlighted (the viewer restores #select=...&current=... on load).
    reference_url = f"{perfview_server}/view/{view_id}"
    if len(params.select_node_ids) > 0:
        ids_csv = ",".join(str(i) for i in params.select_node_ids)
        reference_url += f"#select={ids_csv}&current={params.select_node_ids[0]}"

    async_pipeline_runner.commit_perf_optimization(
        task_id=task_id,
        view_id=view_id,
        perfview_server=perfview_server,
        reference_url=reference_url,
        onnx_model_path=model_path,
        select_node_ids=params.select_node_ids,
        host=params.host,
        port=params.port,
        user=params.user,
        password=params.password,
        agent_installation_folder=params.agent_installation_folder,
        configuration=params.configuration,
        startup_script=params.startup_script,
        llm_base_url=params.llm_base_url,
        llm_model=params.llm_model,
        llm_key=params.llm_key,
    )
    return success(task_id=task_id)


@router.get("/api/views/{view_id}/agent/tasks")
@router.post("/api/views/{view_id}/agent/tasks")
async def get_agent_perf_optimization_tasks(view_id: int, db: Session = default_db_depends):
    """List the view's agent task sessions, newest first.

    Args:
        view_id: Id of the view whose agent tasks are listed.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"tasks": [...]}} with each
        task serialized by _task_to_dict.
    """
    tasks = dao.list_agent_tasks(db, view_id)
    return success(tasks=[_task_to_dict(task) for task in tasks])


@router.get("/api/views/{view_id}/agent/tasks/{task_id}/status")
@router.post("/api/views/{view_id}/agent/tasks/{task_id}/status")
async def get_agent_perf_optimization_task_status(view_id: int, task_id: str, db: Session = default_db_depends):
    """Return the current state of one agent task session.

    Args:
        view_id: Id of the view the task belongs to (not used for lookup;
            task_id is globally unique).
        task_id: Agent task id (must pass is_safe_name validation).
        db: Database session.

    Returns:
        Success envelope with the serialized task, or a failure envelope when
        the task_id is invalid or unknown.
    """
    if not is_safe_name(task_id):
        return failed("Invalid task_id: " + task_id)
    task = dao.find_agent_task(db, task_id)
    if task is None:
        return failed(f"Unknown agent task: {task_id}")
    return success(**_task_to_dict(task))


@router.post("/api/views/{view_id}/agent/tasks/{task_id}/stop")
async def stop_agent_perf_optimization_task(view_id: int, task_id: str, db: Session = default_db_depends):
    """Request termination of a running agent task session.

    Sets terminate_requested on the task row; the worker process polls the
    flag and aborts the remote execution. Already-finished tasks are
    reported as such instead of being flagged.

    Args:
        view_id: Id of the view the task belongs to.
        task_id: Agent task id (must pass is_safe_name validation).
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"task_id": ..., "stopping": true}},
        or a failure envelope when the task is unknown or already finished.
    """
    if not is_safe_name(task_id):
        return failed("Invalid task_id: " + task_id)
    task = dao.find_agent_task(db, task_id)
    if task is None:
        return failed(f"Unknown agent task: {task_id}")
    if task.status in TERMINAL_STATUSES:
        return failed(f"The task already finished with status '{task.status}'.")
    dao.request_agent_task_termination(db, task_id)
    db.commit()
    return success(task_id=task_id, stopping=True)


@router.post("/api/views/{view_id}/agent/tasks/{task_id}/delete")
async def delete_agent_perf_optimization_task(view_id: int, task_id: str, db: Session = default_db_depends):
    """Delete an agent task session record.

    Removing the row is itself the stop signal for a still-running session:
    the worker's terminate poller treats a missing row as termination and
    aborts the remote execution, and the event stream ends with an
    unknown-task event, which closes the client's EventSource.

    Args:
        view_id: Id of the view the task belongs to.
        task_id: Agent task id (must pass is_safe_name validation).
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"task_id": ..., "deleted": true}},
        or a failure envelope when the task is unknown.
    """
    if not is_safe_name(task_id):
        return failed("Invalid task_id: " + task_id)
    if not dao.delete_agent_task(db, task_id):
        return failed(f"Unknown agent task: {task_id}")
    db.commit()
    return success(task_id=task_id, deleted=True)


@router.get("/api/views/{view_id}/agent/tasks/{task_id}/events")
async def stream_agent_perf_optimization_task_events(view_id: int, task_id: str):
    """Server-Sent-Events stream of one agent task's state transitions.

    Emits an SSE data event (the serialized task) whenever the row changes,
    plus keep-alive comments while it does not; the stream closes on its own
    once the task reaches a terminal status (completed/stopped/error) or
    after 4 hours. Clients use EventSource instead of polling.

    Args:
        view_id: Id of the view the task belongs to (path context only).
        task_id: Agent task id (must pass is_safe_name validation).

    Returns:
        StreamingResponse with media type text/event-stream; unknown or
        invalid tasks yield a single error event and close.
    """

    async def event_stream():
        """Async generator producing the SSE frames for the task."""
        if not is_safe_name(task_id):
            yield f"data: {json.dumps(dict(error='Invalid task_id.'))}\n\n"
            return

        last_payload = None
        idle_beats = 0
        # 4h cap = 14400 iterations at 1s; the agent tasks are long-running
        # but a forgotten browser tab must not hold the connection forever.
        for _ in range(14400):
            session = SessionLocal()
            try:
                task = dao.find_agent_task(session, task_id)
            finally:
                session.close()

            if task is None:
                yield f"data: {json.dumps(dict(error='Unknown agent task: ' + task_id))}\n\n"
                return

            payload = json.dumps(_task_to_dict(task))
            if payload != last_payload:
                last_payload = payload
                idle_beats = 0
                yield f"data: {payload}\n\n"
                if task.status in TERMINAL_STATUSES:
                    return
            else:
                idle_beats += 1
                if idle_beats >= 15:
                    idle_beats = 0
                    yield ": keep-alive\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
