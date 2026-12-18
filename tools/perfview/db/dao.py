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

from sqlalchemy.orm import Session
import datetime
import json
from . import models, schemas

def find_file_by_id(db: Session, file_id: int):
    """Fetch a files row by id, or None.

    Args:
        db: Database session.
        file_id: Primary key of the files row.

    Returns:
        The models.File instance, or None when no row matches.
    """
    return db.query(models.File).filter(models.File.id == file_id).first()

def find_file_by_signature(db: Session, signature: str):
    """Fetch a files row by its md5+size signature, or None.

    Args:
        db: Database session.
        signature: Deduplication signature (md5 hex digest + zero-padded
            size).

    Returns:
        The first matching models.File instance, or None when none matches.
    """
    return db.query(models.File).filter(models.File.signature == signature).first()

def find_files_by_ids(db: Session, file_ids):
    """Fetch the files rows for a list of ids in one query (order not guaranteed).

    Args:
        db: Database session.
        file_ids: Iterable of files primary keys; falsy/empty short-circuits.

    Returns:
        List of matching models.File instances ([] for an empty id list);
        ids without a row are silently missing.
    """
    if not file_ids:
        return []
    return db.query(models.File).filter(models.File.id.in_(file_ids)).all()

def create_file(db: Session, new_file: schemas.FileBase):
    """Insert a files row, reusing an existing row with the same signature (deduplication).

    Args:
        db: Database session.
        new_file: FileBase schema with name, virtual_folder, signature,
            description and size_bytes.

    Returns:
        Tuple (row, created): the existing models.File with the same
        non-empty signature and False when one is found, otherwise the newly
        inserted (flushed, id assigned) row and True.
    """
    # Check if file with same signature already exists
    if new_file.signature:
        existing_file = db.query(models.File).filter(models.File.signature == new_file.signature).first()
        if existing_file:
            return existing_file, False

    file = models.File(
        name=new_file.name,
        virtual_folder=new_file.virtual_folder,
        signature=new_file.signature,
        description=new_file.description,
        size_bytes=new_file.size_bytes,
        create_time=datetime.datetime.now(),
        update_time=datetime.datetime.now(),
    )
    db.add(file)
    db.flush([file])
    return file, True

def _live_views(query):
    """Filter a views query down to non-deleted rows (NULL status counts as live)."""
    return query.filter((models.View.status.is_(None)) | (models.View.status != "delete"))


def find_view_by_id(db: Session, view_id: int):
    """Fetch a views row by id, or None.

    Args:
        db: Database session.
        view_id: Primary key of the views row.

    Returns:
        The models.View instance, or None when no row matches.
    """
    return _live_views(db.query(models.View).filter(models.View.id == view_id)).first()

def find_view_by_keyword(db: Session, keyword: str, page: int, pagesize: int, view_type: str = None):
    """Search views whose name or folder contains keyword; returns (page of views, total count).

    Args:
        db: Database session.
        keyword: Substring matched against View.name and View.virtual_folder.
        page: 0-based page index.
        pagesize: Number of rows per page.
        view_type: Optional exact view-type filter (onnx/onnx_with_kernel_match/trex).

    Returns:
        Tuple (views, total) where views is the requested page ordered by
        update_time descending and total is the overall match count.
    """
    cond = _live_views(db.query(models.View).filter(models.View.name.contains(keyword) | models.View.virtual_folder.contains(keyword)))
    if view_type:
        cond = cond.filter(models.View.view_type == view_type)
    return cond.order_by(models.View.update_time.desc()).slice(page * pagesize, (page + 1) * pagesize).all(), cond.count()


def delete_view(db: Session, view_instance):
    """Soft-delete a view by marking its status; nothing is removed from disk or the database.

    Args:
        db: Database session.
        view_instance: The views ORM row to mark as deleted.

    Returns:
        None.
    """
    view_instance.status = "delete"

def find_view_for_download(db: Session, view_id: int, folder: str, limit: int=100):
    """Select views by id or by folder (newest first); returns (views, total count) or (None, None).

    Args:
        db: Database session.
        view_id: View primary key; takes precedence over folder when not
            None.
        folder: Exact virtual_folder to match when view_id is None.
        limit: Maximum number of views returned.

    Returns:
        Tuple (views, total) with views ordered by update_time descending and
        capped at limit, or (None, None) when both view_id and folder are
        None.
    """
    cond = _live_views(db.query(models.View))
    if view_id is not None:
        cond = cond.filter(models.View.id == view_id)
    elif folder is not None:
        cond = cond.filter(models.View.virtual_folder == folder)
    else:
        return None, None
    return cond.order_by(models.View.update_time.desc()).slice(0, limit).all(), cond.count()

def create_view(db: Session, new_view: schemas.ViewBase):
    """Insert a views row and flush it so its id is assigned.

    Args:
        db: Database session.
        new_view: ViewBase schema with name, virtual_folder, view_type and
            meta_data (JSON string).

    Returns:
        The newly created models.View instance with create/update times set
        to now and its id assigned.
    """
    view = models.View(
        name=new_view.name,
        virtual_folder=new_view.virtual_folder,
        view_type=new_view.view_type,
        status="normal",
        meta_data=new_view.meta_data,
        create_time=datetime.datetime.now(),
        update_time=datetime.datetime.now(),
    )
    db.add(view)
    db.flush([view])
    return view

def find_issues_by_view_id(db: Session, view_id: int, status: str):
    """Fetch all issues of a view with the given status (e.g. "normal").

    Args:
        db: Database session.
        view_id: Primary key of the owning views row.
        status: Issue status to filter on ("normal" for non-deleted issues).

    Returns:
        List of matching models.Issue instances (possibly empty).
    """
    result = db.query(models.Issue).filter(models.Issue.view_id == view_id).filter(models.Issue.status == status)
    return result.all()

def find_issue_by_id(db: Session, issue_id: int, status: str):
    """Fetch an issue by id and status, or None.

    Args:
        db: Database session.
        issue_id: Primary key of the issues row.
        status: Required issue status (e.g. "normal").

    Returns:
        The models.Issue instance, or None when no row matches both filters.
    """
    return db.query(models.Issue).filter(models.Issue.id == issue_id).filter(models.Issue.status == status).first()

def create_issue(db: Session, new_issue: schemas.IssueBase):
    """Insert an issues row with status "normal" and flush it so its id is assigned.

    Args:
        db: Database session.
        new_issue: IssueBase schema with keywords, description, view_id,
            creator, optional perf_impact and associate_nodes (JSON string).

    Returns:
        The newly created models.Issue instance with status "normal",
        create/update times set to now and its id assigned.
    """
    issue = models.Issue(
        keywords=new_issue.keywords,
        description=new_issue.description,
        view_id=new_issue.view_id,
        status="normal",
        perf_impact=new_issue.perf_impact,
        creator=new_issue.creator,
        associate_nodes=new_issue.associate_nodes,
        create_time=datetime.datetime.now(),
        update_time=datetime.datetime.now(),
    )
    db.add(issue)
    db.flush([issue])
    return issue

def _append_agent_task_history(task, status: str, message: str):
    """Append a timestamped entry to an agent task's message history log.

    The history column holds a JSON array of {time, status, message}
    entries; an unparsable or missing value restarts the log rather than
    losing the new entry.

    Args:
        task: models.AgentTask instance to modify.
        status: Status the message belongs to.
        message: The message text.

    Returns:
        None.
    """
    try:
        entries = json.loads(task.history) if task.history else []
        if not isinstance(entries, list):
            entries = []
    except Exception:
        entries = []
    entries.append(dict(
        time=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        status=status,
        message=message,
    ))
    task.history = json.dumps(entries)


def create_agent_task(db: Session, task_id: str, view_id: int, config: str):
    """Insert a queued agent_tasks row and flush it so its id is assigned.

    Args:
        db: Database session.
        task_id: Unique task identifier string.
        view_id: Id of the owning view.
        config: Redacted JSON snapshot of the submission (no secrets).

    Returns:
        The newly created models.AgentTask instance.
    """
    task = models.AgentTask(
        task_id=task_id,
        view_id=view_id,
        status="queued",
        message="Task queued.",
        terminate_requested=0,
        config=config,
        create_time=datetime.datetime.now(),
        update_time=datetime.datetime.now(),
    )
    _append_agent_task_history(task, "queued", "Task queued.")
    db.add(task)
    db.flush([task])
    return task

def find_agent_task(db: Session, task_id: str):
    """Fetch an agent task by its task_id string, or None.

    Args:
        db: Database session.
        task_id: Unique task identifier.

    Returns:
        The models.AgentTask instance, or None when no row matches.
    """
    return db.query(models.AgentTask).filter(models.AgentTask.task_id == task_id).first()

def list_agent_tasks(db: Session, view_id: int, limit: int = 50):
    """List a view's agent tasks, newest first.

    Args:
        db: Database session.
        view_id: Id of the owning view.
        limit: Maximum number of rows returned.

    Returns:
        List of models.AgentTask instances ordered by create_time descending.
    """
    return (db.query(models.AgentTask)
              .filter(models.AgentTask.view_id == view_id)
              .order_by(models.AgentTask.create_time.desc())
              .limit(limit).all())

def update_agent_task(db: Session, task_id: str, status: str = None, message: str = None,
                      launched_url: str = None):
    """Update an agent task's live fields and bump update_time.

    Args:
        db: Database session.
        task_id: Unique task identifier.
        status: New status string, or None to keep the current one.
        message: New status message, or None to keep the current one.
        launched_url: Agent UI URL, or None to keep the current one.

    Returns:
        The updated models.AgentTask instance, or None when no row matches.
    """
    task = find_agent_task(db, task_id)
    if task is None:
        return None
    if status is not None:
        task.status = status
    if message is not None:
        task.message = message
        _append_agent_task_history(task, task.status, message)
    if launched_url is not None:
        task.launched_url = launched_url
    task.update_time = datetime.datetime.now()
    return task

def request_agent_task_termination(db: Session, task_id: str):
    """Flag an agent task for termination (picked up by the worker process).

    Args:
        db: Database session.
        task_id: Unique task identifier.

    Returns:
        The models.AgentTask instance, or None when no row matches.
    """
    task = find_agent_task(db, task_id)
    if task is None:
        return None
    task.terminate_requested = 1
    task.update_time = datetime.datetime.now()
    return task


def fail_unfinished_agent_tasks(db: Session, message: str, task_id: str = None):
    """Mark non-terminal agent tasks as errored (their worker is gone).

    Worker processes die with the server, so after a restart any row still
    in a non-terminal status (queued/preparing/uploading/launching/running)
    is a zombie nothing will ever update again; this flips them to "error"
    with an explanatory message so the UI does not show them as active
    forever. With task_id it does the same for one task whose worker
    failed to start or exited without finishing it.

    Args:
        db: Database session.
        message: Human-readable message stored on each affected task.
        task_id: Only this task (None: every task).

    Returns:
        The number of tasks that were marked as errored.
    """
    query = db.query(models.AgentTask).filter(~models.AgentTask.status.in_(["completed", "stopped", "error"]))
    if task_id is not None:
        query = query.filter(models.AgentTask.task_id == task_id)
    tasks = query.all()
    for task in tasks:
        task.status = "error"
        task.message = message
        _append_agent_task_history(task, "error", message)
        task.update_time = datetime.datetime.now()
    return len(tasks)


def append_agent_task_console(db: Session, task_id: str, lines):
    """Append remote console-output lines to an agent task's history log.

    Each line becomes a {time, status: "console", message} entry. To keep
    the row bounded, only the newest 500 console entries are retained
    (status entries are never trimmed).

    Args:
        db: Database session.
        task_id: Unique task identifier.
        lines: Iterable of console output lines (already stripped).

    Returns:
        The updated models.AgentTask instance, or None when no row matches.
    """
    task = find_agent_task(db, task_id)
    if task is None:
        return None
    try:
        entries = json.loads(task.history) if task.history else []
        if not isinstance(entries, list):
            entries = []
    except Exception:
        entries = []
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for line in lines:
        entries.append(dict(time=now, status="console", message=line))
    console_count = sum(1 for entry in entries if entry.get("status") == "console")
    if console_count > 500:
        drop = console_count - 500
        kept = []
        for entry in entries:
            if drop > 0 and entry.get("status") == "console":
                drop -= 1
                continue
            kept.append(entry)
        entries = kept
    task.history = json.dumps(entries)
    task.update_time = datetime.datetime.now()
    return task


def delete_agent_task(db: Session, task_id: str):
    """Delete an agent task row from the database.

    Args:
        db: Database session.
        task_id: Unique task identifier.

    Returns:
        True when a row was deleted, False when no row matched.
    """
    task = find_agent_task(db, task_id)
    if task is None:
        return False
    db.delete(task)
    return True


def create_chat_session(db: Session, session_id: str, view_id: int, title: str):
    """Insert a chat session row and flush it so its id is assigned.

    Args:
        db: Database session.
        session_id: Client-generated UUID string (unique).
        view_id: Id of the owning view.
        title: Initial session title.

    Returns:
        The newly created models.ChatSession instance.
    """
    session = models.ChatSession(
        session_id=session_id,
        view_id=view_id,
        title=title,
        create_time=datetime.datetime.now(),
        update_time=datetime.datetime.now(),
    )
    db.add(session)
    db.flush([session])
    return session


def find_chat_session(db: Session, session_id: str):
    """Fetch a chat session by its UUID string, or None.

    Args:
        db: Database session.
        session_id: Chat session UUID.

    Returns:
        The models.ChatSession instance, or None when no row matches.
    """
    return db.query(models.ChatSession).filter(models.ChatSession.session_id == session_id).first()


def list_chat_sessions(db: Session, view_id: int):
    """List a view's chat sessions, most recently updated first.

    Args:
        db: Database session.
        view_id: Id of the owning view.

    Returns:
        List of models.ChatSession instances.
    """
    return db.query(models.ChatSession).filter(models.ChatSession.view_id == view_id) \
             .order_by(models.ChatSession.update_time.desc()).all()


def update_chat_session_title(db: Session, session_id: str, title: str):
    """Rename a chat session and bump its update_time.

    Args:
        db: Database session.
        session_id: Chat session UUID.
        title: New session title.

    Returns:
        The updated models.ChatSession instance, or None when no row matches.
    """
    session = find_chat_session(db, session_id)
    if session is None:
        return None
    session.title = title
    session.update_time = datetime.datetime.now()
    return session


def delete_chat_session(db: Session, session_id: str):
    """Delete a chat session and all of its messages.

    Args:
        db: Database session.
        session_id: Chat session UUID.

    Returns:
        True when the session existed and was deleted, False otherwise.
    """
    session = find_chat_session(db, session_id)
    if session is None:
        return False
    db.query(models.ChatMessage).filter(models.ChatMessage.session_id == session_id).delete()
    db.delete(session)
    return True


def append_chat_message(db: Session, session_id: str, role: str, content: str):
    """Append one message to a chat session and bump the session's update_time.

    Args:
        db: Database session.
        session_id: Chat session UUID.
        role: Message role (user/assistant/tool/system).
        content: Full OpenAI-style message object as a JSON string.

    Returns:
        The newly created models.ChatMessage instance.
    """
    message = models.ChatMessage(
        session_id=session_id,
        role=role,
        content=content,
        create_time=datetime.datetime.now(),
    )
    db.add(message)
    session = find_chat_session(db, session_id)
    if session is not None:
        session.update_time = datetime.datetime.now()
    db.flush([message])
    return message


def list_chat_messages(db: Session, session_id: str):
    """List a chat session's messages in insertion order.

    Args:
        db: Database session.
        session_id: Chat session UUID.

    Returns:
        List of models.ChatMessage instances ordered by id ascending.
    """
    return db.query(models.ChatMessage).filter(models.ChatMessage.session_id == session_id) \
             .order_by(models.ChatMessage.id.asc()).all()


def create_chat_artifact(db: Session, token: str, view_id: int, name: str, path: str):
    """Insert a chat artifact row and flush it so its id is assigned.

    Args:
        db: Database session.
        token: Unguessable artifact token (unique).
        view_id: Id of the owning view.
        name: Download name of the bundle.
        path: Absolute directory path holding the artifact files.

    Returns:
        The newly created models.ChatArtifact instance.
    """
    artifact = models.ChatArtifact(
        token=token, view_id=view_id, name=name, path=path,
        create_time=datetime.datetime.now(),
    )
    db.add(artifact)
    db.flush([artifact])
    return artifact


def find_chat_artifact(db: Session, token: str):
    """Fetch a chat artifact by its token, or None.

    Args:
        db: Database session.
        token: Artifact token string.

    Returns:
        The models.ChatArtifact instance, or None when no row matches.
    """
    return db.query(models.ChatArtifact).filter(models.ChatArtifact.token == token).first()
