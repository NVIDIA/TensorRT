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

"""Capability HTTP server: the agent core without the LLM harness.

Exposes the rendered system prompts, the named Python execution
environments (which carry ``run_tensorrt_profiling`` and all other built-in
functions inside), and the example store over a localhost HTTP API, so an
external agent harness (e.g. Claude Code) can drive a full optimization
session with its own LLM loop.

The server is ephemeral by design: it binds to localhost, exits after an
idle timeout, and can be stopped explicitly with ``DELETE /server``. It serves exactly one harness
session's lifetime - it is not a shared multi-user service.

Every response is plain text (the consumer is an LLM): documents come back
as raw markdown, structured results as short ``key: value`` lines, errors as
an ``error: ...`` line with the matching HTTP status. Inputs are query
parameters plus a raw text body where the payload IS text (python code,
example content). The server binds to localhost only, no authentication.

===========  ==================================================  =====================================
Method       Path                                                Purpose
===========  ==================================================  =====================================
GET          /healthz                                            liveness probe
POST         /sessions?config_path=..                            create a session (English prompts)
GET          /sessions                                           list sessions
GET          /sessions/{sid}/instructions?role=...               rendered system prompt, raw markdown (MUST-obey)
GET          /sessions/{sid}/envs                                one "env: description" line per environment
POST         /sessions/{sid}/envs/{env}/exec                     body = raw python code; response = raw output (?async=true -> job)
POST         /sessions/{sid}/envs/{env}/clone?description=..     clone (copies the env's variables; 409 while busy)
GET          /sessions/{sid}/jobs/{jid}                          "status: running" or "status: done" + output
DELETE       /sessions/{sid}/envs/{env}                          delete an environment (free memory; 409 while busy)
DELETE       /sessions/{sid}                                     delete the whole session (409 while busy)
GET          /sessions/{sid}/examples                            the <examples> schema block
GET          /sessions/{sid}/examples/{name}                     full example content, raw markdown
POST         /sessions/{sid}/examples?name=..&short_description=..  body = raw content (optional is_trt_specific=true)
DELETE       /server                                             stop the server (409 while execs run, unless ?force=true)
===========  ==================================================  =====================================
"""

import argparse
import asyncio
import json
import os
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime

from perf_agent import repo_path, runtime_state
from perf_agent.config import (
    Configuration,
    parse_profiling_description,
    validate_profiling_config,
)
from perf_agent.definitions import AgentDefinitionManager, format_runtime_environment
from perf_agent.environment import AgentEnvironment
from perf_agent.example_store import ExampleStore
from perf_agent.examples import examples_to_schema
from perf_agent.network import resolve_example_server
from perf_agent.platforms import resolve_platform_suffix

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote

#: Roles an external harness may request instructions for: the harness itself
#: is the entry agent, so it gets the workflow role and the expert it
#: dispatches. Plugin expert roles are excluded: plugin compilation is not
#: reachable through this server, and the prompts say so.
SERVABLE_ROLES = ("onnx-trt-optimization", "onnx-graph-optimization-expert")


class ApiError(Exception):
    """An error that maps directly to an HTTP response.

    Args:
        http_status: HTTP status code to send (400 client / 404 unknown / ...).
        message: Human-readable failure message for the ``error:`` line.
    """

    def __init__(self, http_status: int, message: str):
        super().__init__(message)
        self.http_status = http_status
        self.message = message


class PermissiveToolRegistry(dict):
    """Tool registry that accepts every name.

    Role frontmatter lists built-in tool names; an external harness maps
    those concepts to HTTP endpoints instead, so name validation carries no
    information here.
    """

    def __contains__(self, name) -> bool:
        """Accept every tool name.

        Args:
            name: Tool name from role frontmatter.

        Returns:
            Always True.
        """
        return True

    def __getitem__(self, name) -> dict:
        """Return a minimal stand-in entry for any tool name.

        Args:
            name: Tool name from role frontmatter.

        Returns:
            A dict carrying only the name.
        """
        return {"name": name}


class ServerAgentHandle:
    """Minimal ``runtime_state.agents`` entry for profiling.

    :func:`perf_agent.profiling.run_tensorrt_profiling` resolves the caller's
    :class:`Configuration` through ``runtime_state.agents[agent_name].config``;
    nothing else of the built-in Agent is needed on the server.

    Args:
        config: The session's profiling configuration.
    """

    def __init__(self, config: Configuration):
        self.config = config


class ExecJob:
    """One asynchronous exec request running on a worker thread.

    Attributes:
        job_id: Server-unique id, returned to the client for polling.
        session_id: Session the job belongs to (polling is session-scoped).
        env_name: Environment the code runs in.
        status: ``running`` until the exec finishes (successfully or not),
            then ``done`` - the worker guarantees the terminal state.
        output: The exec output (same format as the synchronous path).
    """

    def __init__(self, job_id: str, session_id: str, env_name: str):
        """Create a job record in the ``running`` state.

        Args:
            job_id: Server-unique id (``job001``, ...).
            session_id: Owning session's id.
            env_name: Environment the code runs in.
        """
        self.job_id = job_id
        self.session_id = session_id
        self.env_name = env_name
        self.status = "running"
        self.output: str | None = None
        self.started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def as_text(self) -> str:
        """Return the poll response: a status line, then the output when done.

        Returns:
            The ``status: running`` block while running, or ``status: done``
            plus the output.
        """
        if self.status != "done":
            return f"status: running\njob_id: {self.job_id}\nenv: {self.env_name}\nstarted_at: {self.started_at}"
        return f"status: done\njob_id: {self.job_id}\n\n{self.output}"


class CapabilitySession:
    """One optimization session: config + environments + prompts.

    What to optimize is not part of the session: the harness passes it to
    the agents in the conversation.

    Args:
        session_id: Server-unique id (``s001``, ``s002``, ...).
        config_path: Profiling config JSON (same schema as the CLI configs).
        sessions_root: Folder that per-session folders are created under.
        example_server: Optional example server address forwarded to the store.
        save_intermediate_models: Keep each profiling run's model weights in
            the session folder instead of deleting them after the run.
    """

    def __init__(
        self,
        session_id: str,
        config_path: str,
        sessions_root: str,
        example_server: str | None,
        save_intermediate_models: bool,
    ):
        if not isinstance(config_path, str) or not config_path:
            raise ApiError(400, "'config_path' must be a non-empty string")
        # A relative request path (e.g. "configs/x.json") resolves against
        # the repository root, independent of where the server was started.
        if not os.path.isabs(config_path):
            config_path = repo_path(config_path)
        if not os.path.isfile(config_path):
            raise ApiError(400, f"profiling config not found: {config_path}")

        # Parse and validate the config before touching the filesystem, so a
        # bad request creates no on-disk session folder.
        with open(config_path, "r") as f:
            try:
                profiling_config = json.load(f)
            except json.JSONDecodeError as error:
                raise ApiError(400, f"profiling config {config_path} is not valid JSON: {error}")
        config_error = validate_profiling_config(profiling_config)
        if config_error is not None:
            raise ApiError(400, config_error)

        self.session_id = session_id
        self.agent_name = f"{session_id}_agent"
        self.profiling_platform, self.tensorrt_version, self.profiling_environment = (
            parse_profiling_description(profiling_config)
        )

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.session_folder = os.path.abspath(os.path.join(sessions_root, f"{timestamp}-capability-{session_id}"))
        self.workspace_folder = os.path.join(self.session_folder, self.agent_name, "workspace")
        self.profiling_folder = os.path.join(self.session_folder, self.agent_name, "profiling")
        os.makedirs(self.workspace_folder, exist_ok=True)
        os.makedirs(self.profiling_folder, exist_ok=True)

        self.config = Configuration(
            api_base="",
            api_key="",
            model="",
            session_agent_id=self.agent_name,
            session_folder=self.session_folder,
            profiling_folder=self.profiling_folder,
            workspace_folder=self.workspace_folder,
            profiling_config=profiling_config,
            profiling_environment=self.profiling_environment,
            timing_cache_file=os.path.join(self.session_folder, self.agent_name, "model_baseline.timingCache"),
            platform_suffix=resolve_platform_suffix(self.profiling_platform, self.tensorrt_version),
            save_intermediate_models=save_intermediate_models,
        )

        #: Environments owned by this session, each with its exec lock.
        self.env_locks: dict[str, threading.Lock] = {}
        #: Guards env_locks membership (insert/remove/iteration snapshots).
        self._registry_lock = threading.Lock()

        # Everything past this point registers process-global state; the
        # session owns its own teardown, so a failed construction releases
        # whatever was already registered instead of leaking it.
        runtime_state.agents[self.agent_name] = ServerAgentHandle(self.config)
        try:
            self.example_store = ExampleStore(
                examples_folder=self.config.examples_folder,
                profiling_platform=self.profiling_platform,
                tensorrt_version=self.tensorrt_version,
                example_server=example_server,
            )
            self.example_store.load()

            self.definition_manager = AgentDefinitionManager(
                tensorrt_version=self.tensorrt_version,
                examples_mapping=self.example_store.mapping,
                mode_specific_prefix=self.workspace_folder,
                all_tools=PermissiveToolRegistry(),
                platform_suffix=self.config.platform_suffix,
                harness="server",
            )

            environment = AgentEnvironment(
                description="Initial state environment", parent_env=None
            )
            self.add_env(environment.name)
            self.initial_env = environment.name
        except BaseException:
            self.release()
            raise

    def render_instructions(self, role: str) -> str:
        """Render a role's system prompt plus this session's runtime block.

        Args:
            role: One of :data:`SERVABLE_ROLES`.

        Returns:
            The full instructions text the harness agent must obey.
        """
        if role not in SERVABLE_ROLES:
            raise ApiError(400, f"role must be one of {SERVABLE_ROLES}")
        if self.definition_manager.agent_definitions[role]["tier"] == "expert":
            # Subagents work in the environment their task description names;
            # declaring the baseline as THEIR operating environment (the
            # master's line below) would license rewrites of the shared
            # baseline model.
            env_line = (
                f"- Your operating environment is the one named in your task description; "
                f"{self.initial_env} is the session's baseline environment - do not modify it unless your task says so"
            )
        else:
            env_line = f"- The major operating environment name is: {self.initial_env}"
        content = self.definition_manager.get_agent_definition(role)["content"]
        return content + format_runtime_environment(
            [
                env_line,
                f"- Your current agent name is: {self.agent_name} (pass it as `agent_name` to `run_tensorrt_profiling`)",
                f"- Your current workspace directory is: {self.workspace_folder}",
                f"- Running mode: capability server (session id: {self.session_id})",
            ],
            self.profiling_environment,
        )

    def get_env_lock(self, env_name: str) -> threading.Lock:
        """Return the exec lock of one of this session's environments.

        Args:
            env_name: Environment name; must belong to this session.

        Returns:
            The environment's exec lock.
        """
        with self._registry_lock:
            lock = self.env_locks.get(env_name)
        if lock is None:
            raise ApiError(404, f"environment {env_name} not found in session {self.session_id}")
        return lock

    def add_env(self, env_name: str) -> None:
        """Register a new environment (with a fresh exec lock) in the session.

        Args:
            env_name: Name of an environment this session now owns.
        """
        with self._registry_lock:
            self.env_locks[env_name] = threading.Lock()

    def remove_env(self, env_name: str) -> bool:
        """Unregister an environment and free its memory.

        Call while HOLDING the environment's exec lock, so waiters observe
        the removal the moment they acquire the lock.

        Args:
            env_name: Environment to remove.

        Returns:
            True when the environment belonged to the session, else False.
        """
        with self._registry_lock:
            if env_name not in self.env_locks:
                return False
            del self.env_locks[env_name]
        environment = AgentEnvironment.environments.get(env_name)
        if environment is not None:
            environment.dispose()
        return True

    def resolve_env(self, env_name: str) -> AgentEnvironment | None:
        """Return a still-owned environment object, or None when deleted.

        Call while HOLDING the environment's exec lock: deletion happens
        under that lock, so the answer cannot change during the exec.

        Args:
            env_name: Environment name to resolve.

        Returns:
            The environment, or ``None`` when it no longer belongs to the
            session.
        """
        with self._registry_lock:
            if env_name not in self.env_locks:
                return None
        return AgentEnvironment.environments.get(env_name)

    def env_names(self) -> list[str]:
        """Return a sorted snapshot of this session's environment names."""
        with self._registry_lock:
            return sorted(self.env_locks)

    def acquire_all_env_locks(self) -> list[threading.Lock]:
        """Try-acquire every environment's exec lock (for session deletion).

        Returns:
            The acquired locks (release them when done).

        Raises:
            ApiError: 409 when code is executing in any environment; nothing
                stays acquired in that case.
        """
        with self._registry_lock:
            acquired = []
            for env_name, lock in self.env_locks.items():
                if lock.acquire(blocking=False):
                    acquired.append(lock)
                    continue
                for held in acquired:
                    held.release()
                raise ApiError(409, f"code is still executing in {env_name}")
            return acquired

    def describe(self) -> str:
        """Return the session summary as ``key: value`` lines."""
        return "\n".join(
            [
                f"session_id: {self.session_id}",
                f"agent_name: {self.agent_name}",
                f"platform: {self.profiling_platform}",
                f"tensorrt_version: {self.tensorrt_version}",
                f"platform_family: {self.config.platform_suffix}",
                f"initial_env: {self.initial_env}",
                f"envs: {', '.join(self.env_names())}",
                f"session_folder: {self.session_folder}",
                f"workspace_folder: {self.workspace_folder}",
                f"examples_loaded: {len(self.example_store.mapping)}",
                f"instructions_roles: {', '.join(SERVABLE_ROLES)}",
            ]
        )

    def release(self) -> None:
        """Free every environment of this session and unregister the agent.

        Safe on a partially constructed session; disposing the environments
        clears their namespaces so the models free by reference counting.
        """
        with self._registry_lock:
            env_names = list(self.env_locks)
            self.env_locks.clear()
        for env_name in env_names:
            environment = AgentEnvironment.environments.get(env_name)
            if environment is not None:
                environment.dispose()
        runtime_state.agents.pop(self.agent_name, None)


class CapabilityServer:
    """Session/job registries and all endpoint business logic."""

    def __init__(self, sessions_root: str, example_server: str | None, save_intermediate_models: bool):
        """Create an empty server core.

        Args:
            sessions_root: Folder that per-session folders are created under.
            example_server: Optional example server address for all sessions.
            save_intermediate_models: Keep profiled model weights in every
                session folder instead of deleting them after each run.
        """
        self.sessions_root = sessions_root
        self.example_server = example_server
        self.save_intermediate_models = save_intermediate_models
        self.sessions: dict[str, CapabilitySession] = {}
        self.jobs: dict[str, ExecJob] = {}
        self._lock = threading.Lock()
        self._session_counter = 0
        self._job_counter = 0
        self.last_activity = time.time()
        #: Number of exec requests currently running (sync or async); the
        #: idle watchdog treats a busy server as active.
        self.active_execs = 0
        #: Set by DELETE /server; the main thread shuts the HTTP server down.
        self.shutdown_requested = threading.Event()

    # ------------------------------------------------------------------
    # Registry helpers
    # ------------------------------------------------------------------

    def touch(self) -> None:
        """Record request activity for the idle-timeout watchdog."""
        self.last_activity = time.time()

    def get_session(self, session_id: str) -> CapabilitySession:
        """Return a session by id or raise 404.

        Args:
            session_id: Session id from the URL.
        """
        session = self.sessions.get(session_id)
        if session is None:
            raise ApiError(404, f"session {session_id} not found")
        return session

    # ------------------------------------------------------------------
    # Endpoint logic
    # ------------------------------------------------------------------

    def create_session(self, query: dict) -> str:
        """Create a session from a small JSON body or query parameters.

        Args:
            query: ``config_path`` (required).
                The route handler merges a JSON body into this dict first
                (body values win), so both input styles work.

        Returns:
            The session summary as ``key: value`` lines.
        """
        with self._lock:
            self._session_counter += 1
            session_id = f"s{self._session_counter:03d}"
        # A failed construction cleans up after itself (the session owns its
        # teardown), so nothing global is left behind on error.
        session = CapabilitySession(
            session_id=session_id,
            config_path=query.get("config_path", ""),
            sessions_root=self.sessions_root,
            example_server=self.example_server,
            save_intermediate_models=self.save_intermediate_models,
        )
        with self._lock:
            self.sessions[session_id] = session
        return session.describe()

    def delete_session(self, session_id: str) -> str:
        """Delete a session and free all memory it holds (409 when busy).

        Args:
            session_id: Session id from the URL.

        Returns:
            A one-line confirmation.
        """
        session = self.get_session(session_id)
        # Holding every env lock makes the busy check and the deletion one
        # atomic step: an exec queued behind a lock re-resolves the
        # environment after acquiring it and observes the removal.
        locks = session.acquire_all_env_locks()
        try:
            session.release()
        finally:
            for lock in locks:
                lock.release()
        with self._lock:
            self.sessions.pop(session_id, None)
            # The session's job history goes with it.
            for job_id in [job_id for job_id, job in self.jobs.items() if job.session_id == session_id]:
                del self.jobs[job_id]
        return f"deleted session {session_id} and all its environments"

    def exec_code(self, session_id: str, env_name: str, code: str, is_async: bool) -> str:
        """Execute python code in an environment, synchronously or as a job.

        Args:
            session_id: Session id from the URL.
            env_name: Environment name from the URL.
            code: The python source, exactly as sent in the raw request body.
            is_async: Return a pollable job instead of holding the connection
                open - meant for long-running code such as profiling.

        Returns:
            The raw exec output for the synchronous path, or the job status
            lines for the asynchronous path.
        """
        session = self.get_session(session_id)
        lock = session.get_env_lock(env_name)
        if not code.strip():
            raise ApiError(400, "the request body must be the (non-empty) python code to execute")

        if not is_async:
            with self._track_exec(), lock:
                # Resolved under the lock: deletion also happens under it,
                # so the environment cannot disappear during the exec.
                environment = session.resolve_env(env_name)
                if environment is None:
                    raise ApiError(404, f"environment {env_name} no longer exists")
                return environment.execute_python_code(code)

        with self._lock:
            self._job_counter += 1
            job = ExecJob(f"job{self._job_counter:03d}", session_id, env_name)
            self.jobs[job.job_id] = job

        def worker() -> None:
            """Run the exec under the env lock and always publish a result.

            The job MUST reach ``status: done`` no matter what happens, or
            the polling harness would wait forever.
            """
            try:
                with self._track_exec(), lock:
                    environment = session.resolve_env(env_name)
                    if environment is None:
                        job.output = f"error: environment {env_name} was deleted before the job ran"
                    else:
                        job.output = environment.execute_python_code(code)
            except BaseException as error:  # noqa: BLE001 - terminal state is mandatory
                job.output = f"error: {type(error).__name__}: {error}"
            finally:
                job.status = "done"

        threading.Thread(target=worker, name=f"exec-{job.job_id}", daemon=True).start()
        return job.as_text()

    def get_job(self, session_id: str, job_id: str) -> str:
        """Poll an async exec job of the given session.

        Args:
            session_id: Session id from the URL; the job must belong to it.
            job_id: Job id returned by the async exec call.

        Returns:
            The job's status block (plus the output once done).
        """
        self.get_session(session_id)
        job = self.jobs.get(job_id)
        if job is None or job.session_id != session_id:
            raise ApiError(404, f"job {job_id} not found in session {session_id}")
        return job.as_text()

    def list_sessions(self) -> str:
        """List all sessions' summaries, blank-line separated.

        Returns:
            The summaries, or ``no sessions`` when empty.
        """
        with self._lock:
            sessions = list(self.sessions.values())
        return "\n\n".join(session.describe() for session in sessions) or "no sessions"

    def clone_env(self, session_id: str, env_name: str, query: dict) -> str:
        """Clone an environment (copies its variables).

        Args:
            session_id: Session id from the URL.
            env_name: Source environment name; 409 while code is executing
                there (the copy must not race a mutation).
            query: Optional ``description``.

        Returns:
            ``cloned <src> -> <new>``, plus a ``shared_not_copied: ...`` line
            for variables that could not be deep-copied and are shared.
        """
        session = self.get_session(session_id)
        lock = session.get_env_lock(env_name)
        # Deep-copying the model while an exec mutates it would produce a
        # silently inconsistent clone, so the copy holds the exec lock.
        if not lock.acquire(blocking=False):
            raise ApiError(409, f"code is still executing in {env_name}")
        try:
            if session.resolve_env(env_name) is None:
                raise ApiError(404, f"environment {env_name} no longer exists")
            new_env, shared = asyncio.run(
                AgentEnvironment.clone(
                    name=env_name,
                    description=query.get("description", f"clone of {env_name}"),
                )
            )
        finally:
            lock.release()
        session.add_env(new_env.name)
        if shared:
            return f"cloned {env_name} -> {new_env.name}\nshared_not_copied: {', '.join(shared)}"
        return f"cloned {env_name} -> {new_env.name}"

    def delete_env(self, session_id: str, env_name: str) -> str:
        """Delete one environment and free its memory (409 when busy).

        Args:
            session_id: Session id from the URL.
            env_name: Environment to delete; must belong to the session.

        Returns:
            A confirmation naming the remaining environments.
        """
        session = self.get_session(session_id)
        lock = session.get_env_lock(env_name)
        # Removal happens while HOLDING the exec lock, so it is atomic with
        # the busy check and visible to any exec queued behind the lock.
        if not lock.acquire(blocking=False):
            raise ApiError(409, f"code is still executing in {env_name}")
        try:
            if not session.remove_env(env_name):
                raise ApiError(404, f"environment {env_name} not found in session {session_id}")
        finally:
            lock.release()
        remaining = ", ".join(session.env_names()) or "none"
        return f"deleted {env_name}; remaining environments: {remaining}"

    def list_envs(self, session_id: str) -> str:
        """List a session's environments, one ``name: description`` line each.

        Args:
            session_id: Session id from the URL.

        Returns:
            The listing, or ``no environments`` when empty.
        """
        session = self.get_session(session_id)
        lines = []
        for name in session.env_names():
            environment = AgentEnvironment.environments.get(name)
            lines.append(f"{name}: {getattr(environment, 'description', '')}")
        return "\n".join(lines) or "no environments"

    def list_examples(self, session_id: str) -> str:
        """Return the example schema block (same format the prompts embed).

        Args:
            session_id: Session id from the URL.

        Returns:
            The ``<examples>`` schema block.
        """
        session = self.get_session(session_id)
        return examples_to_schema(session.example_store.mapping)

    def get_example(self, session_id: str, name: str) -> str:
        """Return one example's full content by name (raw markdown).

        Args:
            session_id: Session id from the URL.
            name: Full (timestamped) example name.

        Returns:
            The example's markdown content.
        """
        session = self.get_session(session_id)
        content = session.example_store.get_content(name)
        if content is None:
            raise ApiError(404, f"example {name} not found")
        return content

    def write_example(self, session_id: str, content: str, query: dict) -> str:
        """Store a new example through the session's example store.

        Args:
            session_id: Session id from the URL.
            content: The full example body, exactly as sent in the raw
                request body.
            query: Query parameters ``name``, ``short_description`` and the
                optional ``is_trt_specific`` (true/false, default false).

        Returns:
            ``stored example: <full_timestamped_name>``.
        """
        session = self.get_session(session_id)
        for key in ("name", "short_description"):
            if not query.get(key, "").strip():
                raise ApiError(400, f"query parameter '{key}' is required")
        if not content.strip():
            raise ApiError(400, "the request body must be the (non-empty) example content")
        full_name = session.example_store.write(
            query.get("is_trt_specific", "").lower() == "true", query["name"], query["short_description"], content
        )
        return f"stored example: {full_name}"

    def request_shutdown(self, force: bool) -> str:
        """Ask the server to stop (409 while execs run, unless forced).

        Args:
            force: Stop even while code is executing (the run is lost).

        Returns:
            ``stopping``.
        """
        with self._lock:
            running = self.active_execs
        if running > 0 and not force:
            raise ApiError(409, f"{running} exec(s) still running - retry when they finish or use ?force=true")
        self.shutdown_requested.set()
        return "stopping"

    @contextmanager
    def _track_exec(self):
        """Count a running exec so the idle watchdog treats it as activity.

        Yields:
            Nothing; the counter is decremented (and activity recorded) on
            exit.
        """
        with self._lock:
            self.active_execs += 1
        try:
            yield
        finally:
            with self._lock:
                self.active_execs -= 1
            self.touch()


class _RequestHandler(BaseHTTPRequestHandler):
    """Routes HTTP requests to :class:`CapabilityServer` methods."""

    #: (method, compiled path regex, handler name, body kind) routing table.
    #: Body kinds: None (no body), "json" (parsed dict), "raw" (utf-8 text -
    #: used where the payload IS text, so harnesses never JSON-escape code).
    ROUTES = [
        ("GET", re.compile(r"^/healthz$"), "route_healthz", None),
        ("POST", re.compile(r"^/sessions$"), "route_create_session", "json"),
        ("GET", re.compile(r"^/sessions$"), "route_list_sessions", None),
        ("GET", re.compile(r"^/sessions/(?P<sid>[^/]+)/instructions$"), "route_instructions", None),
        ("GET", re.compile(r"^/sessions/(?P<sid>[^/]+)/envs$"), "route_list_envs", None),
        ("POST", re.compile(r"^/sessions/(?P<sid>[^/]+)/envs/(?P<env>[^/]+)/exec$"), "route_exec", "raw"),
        ("POST", re.compile(r"^/sessions/(?P<sid>[^/]+)/envs/(?P<env>[^/]+)/clone$"), "route_clone", None),
        ("DELETE", re.compile(r"^/sessions/(?P<sid>[^/]+)/envs/(?P<env>[^/]+)$"), "route_delete_env", None),
        ("GET", re.compile(r"^/sessions/(?P<sid>[^/]+)/jobs/(?P<jid>[^/]+)$"), "route_get_job", None),
        ("GET", re.compile(r"^/sessions/(?P<sid>[^/]+)/examples$"), "route_list_examples", None),
        ("GET", re.compile(r"^/sessions/(?P<sid>[^/]+)/examples/(?P<name>[^/]+)$"), "route_get_example", None),
        ("POST", re.compile(r"^/sessions/(?P<sid>[^/]+)/examples$"), "route_write_example", "raw"),
        ("DELETE", re.compile(r"^/sessions/(?P<sid>[^/]+)$"), "route_delete_session", None),
        ("DELETE", re.compile(r"^/server$"), "route_stop_server", None),
    ]

    # Injected by serve(): the business core.
    core: CapabilityServer = None

    def log_message(self, fmt: str, *args) -> None:
        """Log one concise line per request (overrides the noisy default).

        Args:
            fmt: printf-style format string from BaseHTTPRequestHandler.
            args: Its format arguments.
        """
        print(f"[capability-server] {self.address_string()} {fmt % args}", flush=True)

    def _send_text(self, http_status: int, text: str) -> None:
        """Send a plain-text response (every endpoint replies in text).

        A client that disconnected before the response (e.g. a curl timeout
        on a long synchronous exec) is logged and ignored - the work is
        already done and one dead socket must not raise through the handler.

        Args:
            http_status: HTTP status code.
            text: The response body, sent verbatim.
        """
        body = text.encode("utf-8")
        try:
            self.send_response(http_status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            self.log_message("client disconnected before the %s response was sent", http_status)

    def _read_body(self, body_kind: str):
        """Read and decode the request body per the route's body kind.

        Args:
            body_kind: ``"raw"`` (utf-8 text) or ``"json"`` (parsed dict).

        Returns:
            The decoded body.

        Raises:
            ApiError: 400 on an unreadable length header, an unsupported
                chunked body, or invalid JSON.
        """
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            raise ApiError(400, "chunked request bodies are not supported - send a Content-Length")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError(400, "invalid Content-Length header")
        raw = self.rfile.read(length)
        if body_kind == "raw":
            return raw.decode("utf-8", errors="replace")
        try:
            return json.loads(raw or b"{}")
        except json.JSONDecodeError:
            raise ApiError(400, "request body is not valid JSON")

    def _dispatch(self, method: str) -> None:
        """Match the request against ROUTES, run the handler, send the reply.

        Args:
            method: HTTP method of the incoming request.
        """
        path, _, query_string = self.path.partition("?")
        query = {k: v[-1] for k, v in parse_qs(query_string).items()}
        for route_method, pattern, handler_name, body_kind in self.ROUTES:
            if route_method != method:
                continue
            match = pattern.match(path)
            if match is None:
                continue

            self.core.touch()

            # Path segments arrive percent-encoded; decode them so names
            # round-trip (query parameters are decoded by parse_qs already).
            params = {key: unquote(value) for key, value in match.groupdict().items()}
            try:
                body = self._read_body(body_kind) if body_kind is not None else None
                self._send_text(200, getattr(self, handler_name)(params, body, query))
            except ApiError as error:
                self._send_text(error.http_status, f"error: {error.message}")
            except Exception as error:  # noqa: BLE001 - report crashes as plain 500s
                self._send_text(500, f"error: {type(error).__name__}: {error}")
            return
        self._send_text(404, f"error: no route for {method} {path}")

    # HTTP verb entry points -------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler naming
        """Handle GET requests."""
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        """Handle POST requests."""
        self._dispatch("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        """Handle DELETE requests."""
        self._dispatch("DELETE")

    # Route handlers: thin transport shims over CapabilityServer methods.
    # Shared signature - Args: params (decoded path segments), body (decoded
    # request body or None), query (decoded query parameters); Returns: the
    # plain-text response body.
    def route_healthz(self, params: dict, body, query: dict) -> str:
        """Liveness probe (see class docstring for the shared signature)."""
        return f"alive; sessions: {len(self.core.sessions)}"

    def route_create_session(self, params: dict, body, query: dict) -> str:
        """Create a session from query params and/or a small JSON body."""
        if isinstance(body, dict):
            query = {**query, **body}
        return self.core.create_session(query)

    def route_list_sessions(self, params: dict, body, query: dict) -> str:
        """List all sessions' summaries."""
        return self.core.list_sessions()

    def route_instructions(self, params: dict, body, query: dict) -> str:
        """Return the rendered instructions (raw markdown; default role: the workflow role)."""
        role = query.get("role", SERVABLE_ROLES[0])
        session = self.core.get_session(params["sid"])
        return session.render_instructions(role)

    def route_list_envs(self, params: dict, body, query: dict) -> str:
        """List a session's environments."""
        return self.core.list_envs(params["sid"])

    def route_exec(self, params: dict, body, query: dict) -> str:
        """Execute python code (the raw request body) in an environment."""
        return self.core.exec_code(params["sid"], params["env"], body, query.get("async", "").lower() == "true")

    def route_clone(self, params: dict, body, query: dict) -> str:
        """Clone an environment (query params)."""
        return self.core.clone_env(params["sid"], params["env"], query)

    def route_delete_env(self, params: dict, body, query: dict) -> str:
        """Delete an environment."""
        return self.core.delete_env(params["sid"], params["env"])

    def route_get_job(self, params: dict, body, query: dict) -> str:
        """Poll an async exec job."""
        return self.core.get_job(params["sid"], params["jid"])

    def route_list_examples(self, params: dict, body, query: dict) -> str:
        """Return the example schema block."""
        return self.core.list_examples(params["sid"])

    def route_get_example(self, params: dict, body, query: dict) -> str:
        """Return one example's content (raw markdown)."""
        return self.core.get_example(params["sid"], params["name"])

    def route_write_example(self, params: dict, body, query: dict) -> str:
        """Store a new example (raw body = content, metadata in the query)."""
        return self.core.write_example(params["sid"], body, query)

    def route_delete_session(self, params: dict, body, query: dict) -> str:
        """Delete a session."""
        return self.core.delete_session(params["sid"])

    def route_stop_server(self, params: dict, body, query: dict) -> str:
        """Request server shutdown (409 while execs run, unless ?force=true)."""
        return self.core.request_shutdown(query.get("force", "").lower() == "true")


def serve(
    host: str,
    port: int,
    idle_timeout: float,
    sessions_root: str,
    example_server: str | None,
    save_intermediate_models: bool,
) -> None:
    """Run the capability server until stopped or idle for too long.

    Prints ``base_url: ...`` to stdout once the socket is bound, so a
    driving harness can parse the connection details.

    Args:
        host: Bind address (keep the localhost default; there is no
            authentication layer).
        port: TCP port; ``0`` picks a free port.
        idle_timeout: Seconds without requests or running work after which
            the server exits on its own.
        sessions_root: Folder that per-session folders are created under.
        example_server: Optional example server address for all sessions.
        save_intermediate_models: Keep profiled model weights in the session
            folders instead of deleting them after each run.
    """
    core = CapabilityServer(
        sessions_root=sessions_root,
        example_server=example_server,
        save_intermediate_models=save_intermediate_models,
    )
    handler = type("BoundHandler", (_RequestHandler,), {"core": core})
    httpd = ThreadingHTTPServer((host, port), handler)
    # A handler thread stuck in a long exec must not block shutdown.
    httpd.daemon_threads = True
    base_url = f"http://{host}:{httpd.server_address[1]}"
    print(f"base_url: {base_url}\nidle_timeout: {idle_timeout:.0f}", flush=True)

    def watchdog() -> None:
        """Shut the HTTP server down on stop request or idle timeout.

        Running execs (sync or async) count as activity, so a long profiling
        run cannot idle the server to death.
        """
        while not core.shutdown_requested.wait(timeout=5):
            if core.active_execs > 0:
                core.touch()
            if time.time() - core.last_activity > idle_timeout:
                print(f"[capability-server] idle for more than {idle_timeout:.0f}s - shutting down", flush=True)
                break
        httpd.shutdown()

    threading.Thread(target=watchdog, name="idle-watchdog", daemon=True).start()
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        print("[capability-server] stopped", flush=True)


def main() -> None:
    """CLI entry point: parse arguments and run the server."""
    parser = argparse.ArgumentParser(description="Perf Agent capability server (agent core without the LLM harness).")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind address (keep localhost; there is no auth).")
    parser.add_argument("--port", type=int, default=0, help="TCP port; 0 picks a free port.")
    parser.add_argument("--idle-timeout", type=float, default=3600, help="Exit after this many seconds without requests.")
    parser.add_argument(
        "--sessions-root",
        type=str,
        default=None,
        help="Folder for per-session data (default: sessions/ under the repository root).",
    )
    parser.add_argument(
        "--example-server",
        type=str,
        default=os.getenv("AGENT_EXAMPLE_SERVER"),
        help="Optional example server address (host:port, or 'discover' for UDP discovery); "
        "defaults to the AGENT_EXAMPLE_SERVER environment variable.",
    )
    parser.add_argument(
        "--save-intermediate-models",
        action="store_true",
        help="Keep every profiled model's weights (model.data) in the session folders. By default they are "
        "deleted once each profiling run finishes; the graph-only model.onnx is always kept.",
    )
    args = parser.parse_args()
    if not os.path.isdir(repo_path("agents")):
        # No preflight runs in this mode; fail at startup with a clear
        # message instead of a 500 on the first session request.
        raise SystemExit(f"agents/ not found under {repo_path()} - run from a repository checkout (pip install -e .)")
    # An explicitly passed sessions root resolves against the caller's cwd;
    # the default lands under the repository root, matching the built-in
    # frontends. Bundled resources are addressed absolutely via repo_path.
    args.sessions_root = os.path.abspath(args.sessions_root) if args.sessions_root else repo_path("sessions")
    # Same semantics as the built-in frontends: empty disables the store,
    # "discover" locates the server via UDP broadcast.
    args.example_server = resolve_example_server(args.example_server)
    serve(args.host, args.port, args.idle_timeout, args.sessions_root, args.example_server, args.save_intermediate_models)


if __name__ == "__main__":
    main()
