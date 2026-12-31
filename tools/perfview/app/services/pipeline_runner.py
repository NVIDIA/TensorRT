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

"""Background task runner for profiling pipelines and perf-agent optimization.

A single daemon thread consumes committed tasks and executes each one in a
spawned child process, so heavy onnx/profiling work never blocks or leaks
memory into the uvicorn workers.
"""
import json
import multiprocessing as mp
import os
import threading
import time
import traceback
from datetime import datetime
from uuid import uuid4
from queue import Queue, Empty as EmptyQueueException
from threading import Event

import onnx
import psutil

from app.core.config import TEMP_DIR, view_folder
from app.core.fileio import LockedFile
from app.services.code_compiler import generate_onnx_from_code
from app.services.subgraph_extract import extract_model_subgraph_in_subprocess
from app.services.profiling_pipeline import ProfilingPipeline


#: Profiling-run states a worker writes last (anything else means running).
PROFILING_TERMINAL_STATUSES = ("success", "error", "terminated")


def write_profiling_status(status_file, status, message, **extra):
    """Write a profiling run's status.json, stamped with the process responsible for the run.

    The owner is the process writing: the uvicorn worker whose in-memory
    queue holds a submitted run, then the spawned worker process that runs
    it. Its pid plus start time (so a recycled pid never counts) tell later
    readers whether anyone can still finish the run.

    Args:
        status_file: Path of the run's status.json.
        status: Run state ("preparing", ..., or a terminal state).
        message: Human-readable status message.
        **extra: Additional keys stored with the status (e.g. files).

    Returns:
        None.
    """
    with LockedFile(status_file, "w") as f:
        json.dump({"status": status, "message": message, "owner_pid": os.getpid(),
                   "owner_started": psutil.Process().create_time(), **extra}, f)


def _profiling_owner_alive(state):
    """Tell whether the process recorded as a run's owner still exists.

    Args:
        state: The decoded status.json.

    Returns:
        True when the owner pid exists with the recorded start time; False
        when it is gone, recycled, or the file carries no owner.
    """
    pid, started = state.get("owner_pid"), state.get("owner_started")
    if not isinstance(pid, int) or not isinstance(started, (int, float)):
        return False
    try:
        return abs(psutil.Process(pid).create_time() - started) < 1.0
    except psutil.Error:
        return False


def fail_unfinished_profiling_run(status_file, message):
    """Mark a profiling run as errored when it is unfinished and its owner process is gone.

    A run's state lives only in its status.json. When the process that owns
    the run died (killed, OOM, server restart) nothing else would ever finish
    the file, and the tab would show the run as active forever: a new run
    would be refused and a forced one would wait for a termination that never
    comes. Check and rewrite happen under one exclusive lock, so a run
    submitted meanwhile (stamped with a live owner) is never overwritten.

    Args:
        status_file: Path of the run's status.json.
        message: Human-readable error message stored in it.

    Returns:
        True when the status was changed to "error", False when it is
        terminal, still owned by a live process, or the file does not exist.
    """
    try:
        with LockedFile(status_file, "r+") as f:
            try:
                state = json.load(f)
            except ValueError:
                # A half-written file of a dead worker is not a terminal state.
                state = {}
            if state.get("status") in PROFILING_TERMINAL_STATUSES or _profiling_owner_alive(state):
                return False
            f.seek(0)
            f.truncate()
            json.dump({"status": "error", "message": message}, f)
            return True
    except FileNotFoundError:
        return False


def repair_view_profiling_runs(view_id):
    """Mark the view's unfinished profiling runs whose owner process is gone as errored.

    Called whenever a view is opened, so runs orphaned by a server restart
    are repaired lazily per view instead of by a startup scan of every view.

    Args:
        view_id: Id of the view whose profiling tabs are checked.

    Returns:
        The number of runs that were marked as errored.
    """
    profiling_folder = os.path.join(view_folder(view_id), "profiling")
    if not os.path.isdir(profiling_folder):
        return 0
    count = 0
    for tab_entry in os.scandir(profiling_folder):
        status_file = os.path.join(tab_entry.path, "status.json")
        if tab_entry.is_dir() and fail_unfinished_profiling_run(
                status_file, "Interrupted: the process running this profiling run no longer exists."):
            count += 1
    return count


class AsyncPipelineRunner(threading.Thread):
    """Daemon thread that runs committed profiling / perf-optimization tasks in spawned child processes."""

    def __init__(self):
        """Initialize the thread with an empty task queue (not started yet)."""
        super().__init__()
        self.task_queue = Queue()

    @staticmethod
    def run_agent_perf_optimization(task_id, view_id, perfview_server, reference_url, onnx_model_path,
                                    select_node_ids, host, port, user,
                                    password, agent_installation_folder, configuration,
                                    startup_script, llm_base_url, llm_model, llm_key):
        """Worker entry: extract the selected subgraph and run the perf agent on a board.

        Executed in a spawned child process. All state lives in the
        agent_tasks database row: every transition is written through the DAO
        and the terminate_requested flag is polled as the stop signal - no
        shared status/control files are involved. select_node_ids are 1-based.

        Args:
            task_id: Unique task identifier (matches the agent_tasks row).
            view_id: Id of the view being optimized (exported to the board).
            perfview_server: This server's URL as the client reached it,
            reference_url: Deep link to the launching view with the selected
                nodes highlighted (exported to the board as
                PERFVIEW_REFERENCE_URL / the {reference_url} placeholder).
                exported to the board so the agent can call back.
            onnx_model_path: Path to the source ONNX model on disk.
            select_node_ids: 1-based node ids to extract (empty selects all).
            host: Board IP address (used only when the configuration's
                mode is "native"; in "remote" mode the agent runs on this
                server and the board comes from the config's remote_device).
            port: Board SSH port (native mode only).
            user: Board SSH user name (native mode only).
            password: Board SSH password (native mode only).
            agent_installation_folder: Remote workspace folder; "{TIME_NOW}"
                is expanded to a timestamp plus 8 hex chars of a UUID so
                concurrent launches never share a workspace.
            configuration: Agent configuration as a JSON string.
            startup_script: User-provided bash startup script executed on the
                board (sources the python env and launches the agent).
            llm_base_url: Base URL of the LLM API endpoint.
            llm_model: LLM model name passed to the agent.
            llm_key: LLM API key passed to the agent.

        Returns:
            None. Failures are recorded on the agent_tasks row as status
            "error" instead of being raised.
        """
        from app.services.perf_agent import agent_run_mode, PerfAgentLocalRunner, PerfAgentOnBoardRunner
        from db.models import SessionLocal
        from db import dao

        # Console capture: remote script output is batched into the task's
        # history log (status "console") for the WHOLE session - the DAO
        # keeps only the newest 500 console entries, so a chatty agent
        # cannot bloat the row.
        console_state = {"buffer": [], "last_flush": 0.0}

        def flush_console():
            """Write the buffered console lines to the task history log.

            Returns:
                None.
            """
            if not console_state["buffer"]:
                return
            lines, console_state["buffer"] = console_state["buffer"], []
            session = SessionLocal()
            try:
                dao.append_agent_task_console(session, task_id, lines)
                session.commit()
            except Exception:
                traceback.print_exc()
                session.rollback()
            finally:
                session.close()

        def console_update(line):
            """Buffer one remote console line for the history log.

            Batches flush every 20 lines or once per second to keep DB
            write pressure low; the DAO retains the newest 500 lines.

            Args:
                line: One line of remote console output.

            Returns:
                None.
            """
            line = line.rstrip("\r\n")
            if line == "":
                return
            console_state["buffer"].append(line)
            now = time.monotonic()
            if len(console_state["buffer"]) >= 20 or now - console_state["last_flush"] >= 1.0:
                console_state["last_flush"] = now
                flush_console()

        def status_update(status, message):
            """Persist a task state transition to the agent_tasks row.

            Flushes any buffered console output first so the log stays in
            order.

            Args:
                status: Status string (preparing/uploading/launching/running/
                    completed/stopped/error).
                message: Human-readable status message; for "running" it is
                    the agent URL, also stored as launched_url.

            Returns:
                None.
            """
            flush_console()
            session = SessionLocal()
            try:
                launched_url = message if status == "running" else None
                dao.update_agent_task(session, task_id, status=status, message=message,
                                      launched_url=launched_url)
                session.commit()
            except Exception:
                traceback.print_exc()
                session.rollback()
            finally:
                session.close()
            print(f"[agent {task_id}] {status}: {message}")

        terminate_event = Event()
        listener_stop_event = Event()

        def listen_terminate_fn():
            """Poll the task row's terminate_requested flag (1s) into terminate_event.

            A missing row also terminates: the session record was deleted, so
            the worker has nothing left to report to and must not keep the
            remote execution alive as an orphan.

            Exits when listener_stop_event or terminate_event is set.

            Returns:
                None.
            """
            while not listener_stop_event.is_set() and not terminate_event.is_set():
                session = SessionLocal()
                try:
                    task = dao.find_agent_task(session, task_id)
                    if task is None or task.terminate_requested:
                        terminate_event.set()
                        reason = "session deleted" if task is None else "termination requested"
                        print(f"[agent {task_id}] {reason}.")
                        break
                except Exception:
                    traceback.print_exc()
                finally:
                    session.close()
                time.sleep(1.0)

        # Timestamp + 8 hex chars of a UUID so concurrent launches (same
        # board, same second) never share a workspace on the board.
        workspace_folder = agent_installation_folder.replace(
            "{TIME_NOW}", f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}")
        local_perf_agent_repo_path = os.path.abspath("depends/perf-agent")

        try:
            # The agent configuration's top-level "mode" (the AGENT's point
            # of view) selects where the startup script runs:
            #   native - agent on the board: upload everything over ssh.
            #   remote - agent on THIS x86 server, driving the board itself
            #            (config remote_device): run the script locally.
            agent_mode = agent_run_mode(configuration)

            status_update("preparing", "Extracting the selected subgraph from the model...")
            bio, filesize, missing_weights = extract_model_subgraph_in_subprocess(onnx_model_path, select_node_ids)
            if len(missing_weights) > 0:
                # Per the owner: weightless models still view and submit
                # normally; the hand-off just warns that profiling may fail.
                status_update("preparing",
                              f"WARNING: the model references external weight file(s) {missing_weights} "
                              f"that PerfView does not have - the uploaded model carries no weights, so "
                              f"profiling may fail.")
            if agent_mode == "remote":
                runner = PerfAgentLocalRunner(
                    bio.getvalue(), workspace_folder, configuration,
                    startup_script, llm_base_url, llm_model, llm_key,
                    perfview_server, view_id, reference_url,
                    local_perf_agent_repo_path)
            else:
                runner = PerfAgentOnBoardRunner(
                    bio.getvalue(), host, port, user, password, workspace_folder,
                    configuration, startup_script, llm_base_url, llm_model, llm_key,
                    perfview_server, view_id, reference_url,
                    TEMP_DIR, local_perf_agent_repo_path)
            del bio
        except Exception as e:
            # Without this, an early failure (bad node ids, unparsable config)
            # left the task displayed as its last state forever.
            traceback.print_exc()
            status_update("error", f"Failed to start the perf agent task: {e}")
            return

        listen_terminate_thread = threading.Thread(target=listen_terminate_fn)
        listen_terminate_thread.start()
        try:
            runner.run(status_update, console_update=console_update, terminate_event=terminate_event)
        except Exception:
            # The runner already reported the failure through status_update.
            traceback.print_exc()
        finally:
            flush_console()
            # On normal completion nothing sets terminate_event; without this
            # the listener thread (and the worker process) never exits.
            listener_stop_event.set()
            listen_terminate_thread.join()
        del runner

    @staticmethod
    def run_profiling(view_id, onnx_path, code, profile_name,
        status_file, control_signal_file,
        view_folder,
        current_profiling_folder, view_profiling_folder, profiling_script,
        internal_console_file
    ):
        """Worker entry: compile the subgraph code into a model and run the profiling pipeline.

        Executed in a spawned child process. Progress goes to status_file, the
        console stream to internal_console_file, and the resulting file list to
        meta.json; a terminate_pipeline flag in control_signal_file stops the run.

        Args:
            view_id: Id of the owning view (identifies the task; not used in
                the function body).
            onnx_path: Path to the source ONNX model on disk.
            code: Subgraph extraction code compiled via generate_onnx_from_code.
            profile_name: Name of the profile run (not used in the function body).
            status_file: JSON file receiving {"status", "message"} updates.
            control_signal_file: JSON file polled for a terminate_pipeline flag.
            view_folder: View folder path (not used in the function body).
            current_profiling_folder: Folder for this run's model.onnx,
                attached/ inputs and meta.json.
            view_profiling_folder: View's profiling folder passed to the
                pipeline for COPY sources.
            profiling_script: The annotated pipeline script text.
            internal_console_file: File receiving the pipeline console stream.

        Returns:
            None. Failures are written to status_file as status "error"
            (or "terminated" when the user stopped the run) instead of being
            raised.
        """
        # Set by the control listener on a user Stop; created before anything can
        # fail so every exit (also an exception) reports a stop as terminated.
        control_terminate_event = Event()
        try:
            attached_folder = os.path.join(current_profiling_folder, "attached")
            profiling_result_file = os.path.join(current_profiling_folder, "meta.json")

            write_profiling_status(status_file, "preparing", "Compiling the subgraph code...")

            # The control file is created (clean) by the router at submit time;
            # resetting it here would drop a Stop click issued before this
            # worker process finished spawning.
            model_proto = onnx.load(onnx_path, load_external_data=False)
            output = generate_onnx_from_code(code, model_proto)
            if output["status"] != "success":
                write_profiling_status(status_file, "error", "Failed to compile the code: " + output["message"])
                return

            profiling_model_path = os.path.join(current_profiling_folder, "model.onnx")
            model = output["model"]
            onnx.save_model(model, profiling_model_path)
            del model, model_proto

            # Tabs created through the API (e.g. by the chat agent) have no
            # attached folder until a file is attached - treat missing as empty.
            os.makedirs(attached_folder, exist_ok=True)
            attached_files = [os.path.join(attached_folder, file) for file in os.listdir(attached_folder)]
            attached_files_full_path = [profiling_model_path] + attached_files
            write_profiling_status(status_file, "preparing", "Pipeline run..")

            def state_update_fn(status, message):
                """Write the pipeline status to status_file.

                Args:
                    status: Status string reported by the pipeline.
                    message: Human-readable status message.

                Returns:
                    None.
                """
                write_profiling_status(status_file, status, message)

            listen_control_signal_running_event = Event()
            internal_console_file_handle = open(internal_console_file, "w")

            def console_update_fn(line):
                """Append one console line to the internal console file and flush.

                Args:
                    line: Console output text to append.

                Returns:
                    None.
                """
                internal_console_file_handle.write(line)
                internal_console_file_handle.flush()

            def listen_control_signal_fn():
                """Poll control_signal_file every 0.5s and set the terminate event.

                Exits when listen_control_signal_running_event is set or a
                terminate_pipeline flag is seen.

                Returns:
                    None.
                """
                while not listen_control_signal_running_event.is_set():
                    try:
                        if os.path.exists(control_signal_file):
                            with LockedFile(control_signal_file, "r") as f:
                                control_signal = json.load(f)

                            if control_signal.get("terminate_pipeline"):
                                control_terminate_event.set()
                                print("Received a terminate pipeline signal.")
                                break
                    except Exception:
                        pass

                    time.sleep(0.5)

            listen_control_signal_thread = threading.Thread(target=listen_control_signal_fn)
            listen_control_signal_thread.start()

            try:
                pipeline = ProfilingPipeline(profiling_script, attached_files_full_path, current_profiling_folder, view_profiling_folder, TEMP_DIR)
                profiling_result = pipeline.run(state_update_fn, console_update_fn, control_terminate_event)
            finally:
                # Tear these down even on failure: a leaked listener thread kept
                # the whole worker process alive forever.
                internal_console_file_handle.close()
                listen_control_signal_running_event.set()
                listen_control_signal_thread.join()

            profiling_result.append(dict(name="console.log", type="plain-text"))
            with LockedFile(profiling_result_file, "w") as f:
                json.dump(dict(profiling_files=profiling_result), f)

            # A non-zero remote script exit is an error even though the
            # output files were still fetched for inspection.
            if control_terminate_event.is_set():
                status, message = "terminated", "terminated."
            elif pipeline.script_return_code != 0:
                status, message = "error", f"The profiling script exited with code {pipeline.script_return_code} (see console.log)."
            else:
                status, message = "success", "done."
            write_profiling_status(status_file, status, message, files=profiling_result)

        except Exception as e:
            traceback.print_exc()
            print(f"Catch a exception: {e}, status_file: {status_file}")
            # A Stop that aborts a step (e.g. kills an upload) surfaces as
            # an exception; it is still the user's stop, not an error.
            if control_terminate_event.is_set():
                write_profiling_status(status_file, "terminated", "terminated.")
            else:
                write_profiling_status(status_file, "error", str(e))

    def stop(self):
        """Ask the runner thread to exit and wait for it.

        Puts a stop command on the task queue and joins the thread.

        Returns:
            None.
        """
        self.task_queue.put(dict(cmd="stop"))
        self.join()

    def run(self):
        """Thread loop: reap finished workers and spawn a child process per queued task.

        Consumes the task queue until a stop command arrives; each task dict
        selects run_profiling or run_agent_perf_optimization by its "task"
        key and is passed as kwargs to a spawned child process.

        Returns:
            None.
        """
        task_runners = {
            "profiling": AsyncPipelineRunner.run_profiling,
            "perf_optimization": AsyncPipelineRunner.run_agent_perf_optimization,
        }
        worker_processes = []  # (process, task) pairs
        while True:
            # Reap finished worker processes. A worker that was killed or
            # crashed (non-zero exit code) cannot finish its task: record it
            # as errored instead of leaving it active forever. A clean exit
            # has written its final state already, and the tab may even hold
            # a newer run by now, so it is left alone.
            for i in range(len(worker_processes) - 1, -1, -1):
                process, task = worker_processes[i]
                if not process.is_alive():
                    print(f"Worker process {process.pid} has been terminated.")
                    process.join()
                    worker_processes.pop(i)
                    if process.exitcode != 0:
                        AsyncPipelineRunner._fail_unfinished_task(
                            task, f"The worker process exited unexpectedly (exit code {process.exitcode}).")

            try:
                # get() already blocks up to 1s, which also paces the reaping above.
                task = self.task_queue.get(timeout=1)
            except EmptyQueueException:
                continue

            if task["cmd"] == "stop":
                break

            run_fn = task_runners.get(task["task"])
            if run_fn is None:
                print(f"Unknown task: {task['task']}")
                continue

            del task["cmd"]
            del task["task"]
            try:
                # spawn keeps the child free of inherited fds/locks from uvicorn workers
                ctx = mp.get_context("spawn")
                worker_process = ctx.Process(target=run_fn, kwargs=task)
                worker_process.start()
                worker_processes.append((worker_process, task))
            except Exception:
                # The runner thread must survive a failed spawn, or every later
                # submission would be accepted and silently never run.
                traceback.print_exc()
                AsyncPipelineRunner._fail_unfinished_task(task, "Failed to start the worker process.")

    @staticmethod
    def _fail_unfinished_task(task, message):
        """Mark a task errored when its worker is gone without finishing it.

        Profiling runs keep their state in their status file, agent tasks in
        the database; a state the worker already finished is kept. Never
        raises: the runner thread must survive any failure here.

        Args:
            task: The task kwargs (status_file for a profiling run, task_id
                for an agent task).
            message: Human-readable error message to record.

        Returns:
            None.
        """
        try:
            if task.get("status_file"):
                fail_unfinished_profiling_run(task["status_file"], message)
            elif task.get("task_id"):
                from db.models import SessionLocal
                from db import dao
                session = SessionLocal()
                try:
                    dao.fail_unfinished_agent_tasks(session, message, task_id=task["task_id"])
                    session.commit()
                finally:
                    session.close()
        except Exception:
            traceback.print_exc()

    def commit_profiling(self, **kwargs):
        """Queue a profiling task; kwargs must match run_profiling's parameters.

        Args:
            **kwargs: Keyword arguments forwarded to run_profiling in the
                worker process.

        Returns:
            None.
        """
        kwargs["cmd"] = "task"
        kwargs["task"] = "profiling"
        self.task_queue.put(kwargs)

    def commit_perf_optimization(self, **kwargs):
        """Queue a perf-optimization task; kwargs must match run_agent_perf_optimization's parameters.

        Args:
            **kwargs: Keyword arguments forwarded to
                run_agent_perf_optimization in the worker process.

        Returns:
            None.
        """
        kwargs["cmd"] = "task"
        kwargs["task"] = "perf_optimization"
        self.task_queue.put(kwargs)


# Shared runner instance; started/stopped by the application lifespan in app.main.
async_pipeline_runner = AsyncPipelineRunner()
