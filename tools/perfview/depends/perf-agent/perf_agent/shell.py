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

"""Monitored subprocess execution.

Profiling commands (trtexec, ssh/scp) can hang or need to be aborted when the
user interrupts the chat. Every command started here:

* runs in its own session (process group) so the whole tree can be killed;
* is watched by a :class:`ProcessMonitor` thread that kills it on timeout or
  when its terminate event is set;
* is registered process-wide so :func:`kill_all_tracked_processes` can clean
  up on Ctrl-C, and :func:`terminate_last_shell` can abort the most recent
  command on user interrupt.
"""

import os
import re
import shlex
import signal
import tempfile
import time
from dataclasses import dataclass
from subprocess import DEVNULL, PIPE, STDOUT, Popen
from threading import Event, Lock, Thread

from perf_agent.console import info_print

# PIDs of currently running monitored commands (own process groups).
_tracked_process_ids: set[int] = set()
_tracked_process_ids_lock = Lock()

# Terminate event of the most recently started command, used to abort it
# when the user interrupts the chat.
_last_terminate_event: Event | None = None
_last_terminate_event_lock = Lock()


def terminate_last_shell() -> None:
    """Request termination of the most recently started monitored command."""
    with _last_terminate_event_lock:
        if _last_terminate_event is not None:
            _last_terminate_event.set()


def kill_all_tracked_processes() -> None:
    """Force-kill every process group started by :func:`run_monitored_command`.

    Intended for the Ctrl-C handler; errors for already-dead groups are ignored.
    """
    with _tracked_process_ids_lock:
        process_ids = list(_tracked_process_ids)

    for process_id in process_ids:
        try:
            os.killpg(os.getpgid(process_id), signal.SIGKILL)
        except Exception:
            pass


#: Seconds between SIGTERM and SIGKILL when stopping a process group.
GRACEFUL_KILL_TIMEOUT_SECONDS = 3.0


def terminate_process_group(pid: int, grace_seconds: float = GRACEFUL_KILL_TIMEOUT_SECONDS) -> None:
    """Stop a process group: SIGTERM first, SIGKILL after a grace period.

    The graceful phase matters for ssh clients in particular: a SIGTERM'd ssh
    closes the connection, which lets the remote sshd signal the remote
    command immediately, whereas a SIGKILL'd ssh leaves the remote side
    running until the TCP connection times out.
    """
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return

    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return

    deadline = time.time() + grace_seconds
    while time.time() < deadline:
        try:
            os.killpg(pgid, 0)  # probe: raises when the whole group is gone
        except ProcessLookupError:
            return
        time.sleep(0.1)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class ProcessMonitor(Thread):
    """Watchdog thread that kills a monitored process on timeout or terminate.

    The monitor starts immediately on construction. Register the process to
    watch via :meth:`monitoring`; when ``terminate_event`` is set, the process
    group is stopped (SIGTERM, then SIGKILL after a grace period). When
    ``timeout`` elapses first, the monitor sets both its own timeout flag and
    ``terminate_event``.
    """

    POLL_INTERVAL_SECONDS = 0.1

    def __init__(self, terminate_event: Event, timeout: float = 300.0):
        super().__init__()
        self.terminate_event = terminate_event
        self.stop_flag = Event()
        self.current_task: tuple[int, str] | None = None
        self.current_lock = Lock()
        self.timeout = timeout
        self.is_timeout = Event()
        self.start()

    def monitoring(self, process_id: int, command: str) -> None:
        """Register the process (group leader pid) and command to watch."""
        with self.current_lock:
            self.current_task = process_id, command

    def is_running(self) -> bool:
        return not self.stop_flag.is_set()

    def terminate(self) -> None:
        """Stop the monitor thread and wait for it to exit."""
        self.stop_flag.set()
        self.join()

    def is_task_timeout(self) -> bool:
        return self.is_timeout.is_set()

    def run(self) -> None:
        start_time = time.time()
        while self.is_running():
            if self.terminate_event.is_set():
                with self.current_lock:
                    if self.current_task is None:
                        break
                    pid, command = self.current_task

                terminate_process_group(pid)
                info_print(f"Killed task because its terminate event was set. Command: {command}")
                break

            if not self.is_timeout.is_set() and time.time() - start_time > self.timeout:
                self.is_timeout.set()
                self.terminate_event.set()
                info_print(f"Timeout: {self.timeout} seconds. Killing the process.")

            time.sleep(self.POLL_INTERVAL_SECONDS)


@dataclass
class CommandResult:
    """Outcome of :func:`run_monitored_command`."""

    success: bool
    error_message: str
    timed_out: bool
    timeout: float


def run_monitored_command(
    command: str,
    envars: dict | None = None,
    timeout: float = 300.0,
    cwd: str | None = None,
    raise_error_if_timeout_or_error: bool = False,
) -> CommandResult:
    """Run a shell command under a :class:`ProcessMonitor` watchdog.

    Args:
        command: Shell command line (executed with ``shell=True``).
        envars: Environment for the child; ``None`` inherits the parent's.
        timeout: Maximum runtime in seconds before the process group is killed.
        cwd: Working directory for the command.
        raise_error_if_timeout_or_error: When ``True``, raise ``RuntimeError``
            on interrupt / timeout / non-zero exit instead of returning.

    Returns:
        A :class:`CommandResult`. Stdout/stderr are not captured here; commands
        that need logs should redirect them to files themselves.
    """
    terminate_event = Event()

    global _last_terminate_event
    with _last_terminate_event_lock:
        _last_terminate_event = terminate_event

    monitor = ProcessMonitor(terminate_event, timeout)
    success = True
    error_message = ""
    with Popen(
        command,
        shell=True,
        # Never inherit the terminal's stdin: child processes (ssh, trtexec,
        # ...) would otherwise race the persistent input prompt for keyboard
        # bytes and silently swallow what the user types.
        stdin=DEVNULL,
        stdout=PIPE,
        stderr=STDOUT,
        env=envars,
        universal_newlines=True,
        bufsize=0,
        encoding="utf-8",
        text=True,
        cwd=cwd,
        start_new_session=True,
    ) as process:
        with _tracked_process_ids_lock:
            _tracked_process_ids.add(process.pid)

        monitor.monitoring(process.pid, command)
        while monitor.is_running():
            return_code = process.poll()
            if return_code is not None:
                if return_code != 0:
                    success = False
                    error_message = f"Failed to run command: {command}, code: {return_code}"
                break
            time.sleep(ProcessMonitor.POLL_INTERVAL_SECONDS)
    monitor.terminate()

    with _tracked_process_ids_lock:
        _tracked_process_ids.discard(process.pid)

    with _last_terminate_event_lock:
        _last_terminate_event = None

    if raise_error_if_timeout_or_error:
        if terminate_event.is_set() and not monitor.is_task_timeout():
            raise RuntimeError(
                f"Command terminated by the terminate event. Error message: {error_message}"
            )
        if monitor.is_task_timeout():
            raise RuntimeError(
                f"Command timed out after {timeout} seconds. Error message: {error_message}"
            )
        if not success:
            raise RuntimeError(f"Command failed. Error message: {error_message}")

    return CommandResult(
        success=success,
        error_message=error_message,
        timed_out=monitor.is_task_timeout(),
        timeout=monitor.timeout,
    )


#: ``rm`` used as a command word: plain, after sudo/xargs/&&/;/|/$( ..., or
#: by path (``/bin/rm``); not part of another word (``rmdir``, ``perm``,
#: ``rm.py``, ``--rm``).
RM_COMMAND_PATTERN = re.compile(r"(?<![\w.-])(?:[\w./-]*/)?rm(?![\w.-])")

#: Characters of a command's output returned to the agent at most (the head
#: and the tail are kept).
CAPTURED_OUTPUT_CHAR_LIMIT = 10000


def contains_rm_command(command: str) -> bool:
    """Tell whether a shell command line runs ``rm``.

    Args:
        command: The command line.

    Returns:
        True when ``rm`` appears as a command word (see
        :data:`RM_COMMAND_PATTERN`).
    """
    return RM_COMMAND_PATTERN.search(command) is not None


def run_captured_command(command: str, timeout: float, cwd: str) -> tuple[CommandResult, str]:
    """Run a bash command line and capture its combined output.

    The command is written to a script and run with its output redirected to
    a file, so arbitrarily long output can never block on a pipe; it runs
    under :func:`run_monitored_command` (timeout, ESC / Stop interrupt).

    Args:
        command: The bash command line (may span lines).
        timeout: Maximum runtime in seconds.
        cwd: Working directory.

    Returns:
        ``(result, output)``; the output keeps the head and the tail when it
        exceeds :data:`CAPTURED_OUTPUT_CHAR_LIMIT` characters.
    """
    with tempfile.TemporaryDirectory(prefix="perf-agent-shell-") as scratch:
        script_path = os.path.join(scratch, "command.sh")
        output_path = os.path.join(scratch, "output.log")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(command + "\n")
        result = run_monitored_command(
            f"bash {shlex.quote(script_path)} > {shlex.quote(output_path)} 2>&1", timeout=timeout, cwd=cwd
        )
        with open(output_path, "r", encoding="utf-8", errors="replace") as f:
            output = f.read()
    if len(output) > CAPTURED_OUTPUT_CHAR_LIMIT:
        half = CAPTURED_OUTPUT_CHAR_LIMIT // 2
        output = f"{output[:half]}\n... ({len(output) - 2 * half} characters omitted) ...\n{output[-half:]}"
    return result, output
