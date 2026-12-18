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

"""Shared process execution helpers for remote (ssh/scp) and local commands.

Used by the profiling pipeline and the perf-agent runners. All passwords are
passed to sshpass via argv and are never written to the server log.
"""
import os
import time
import traceback
from datetime import datetime
from subprocess import DEVNULL, PIPE, Popen, STDOUT
from threading import Event, Lock, Thread

import psutil
import re

PERFVIEW_DEBUG = os.getenv("PERFVIEW_DEBUG") == "1"
if PERFVIEW_DEBUG:
    print("Starting perfview with DEBUG. (PERFVIEW_DEBUG = 1)")

SSH_BASE_OPTIONS = ["-oStrictHostKeyChecking=no", "-oUpdateHostKeys=no", "-oUserKnownHostsFile=/dev/null"]

_SECRET_PATTERN = re.compile(r"((?:LLM_API_KEY|SSHPASS|PASSWORD|TOKEN)=)\S+", re.IGNORECASE)


def redact_secrets(text):
    """Mask KEY=value style secrets in a command string used for display.

    Args:
        text: Command text that may embed environment-style secrets.

    Returns:
        The text with secret values replaced by "***".
    """
    if not isinstance(text, str):
        return text
    return _SECRET_PATTERN.sub(r"\1***", text)


def now():
    """Current local time formatted as YYYYmmdd_HHMMSS, used in generated file names.

    Returns:
        The current local time as a "YYYYmmdd_HHMMSS" string.
    """
    return datetime.strftime(datetime.now(), "%Y%m%d_%H%M%S")


class ProcessMonitor(Thread):
    """Kills the currently monitored process tree once terminate_event is set."""

    def __init__(self, terminate_event: Event):
        """Initialize the monitor state and start the thread immediately.

        Args:
            terminate_event: Event that, once set, causes the monitor to kill
                the currently registered process tree.
        """
        super().__init__()
        self.terminate_event = terminate_event
        self.stop_flag = Event()
        self.current_task = None
        self.current_lock = Lock()
        self.start()

    def monitoring(self, process_id, command):
        """Register the process (by pid) to kill when the terminate event fires.

        Args:
            process_id: OS pid of the process to monitor.
            command: Command (argv list or string) used only for logging when
                the process is killed.
        """
        if self.terminate_event.is_set():
            print("Terminate event has been set.")

        with self.current_lock:
            self.current_task = (process_id, command) if process_id is not None else None

    def terminate(self):
        """Stop the monitor thread and wait for it to exit."""
        self.stop_flag.set()
        self.join()

    def run(self):
        """Thread loop: poll the terminate event and kill the registered process tree.

        Polls every 0.1s until the stop flag is set; when the terminate event
        fires, kills the registered process and all its children (errors are
        printed) and exits the loop.
        """
        while not self.stop_flag.is_set():
            if self.terminate_event.is_set():
                with self.current_lock:
                    current = self.current_task
                if current is None:
                    # Nothing running right now; keep watching for the next
                    # command instead of retiring (it would be unkillable).
                    time.sleep(0.1)
                    continue
                pid, command = current

                try:
                    parent = psutil.Process(pid)
                    for child in parent.children(recursive=True):
                        child.kill()
                    parent.kill()
                except Exception:
                    traceback.print_exc()

                print(f"Kill task due to the terminate event was set. Command: {command}")
                break

            time.sleep(0.1)

        print("ProcessMonitor thread exit.")


class CommandTerminatedError(RuntimeError):
    """A command was not run because the terminate event was already set."""


class _ExecutorBase:
    """Common subprocess pump: stream stdout to console_update, honor terminate."""

    terminate_event = None
    console_update = None
    monitor = None
    raise_on_error = True
    log_commands = False

    def cleanup(self):
        """Stop the process monitor thread if one was started."""
        if self.monitor is not None:
            self.monitor.terminate()

    def _run_process(self, command, original_command, raise_if_error=None, env=None, cwd=None, echo_stdout=False):
        """Run command (argv list) streaming output. Returns (return_code, output_text).

        Skips execution when the terminate event is already set: a skipped
        command counts as a failed one (exit code -1), so it raises like any
        other failure when raise_if_error is enabled - otherwise a Stop that
        lands before a command starts would let the caller carry on as if
        the command had succeeded. Stdout/stderr are merged, streamed line
        by line to console_update, and ssh host-key noise lines are
        filtered out.

        Args:
            command: Full argv list to execute (may contain secrets).
            original_command: Sanitized command used for logging and error
                messages (hides the sshpass password).
            raise_if_error: Whether to raise on a non-zero exit code; None
                falls back to self.raise_on_error.
            env: Optional environment mapping for the subprocess.
            cwd: Optional working directory for the subprocess.
            echo_stdout: When True, also print each output line to stdout.

        Returns:
            Tuple (return_code, output_text) where output_text is the
            filtered, concatenated output.

        Raises:
            CommandTerminatedError: when raise_if_error is enabled and the
                command was skipped because the terminate event is set.
            RuntimeError: when raise_if_error is enabled and the process
                exits with a non-zero code.
        """
        if raise_if_error is None:
            raise_if_error = self.raise_on_error

        if self.log_commands:
            # Log the logical command only: the full argv contains the sshpass password.
            print(f"Run: {original_command}", flush=True)

        if self.terminate_event is not None and self.terminate_event.is_set():
            print(f"Skip to run {original_command} due to self.terminate_event is set.")
            if self.console_update is not None:
                self.console_update(f"Skipping run {original_command} due to self.terminate_event is set.\n")
            if raise_if_error:
                raise CommandTerminatedError(f"Command skipped, the run was stopped: {original_command}")
            return -1, ""

        output_lines = []
        try:
            # stdin=DEVNULL + start_new_session detach the child from the
            # server's controlling terminal. Without this, `ssh -t` inherits
            # the terminal and switches it to raw mode (disabling ISIG), and
            # concurrent sessions restore termios in overlapping order - the
            # terminal could be left raw so Ctrl+C no longer delivered SIGINT
            # to the server after multithreaded remote runs.
            with Popen(command, stdin=DEVNULL, stdout=PIPE, stderr=STDOUT, universal_newlines=True, bufsize=0,
                       encoding='utf-8', text=True, env=env, cwd=cwd, start_new_session=True) as process:
                if self.monitor is not None:
                    # Register the sanitized command: the monitor only uses it
                    # for its kill-log message, and the raw argv carries the
                    # sshpass password / injected LLM key that must never be
                    # written to the server log.
                    self.monitor.monitoring(process.pid, original_command)

                while True:
                    stdout_line = process.stdout.readline()
                    return_code = process.poll()
                    if stdout_line == '' and return_code is not None:
                        if return_code != 0:
                            msg = f"Failed to run command: {original_command}, code: {return_code}\n"
                            if self.console_update is not None:
                                self.console_update(msg)
                        break

                    if stdout_line:
                        if echo_stdout:
                            print(stdout_line.strip(), flush=True)
                        if not stdout_line.startswith("Warning: Permanently added '") and not stdout_line.startswith("Connection to ") \
                            and not stdout_line.startswith("Pseudo-terminal "):
                            if self.console_update is not None:
                                self.console_update(stdout_line)
                            output_lines.append(stdout_line)

                if raise_if_error and process.returncode != 0:
                    raise RuntimeError(f"Failed to run command: {original_command}, code: {process.returncode}, output: {''.join(output_lines)}")

                return process.returncode, "".join(output_lines)
        finally:
            # Unregister so a Stop click between commands cannot kill a
            # since-recycled pid belonging to an unrelated process.
            if self.monitor is not None:
                self.monitor.monitoring(None, None)


class RemoteExecutor(_ExecutorBase):
    """Runs commands and file transfers on a remote host via sshpass/ssh/scp."""

    def __init__(self, host, user, password, workdir, jump_server_host, jump_server_user, jump_server_password, terminate_event, console_update, shell_type,
                 raise_on_error=True, log_commands=False):
        """Configure the ssh/scp connection and optional jump server.

        Args:
            host: Remote host address.
            user: Remote user name.
            password: Remote user password, passed to sshpass via argv.
            workdir: Remote working directory; scp paths are resolved
                relative to it.
            jump_server_host: Optional jump (proxy) server host; None
                disables the ProxyCommand.
            jump_server_user: User name on the jump server.
            jump_server_password: Password for the jump server (None is
                treated as an empty password).
            terminate_event: Optional Event that aborts/kills running
                commands; when given, a ProcessMonitor thread is started.
            console_update: Optional callable receiving output lines and
                status messages.
            shell_type: Remote shell type; "bash" makes non-debug ssh runs
                allocate a tty (-t) when console_update is set.
            raise_on_error: Default for raising RuntimeError on non-zero
                exit codes.
            log_commands: Whether to print the sanitized command before
                running it.
        """
        self.host = host
        self.user = user
        self.password = password
        self.workdir = workdir
        self.console_update = console_update
        self.jump_server_host = jump_server_host
        self.jump_server_user = jump_server_user
        self.jump_server_password = jump_server_password
        self.shell_type = shell_type
        self.raise_on_error = raise_on_error
        self.log_commands = log_commands
        if self.jump_server_host is not None:
            password = self.jump_server_password if self.jump_server_password is not None else ""
            password = password.replace("'", "\\'")
            self.jump_server_options = [
                f"-oProxyCommand=sshpass -p '{password}' ssh -oStrictHostKeyChecking=no -oUpdateHostKeys=no -oUserKnownHostsFile=/dev/null -W {self.host}:22 {self.jump_server_user}@{self.jump_server_host}"
            ]
        else:
            self.jump_server_options = []

        self.terminate_event = terminate_event
        self.monitor = ProcessMonitor(terminate_event) if terminate_event is not None else None

    def ssh_cmd(self, command, raise_if_error=None):
        """Run a shell command on the remote host over ssh. Returns (return_code, output_text).

        Args:
            command: Shell command string executed on the remote host.
            raise_if_error: Whether to raise on a non-zero exit code; None
                falls back to self.raise_on_error.

        Returns:
            Tuple (return_code, output_text) from the ssh process.

        Raises:
            RuntimeError: when raise_if_error is enabled and the command
                exits with a non-zero code.
        """
        extra_flags = []
        if not PERFVIEW_DEBUG and self.console_update is not None:
            if self.shell_type == "bash":
                # -tt (not -t): stdin is /dev/null, so a single -t would skip
                # the allocation; the doubled flag forces a remote pty (the
                # remote process still dies when ssh drops) without ever
                # touching a local terminal.
                extra_flags = ["-tt"]

        lowlevel_command = [
            "sshpass", "-p", self.password,
            "ssh"
        ] + extra_flags + SSH_BASE_OPTIONS + self.jump_server_options + [
            f"{self.user}@{self.host}", command
        ]
        return self.cmd(lowlevel_command, redact_secrets(command), raise_if_error)

    def cmd(self, command, original_command, raise_if_error=None):
        """Run a local argv command, logging it as original_command (which hides the password).

        Args:
            command: Full argv list to execute (may contain the password).
            original_command: Sanitized command used for logging and error
                messages.
            raise_if_error: Whether to raise on a non-zero exit code; None
                falls back to self.raise_on_error.

        Returns:
            Tuple (return_code, output_text) from the process.

        Raises:
            RuntimeError: when raise_if_error is enabled and the command
                exits with a non-zero code.
        """
        return self._run_process(command, original_command, raise_if_error)

    def scp_upload(self, remote, local, *extra_options, raise_if_error=None):
        """Upload a local file to the remote host; remote is relative to the workdir.

        Args:
            remote: Destination path on the remote host, joined onto
                self.workdir.
            local: Local source file path.
            *extra_options: Additional scp command-line options (e.g. "-r").
            raise_if_error: Whether to raise on a non-zero exit code; None
                falls back to self.raise_on_error.

        Returns:
            Tuple (return_code, output_text) from the scp process.

        Raises:
            RuntimeError: when raise_if_error is enabled and scp exits with
                a non-zero code.
        """
        remote = os.path.join(self.workdir, remote)
        print(f"Uploading {local} to {remote}")
        command = [
            "sshpass", "-p", self.password,
            "scp"
        ] + SSH_BASE_OPTIONS + self.jump_server_options + list(extra_options) + [
            local, f"{self.user}@{self.host}:{remote}"
        ]
        return self.cmd(command, f"scp uploading {local} to {remote}", raise_if_error)

    def scp_download(self, remote, local, raise_if_error=None):
        """Download a file from the remote host; remote is relative to the workdir.

        Args:
            remote: Source path on the remote host, joined onto self.workdir.
            local: Local destination path.
            raise_if_error: Whether to raise on a non-zero exit code; None
                falls back to self.raise_on_error.

        Returns:
            Tuple (return_code, output_text) from the scp process.

        Raises:
            RuntimeError: when raise_if_error is enabled and scp exits with
                a non-zero code.
        """
        remote = os.path.join(self.workdir, remote)
        print(f"Downloading {remote} to {local}")
        command = [
            "sshpass", "-p", self.password,
            "scp"
        ] + SSH_BASE_OPTIONS + self.jump_server_options + [
            f"{self.user}@{self.host}:{remote}", local
        ]
        return self.cmd(command, f"scp downloading {remote} to {local}", raise_if_error)
