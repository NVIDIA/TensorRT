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

"""Runners that launch the perf-agent for a PerfView task session.

Which runner is used follows the agent configuration's top-level "mode"
(the mode is the AGENT's point of view, not PerfView's):

    mode "native"  - the agent runs ON THE BOARD. PerfAgentOnBoardRunner
                     uploads the workspace over ssh and executes the startup
                     script there (profiling is local to the agent).
    mode "remote"  - the agent runs ON THIS X86 SERVER and drives the board
                     over ssh itself (config remote_device). PerfAgentLocalRunner
                     prepares the same workspace locally and executes the
                     startup script as a local subprocess.

The runner no longer installs any python environment on the board: it uploads
the agent repository, the extracted model, the agent configuration and the
auto-generated startup script, then executes that script. The script is
responsible for sourcing an existing python environment (installed once,
manually, following the instructions embedded in the default script) and for
launching the agent; PerfView passes everything it needs via environment
variables:

    PERF_AGENT_HOME    workspace folder on the board (the upload target)
    PERF_AGENT_REPO    uploaded perf-agent repository (<workspace>/repo)
    PERF_AGENT_CONFIG  uploaded agent configuration json
    PERF_AGENT_MODEL   uploaded ONNX model to optimize
    PERFVIEW_SERVER    URL of the PerfView server that launched the session
    PERFVIEW_REFERENCE_URL   deep link back to the launching view/selection
    PERFVIEW_VIEW_ID   id of the view being optimized
    LLM_API_KEY / LLM_API_BASE / LLM_MODEL   the LLM settings

Additionally, {placeholder} tokens inside the script are substituted with the
submitted values before upload: {workspace}, {repo_path}, {config_path},
{model_path}, {llm_base_url}, {llm_model}, {perfview_server}, {view_id},
{reference_url}. The uploaded start_agent.sh is therefore the complete, final
script that runs.

The LLM API key is the one secret of a launch and is deliberately NOT a
placeholder: it is never written into start_agent.sh (or any other file, on
this server or the board). It only travels in memory - in the launch request,
then as the LLM_API_KEY environment variable of the process that runs the
script - and is never stored in the database.
"""
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import threading
import traceback
from tempfile import NamedTemporaryFile

from app.core.remote_executor import RemoteExecutor

# Console lines announcing the agent web server's port. The agent prints
# "Automatically assigned web server port: N" when launched with --port=0 and
# always advertises "Open the Web UI in your browser: http://<ip>:<port>";
# either one yields the port (the URL is rebuilt against the SSH host, which
# is the address reachable from the user's browser).
AGENT_PORT_LINE_PATTERNS = [
    re.compile(r"Automatically assigned (?:web server )?port:\s*(\d+)", re.IGNORECASE),
    re.compile(r"Open the Web UI in your browser:\s*https?://[^\s/:]+:(\d+)", re.IGNORECASE),
]


#: Only clearly dedicated absolute paths may be rm -rf'ed on error cleanup.
SAFE_WORKSPACE_PATTERN = re.compile(r"/[A-Za-z0-9._\-]+(/[A-Za-z0-9._\-]+)+/?")

#: The parts of depends/perf-agent a run actually needs - an ALLOWLIST, so
#: local-only bulk (extra_data, sessions, machine caches) can never leak into
#: an upload however the checkout grows. requirements.txt is on the list
#: because the generated start_agent.sh pip-installs it before main.py runs.
AGENT_REPO_UPLOAD_ITEMS = [
    "agents", "assets", "configs", "depends", "examples", "functions",
    "perf_agent", "static", "main.py", "SKILL.md", "requirements.txt",
    "README.md", "LICENSE", "THIRD-PARTY-NOTICES.md",
]


def agent_run_mode(configuration):
    """Return where the agent runs ("native" or "remote") for a config JSON.

    The single owner of the mode contract for the backend: the router and the
    worker both call this so they can never disagree about a submission. The
    mode is the AGENT's point of view - "remote" means the agent runs on this
    x86 server (the board lives in the config's remote_device); anything else,
    including an unparsable config or an unrecognized value, is "native", the
    safe default that requires the board's ssh credentials up front.

    Args:
        configuration: The agent configuration as a JSON string.

    Returns:
        "remote" when the parsed config's top-level "mode" is exactly
        "remote", otherwise "native".
    """
    try:
        parsed = json.loads(configuration)
    except Exception:
        return "native"
    if isinstance(parsed, dict) and parsed.get("mode") == "remote":
        return "remote"
    return "native"


def render_startup_script(startup_script, workspace, config_path, model_path,
                          llm_base_url, llm_model,
                          perfview_server, view_id, reference_url):
    """Substitute the dialog values into the startup script's placeholders.

    Plain str.replace (not str.format) keeps bash ${VAR} expansions intact;
    the rendered script is exactly what runs, so the user sees and controls
    the complete command line. The LLM API key is intentionally not a
    placeholder: the script lands on disk (on the board or this server), so
    the key reaches the agent only through the LLM_API_KEY environment
    variable (see agent_environment).

    Args:
        startup_script: The user-provided script with {placeholder} tokens.
        workspace: The task workspace folder on the machine that runs it.
        config_path: Path of the agent configuration json in the workspace.
        model_path: Path of the ONNX model in the workspace.
        llm_base_url: Base URL of the LLM API endpoint.
        llm_model: LLM model name.
        perfview_server: This PerfView server's URL (or "").
        view_id: Id of the view being optimized.
        reference_url: Deep link back to the launching view/selection.

    Returns:
        The rendered script text (\r\n normalized to \n).
    """
    rendered = startup_script.replace("\r\n", "\n")
    for placeholder, value in {
        "{workspace}": workspace,
        "{repo_path}": f"{workspace}/repo",
        "{config_path}": config_path,
        "{model_path}": model_path,
        "{llm_base_url}": llm_base_url,
        "{llm_model}": llm_model,
        "{perfview_server}": str(perfview_server or ""),
        "{view_id}": str(view_id or ""),
        "{reference_url}": str(reference_url or ""),
    }.items():
        rendered = rendered.replace(placeholder, value)
    return rendered


def agent_environment(workspace, config_path, model_path, llm_base_url,
                      llm_model, llm_key, perfview_server, view_id, reference_url):
    """The environment variables every agent launch receives.

    Args:
        workspace: The task workspace folder (PERF_AGENT_HOME).
        config_path: Agent configuration path (PERF_AGENT_CONFIG).
        model_path: ONNX model path (PERF_AGENT_MODEL).
        llm_base_url: LLM base URL (LLM_API_BASE).
        llm_model: LLM model name (LLM_MODEL).
        llm_key: LLM API key (LLM_API_KEY).
        perfview_server: This server's URL (PERFVIEW_SERVER).
        view_id: View id (PERFVIEW_VIEW_ID).
        reference_url: Deep link (PERFVIEW_REFERENCE_URL).

    Returns:
        Dict of environment variable name to (unquoted) value.
    """
    return {
        "PERF_AGENT_HOME": workspace,
        "PERF_AGENT_REPO": f"{workspace}/repo",
        "PERF_AGENT_CONFIG": config_path,
        "PERF_AGENT_MODEL": model_path,
        "LLM_API_KEY": llm_key,
        "LLM_API_BASE": llm_base_url,
        "LLM_MODEL": llm_model,
        "PERFVIEW_SERVER": str(perfview_server or ""),
        "PERFVIEW_VIEW_ID": str(view_id or ""),
        "PERFVIEW_REFERENCE_URL": str(reference_url or ""),
    }


class PerfAgentOnBoardRunner:
    """Uploads the agent workspace to a board and runs the user's startup script."""

    def __init__(self, onnx_model_data, host_ip, host_port, host_user, host_password,
                 workspace_folder, configuration, startup_script,
                 llm_base_url, llm_model, llm_key, perfview_server, view_id,
                 reference_url, tmp_folder, local_perf_agent_repo_path):
        """Store the run parameters; no remote work happens until run().

        Args:
            onnx_model_data: Raw bytes of the ONNX model to optimize.
            host_ip: IP address of the target board.
            host_port: SSH port of the board.
            host_user: SSH user name on the board.
            host_password: SSH password on the board.
            workspace_folder: Remote workspace the repo/model/config/script are
                uploaded into (PERF_AGENT_HOME).
            configuration: Agent configuration as a JSON string.
            startup_script: The PerfView-generated bash script (its
                agent_prelaunch lines source the python environment) that
                launches the agent.
            llm_base_url: Base URL of the LLM API endpoint.
            llm_model: LLM model name passed to the agent.
            llm_key: LLM API key passed to the agent.
            perfview_server: URL of this PerfView server as the client
                reached it (exported to the board as PERFVIEW_SERVER).
            view_id: Id of the view being optimized (PERFVIEW_VIEW_ID).
            reference_url: Deep link to the launching view with the session's
                node selection highlighted (PERFVIEW_REFERENCE_URL / the
                {reference_url} placeholder); the agent web UI shows it as a
                "Reference PerfView" button.
            tmp_folder: Local folder for temporary files during upload.
            local_perf_agent_repo_path: Local path of the perf-agent repo
                to upload.
        """
        self.onnx_model_data = onnx_model_data
        self.host_ip = host_ip
        self.host_port = host_port
        self.host_user = host_user
        self.host_password = host_password
        self.workspace_folder = workspace_folder
        self.configuration = configuration
        self.startup_script = startup_script
        self.llm_base_url = llm_base_url
        self.llm_model = llm_model
        self.llm_key = llm_key
        self.perfview_server = perfview_server
        self.view_id = view_id
        self.reference_url = reference_url
        self.tmp_folder = tmp_folder
        self.local_perf_agent_repo_path = local_perf_agent_repo_path
        # Set in run(): whether THIS run created the board workspace (it is a
        # user-supplied path - it could be /home/nvidia), and whether the
        # startup script was launched (from then on the workspace holds the
        # agent's sessions and results).
        self._workspace_created = False
        self._agent_launched = False

    def _cleanup_remote_workspace(self):
        """Best-effort removal of the uploaded workspace folder on the board.

        Called when the run ends in an error, so a failed launch does not
        leave the uploaded repo/model/config/script behind. The folder is
        only removed when this run created it and the startup script never
        started (afterwards it holds the agent's sessions and results), and
        only when it looks like a safe, dedicated absolute path (at least two
        plain path components - never "/", "/tmp" or anything containing
        shell metacharacters). Removal errors are swallowed: an unreachable
        board is often the original failure.

        Returns:
            True when the removal command ran, False when it was skipped or
            failed.
        """
        if not self._workspace_created or self._agent_launched:
            return False
        folder = (self.workspace_folder or "").strip()
        if SAFE_WORKSPACE_PATTERN.fullmatch(folder) is None:
            return False
        try:
            self.executor.ssh_cmd(f"rm -rf {shlex.quote(folder)}")
            return True
        except Exception:
            return False

    def run(self, status_update=None, console_update=None, terminate_event=None):
        """Upload the workspace and execute the startup script until it exits.

        status_update(state, message) is called with states preparing/
        uploading/launching/running/completed/stopped/error; the running
        message carries the agent URL parsed from the console stream.

        Args:
            status_update: Optional callable(state, message) receiving
                progress updates; None installs a no-op.
            console_update: Optional callable(line) receiving the remote
                console output stream.
            terminate_event: Optional threading.Event that aborts the remote
                execution when set.

        Returns:
            None.

        Raises:
            Exception: re-raises any failure after reporting it via
                status_update("error", ...).
        """
        self.executor = RemoteExecutor(self.host_ip, self.host_user, self.host_password,
            self.workspace_folder, None, None, None, terminate_event, console_update, "bash")

        try:
            if status_update is None:
                status_update = lambda x, y: x

            status_update("preparing", f"Creating the workspace folder: {self.workspace_folder}")
            # Remember whether the folder is ours: only a folder this run
            # created may be removed on the error path. `test -e` exits 1 only
            # when the path is missing (ssh failures exit 255).
            exists_code, _ = self.executor.ssh_cmd(
                f"test -e {shlex.quote(self.workspace_folder)}", raise_if_error=False)
            self._workspace_created = exists_code == 1
            self.executor.ssh_cmd(f"mkdir -p {self.workspace_folder}")

            status_update("uploading", "Uploading the agent repository...")
            # Upload only the allowlisted repo items (source + runtime assets)
            # instead of the whole checkout - local-only bulk stays home.
            self.executor.ssh_cmd(f"mkdir -p {self.workspace_folder}/repo")
            for item in AGENT_REPO_UPLOAD_ITEMS:
                local_item = os.path.join(self.local_perf_agent_repo_path, item)
                if not os.path.exists(local_item):
                    continue
                options = ["-r"] if os.path.isdir(local_item) else []
                status_update("uploading", f"Uploading {item} to the remote workspace...")
                self.executor.scp_upload(f"repo/{item}", local_item, *options)

            status_update("uploading", "Uploading the model...")
            remote_onnx_path = f"{self.workspace_folder}/model.onnx"
            with NamedTemporaryFile(dir=self.tmp_folder) as onnx_model_file:
                onnx_model_file.write(self.onnx_model_data)
                onnx_model_file.flush()
                self.executor.scp_upload("model.onnx", onnx_model_file.name)
                del self.onnx_model_data

            status_update("uploading", "Uploading the configuration and the startup script...")
            remote_config_path = f"{self.workspace_folder}/agent_config.json"
            with NamedTemporaryFile(dir=self.tmp_folder) as configuration_file:
                configuration_file.write(self.configuration.encode("utf-8"))
                configuration_file.flush()
                self.executor.scp_upload("agent_config.json", configuration_file.name)

            remote_script_path = f"{self.workspace_folder}/start_agent.sh"
            # The script is uploaded exactly as it will run: the dialog values
            # are substituted into the {placeholder} tokens first, so the user
            # sees and controls the complete command line (plain .replace, not
            # str.format, keeps bash ${VAR} expansions intact).
            rendered_script = render_startup_script(
                self.startup_script, self.workspace_folder, remote_config_path,
                remote_onnx_path, self.llm_base_url, self.llm_model,
                self.perfview_server, self.view_id, self.reference_url)
            with NamedTemporaryFile(dir=self.tmp_folder) as script_file:
                script_file.write(rendered_script.encode("utf-8"))
                script_file.flush()
                self.executor.scp_upload("start_agent.sh", script_file.name)

            status_update("launching", "Running the startup script on the board...")

            url_published = [False]

            def console_monitor_fn(line):
                """Watch console lines for the agent web port and publish the agent URL once.

                Args:
                    line: One line of remote console output.

                Returns:
                    None.
                """
                if not url_published[0]:
                    for pattern in AGENT_PORT_LINE_PATTERNS:
                        match = pattern.search(line)
                        if match is not None:
                            url_published[0] = True
                            status_update("running", f"http://{self.host_ip}:{match.group(1)}")
                            break
                if console_update is not None:
                    console_update(line)

            old_console_update = self.executor.console_update
            self.executor.console_update = console_monitor_fn
            # Everything the script needs arrives via environment variables;
            # values are shell-quoted so keys/urls with special characters
            # cannot break (or inject into) the remote command line.
            env_values = agent_environment(
                self.workspace_folder, remote_config_path, remote_onnx_path,
                self.llm_base_url, self.llm_model, self.llm_key,
                self.perfview_server, self.view_id, self.reference_url)
            env_exports = " ".join(f"{name}={shlex.quote(value)}" for name, value in env_values.items())
            self._agent_launched = True
            self.executor.ssh_cmd(
                f"cd {self.workspace_folder} && {env_exports} bash {remote_script_path}",
                raise_if_error=True)
            self.executor.console_update = old_console_update
            status_update("completed", "Perf agent completed.")

        except Exception as e:
            traceback.print_exc()
            if terminate_event is not None and terminate_event.is_set():
                status_update("stopped", "The task was stopped on request.")
                return
            # A failed launch must not leave the uploads behind on the board.
            cleaned = self._cleanup_remote_workspace()
            suffix = " The uploaded workspace was removed from the board." if cleaned else ""
            status_update("error", f"Failed to run the perf agent: {e}{suffix}")
            raise e
        finally:
            self.executor.cleanup()


class PerfAgentLocalRunner:
    """Runs the agent ON THIS X86 SERVER (config mode "remote").

    The agent configuration's remote_device carries the board credentials;
    the agent itself connects to the board for profiling. PerfView therefore
    prepares the same workspace (repo copy, model, config, rendered startup
    script) in a local folder and executes the script as a local subprocess,
    streaming its console into the session history.
    """

    def __init__(self, onnx_model_data, workspace_folder, configuration,
                 startup_script, llm_base_url, llm_model, llm_key,
                 perfview_server, view_id, reference_url,
                 local_perf_agent_repo_path):
        """Store the run parameters; nothing happens until run().

        Args:
            onnx_model_data: Raw bytes of the ONNX model to optimize.
            workspace_folder: Local workspace folder the repo/model/config/
                script are written into (PERF_AGENT_HOME).
            configuration: Agent configuration as a JSON string.
            startup_script: The PerfView-generated bash script (its
                agent_prelaunch lines source the python environment) that
                launches the agent.
            llm_base_url: Base URL of the LLM API endpoint.
            llm_model: LLM model name passed to the agent.
            llm_key: LLM API key passed to the agent.
            perfview_server: URL of this PerfView server as the client
                reached it (exported as PERFVIEW_SERVER).
            view_id: Id of the view being optimized (PERFVIEW_VIEW_ID).
            reference_url: Deep link to the launching view with the session's
                node selection highlighted (PERFVIEW_REFERENCE_URL).
            local_perf_agent_repo_path: Local path of the perf-agent repo
                to copy into the workspace.
        """
        self.onnx_model_data = onnx_model_data
        self.workspace_folder = workspace_folder
        self.configuration = configuration
        self.startup_script = startup_script
        self.llm_base_url = llm_base_url
        self.llm_model = llm_model
        self.llm_key = llm_key
        self.perfview_server = perfview_server
        self.view_id = view_id
        self.reference_url = reference_url
        self.local_perf_agent_repo_path = local_perf_agent_repo_path
        # Set True in run() only when THIS run created the workspace folder;
        # cleanup never deletes a directory that already existed on the server
        # (x86_workspace is a user-supplied path - it could be /home/nvidia).
        self._workspace_created = False
        # Set True in run() once the startup script starts: from then on the
        # workspace holds the agent's sessions and results.
        self._agent_launched = False

    def _cleanup_local_workspace(self):
        """Best-effort removal of the local workspace folder after an error.

        Like the on-board runner, it removes the folder ONLY when this run
        created it - never a pre-existing directory the user pointed
        x86_workspace at - and only while the startup script has not started
        (afterwards the folder holds the agent's sessions and results). The
        path still has to be a clearly dedicated absolute path, and removal
        errors are swallowed.

        Returns:
            True when the folder was removed, False when skipped or failed.
        """
        if not self._workspace_created or self._agent_launched:
            return False
        folder = (self.workspace_folder or "").strip()
        if SAFE_WORKSPACE_PATTERN.fullmatch(folder) is None:
            return False
        try:
            shutil.rmtree(folder, ignore_errors=False)
            return True
        except Exception:
            return False

    def run(self, status_update=None, console_update=None, terminate_event=None):
        """Prepare the local workspace and execute the startup script until it exits.

        status_update(state, message) is called with the same states as the
        on-board runner (preparing/uploading/launching/running/completed/
        stopped/error); the running message carries the agent URL parsed
        from the console stream, with the "$host" placeholder standing for
        this server's hostname (the browser substitutes its own view of it).

        Args:
            status_update: Optional callable(state, message) receiving
                progress updates; None installs a no-op.
            console_update: Optional callable(line) receiving the script's
                console output stream.
            terminate_event: Optional threading.Event that kills the local
                process group when set.

        Returns:
            None.

        Raises:
            Exception: re-raises any failure after reporting it via
                status_update("error", ...).
        """
        process = None
        try:
            if status_update is None:
                status_update = lambda x, y: x
            if console_update is None:
                console_update = lambda line: line

            status_update("preparing", f"Creating the local workspace: {self.workspace_folder}")
            # Remember whether the folder is ours: only a folder this run
            # created may be rm -rf'ed on the error path (see cleanup).
            self._workspace_created = not os.path.exists(self.workspace_folder)
            os.makedirs(self.workspace_folder, exist_ok=True)

            status_update("uploading", "Copying the agent repository into the workspace...")
            # Copy only the allowlisted repo items (same list as the ssh
            # upload) so local-only bulk never enters the workspace.
            repo_dest = os.path.join(self.workspace_folder, "repo")
            os.makedirs(repo_dest, exist_ok=True)
            for item in AGENT_REPO_UPLOAD_ITEMS:
                local_item = os.path.join(self.local_perf_agent_repo_path, item)
                if not os.path.exists(local_item):
                    continue
                if os.path.isdir(local_item):
                    shutil.copytree(local_item, os.path.join(repo_dest, item),
                                    ignore=shutil.ignore_patterns(".git", "__pycache__"),
                                    dirs_exist_ok=True)
                else:
                    shutil.copy2(local_item, os.path.join(repo_dest, item))

            status_update("uploading", "Writing the model, configuration and startup script...")
            model_path = os.path.join(self.workspace_folder, "model.onnx")
            with open(model_path, "wb") as f:
                f.write(self.onnx_model_data)
            del self.onnx_model_data
            config_path = os.path.join(self.workspace_folder, "agent_config.json")
            with open(config_path, "w", encoding="utf-8") as f:
                f.write(self.configuration)
            script_path = os.path.join(self.workspace_folder, "start_agent.sh")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(render_startup_script(
                    self.startup_script, self.workspace_folder, config_path,
                    model_path, self.llm_base_url, self.llm_model,
                    self.perfview_server, self.view_id, self.reference_url))

            status_update("launching", "Running the startup script on this server (agent mode: remote)...")
            env = dict(os.environ)
            env.update(agent_environment(
                self.workspace_folder, config_path, model_path,
                self.llm_base_url, self.llm_model, self.llm_key,
                self.perfview_server, self.view_id, self.reference_url))
            # A dedicated process group so termination kills the whole tree
            # (bash + python + any children the script spawns).
            self._agent_launched = True
            process = subprocess.Popen(
                ["bash", script_path], cwd=self.workspace_folder, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True, text=True, errors="replace")

            def terminate_watcher():
                """Kill the script's process group once terminate_event fires.

                Returns:
                    None.
                """
                while process.poll() is None:
                    if terminate_event is not None and terminate_event.is_set():
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            return
                        if process.poll() is None:
                            threading.Event().wait(5)
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        return
                    threading.Event().wait(1)

            watcher = threading.Thread(target=terminate_watcher, daemon=True)
            watcher.start()

            url_published = False
            for line in process.stdout:
                line = line.rstrip("\n")
                if not url_published:
                    for pattern in AGENT_PORT_LINE_PATTERNS:
                        match = pattern.search(line)
                        if match is not None:
                            url_published = True
                            # $host = this server as the browser reaches it.
                            status_update("running", f"http://$host:{match.group(1)}")
                            break
                console_update(line)
            returncode = process.wait()
            if terminate_event is not None and terminate_event.is_set():
                status_update("stopped", "The task was stopped on request.")
                return
            if returncode != 0:
                raise RuntimeError(f"The startup script exited with code {returncode}.")
            status_update("completed", "Perf agent completed.")

        except Exception as e:
            traceback.print_exc()
            if terminate_event is not None and terminate_event.is_set():
                status_update("stopped", "The task was stopped on request.")
                return
            cleaned = self._cleanup_local_workspace()
            suffix = " The local workspace was removed." if cleaned else ""
            status_update("error", f"Failed to run the perf agent: {e}{suffix}")
            raise e
        finally:
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
