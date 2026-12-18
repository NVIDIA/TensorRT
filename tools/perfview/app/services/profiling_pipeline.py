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

"""Remote profiling pipeline driven by a `# KEY value`-annotated shell script."""
import os
import traceback
from tempfile import NamedTemporaryFile

from app.services.trex_svg import generate_graph_svg
from app.core.remote_executor import RemoteExecutor, now


class ProfilingPipeline:
    """Uploads inputs and a user script to a remote device, runs it, and fetches the outputs.

    The script's "# KEY value" comment lines configure the pipeline (HOSTIP,
    HOSTUSER, HOSTPASSWD, WORKDIR, SHELL, COPY, TREX_VIEW, CLEANUP, ...).
    """

    def __init__(self, pipeline_script_code, input_files, local_work_folder, view_profiling_folder, tmp_folder="./"):
        """Validate inputs, create the local outputs folder and parse the script.

        Args:
            pipeline_script_code: The annotated shell/powershell script text.
            input_files: List of local input file paths; each must exist and is
                normalized to an absolute path in place.
            local_work_folder: Local folder receiving the "outputs" subfolder.
            view_profiling_folder: View's profiling folder that COPY source
                paths are resolved against.
            tmp_folder: Local folder for the temporary script file.

        Raises:
            AssertionError: when an input file does not exist.
            ValueError: from parse_script_code when required directives are
                missing or malformed.
        """
        self.pipeline_script_code = pipeline_script_code
        self.input_files = input_files
        self.view_profiling_folder = view_profiling_folder
        self.local_work_folder = local_work_folder
        self.local_outputs_folder = os.path.join(self.local_work_folder, "outputs")
        self.tmp_folder = tmp_folder
        # Exit code of the remote profiling script; set by run().
        self.script_return_code = 0
        os.makedirs(self.local_outputs_folder, exist_ok=True)

        for i in range(len(self.input_files)):
            assert os.path.exists(self.input_files[i]), f"Input file {self.input_files[i]} does not exist"
            self.input_files[i] = os.path.abspath(self.input_files[i])

        self.parse_script_code()

    def parse_script_code(self):
        """Parse the "# KEY value" directives of the script into pipeline attributes.

        Raises ValueError when a required connection field (HOSTIP, HOSTUSER,
        HOSTPASSWD, WORKDIR) is missing; "{TIME_NOW}" in WORKDIR is expanded.

        Sets host/jump connection attributes, shell_type, output file names,
        remove_workdir, the COPY command list and the optional trex_view dict
        ({"layers", "profile", "name"}) on self.

        Returns:
            None.

        Raises:
            ValueError: when HOSTIP, HOSTUSER, HOSTPASSWD or WORKDIR is missing,
                or a COPY directive has an invalid number of arguments.
            AssertionError: when TREX_VIEW has an invalid number of arguments.
        """
        specific_variables = {}
        commands = []
        for line in self.pipeline_script_code.split("\n"):
            if line.startswith("# "):
                p = line.find(" ", 2)
                if p != -1:
                    name = line[2:p]
                    value = line[p+1:]
                    if name == "COPY":
                        args = value.split(" ")
                        if len(args) == 1:
                            commands.append([name, "inputs/", args[0]])
                        elif len(args) == 2:
                            commands.append([name, args[0], args[1]])
                        else:
                            raise ValueError(f"Invalid arguments for command COPY. COPY dst name/path or COPY name/path")
                    else:
                        specific_variables[name] = value

        for name, value in specific_variables.items():
            if name == "WORKDIR":
                value = value.replace("{TIME_NOW}", now())
                specific_variables[name] = value

        self.host_ip = specific_variables.get("HOSTIP")
        self.host_user = specific_variables.get("HOSTUSER")
        self.host_password = specific_variables.get("HOSTPASSWD")
        self.workdir = specific_variables.get("WORKDIR")
        self.jump_host = specific_variables.get("JUMPHOST")
        self.jump_user = specific_variables.get("JUMPUSER")
        self.jump_password = specific_variables.get("JUMPPASSWD")
        self.shell_type = specific_variables.get("SHELL", "bash")
        self.layer_info_file = specific_variables.get("LAYER_INFO_JSON", "outputs/layer_info.json")
        self.profile_file = specific_variables.get("PROFILE_JSON", "outputs/profile.json")
        self.build_log_file = specific_variables.get("BUILD_LOG", "outputs/build.log")
        self.remove_workdir = specific_variables.get("CLEANUP", "True").lower() == "true"
        self.commands = commands
        trex_arguments = specific_variables.get("TREX_VIEW", "outputs/layer_info.json outputs/profile.json trex_view.svg")

        required_fields = ["host_ip", "host_user", "host_password", "workdir"]
        for field in required_fields:
            if getattr(self, field) is None:
                raise ValueError(f"Missing required field: {field}")

        self.workdir = self.workdir.replace("\\", "/")
        self.trex_view = None
        if trex_arguments != "False":
            trex_view_list = trex_arguments.split(" ", maxsplit=2)
            assert len(trex_view_list) >= 1 and len(trex_view_list) <= 3, f"Invalid number of arguments for TREX_VIEW"
            layers = trex_view_list[0] if len(trex_view_list) > 0 else None
            profile = trex_view_list[1] if len(trex_view_list) > 1 else None
            trex_name = trex_view_list[2] if len(trex_view_list) > 2 else "Trex View"
            assert layers is not None, f"Invalid trex view argument"
            self.trex_view = dict(layers=layers, profile=profile, name=trex_name)

    def get_file_preview_type(self, file_name):
        """Classify an output file for the UI preview: "plain-text", "svg" or "binary".

        Args:
            file_name: Output file name; only its extension is inspected
                (.log/.txt/.json -> plain-text, .svg -> svg, else binary).

        Returns:
            One of the strings "plain-text", "svg" or "binary".
        """
        suffix = os.path.splitext(file_name)[1].lower()
        if suffix in [".log", ".txt", ".json"]:
            return "plain-text"
        elif suffix in [".svg"]:
            return "svg"
        else:
            return "binary"

    def run(self, status_update=None, console_update=None, terminate_event=None):
        """Execute the pipeline end to end on the remote device.

        Uploads the script and inputs, runs it, downloads outputs/ into the
        local work folder and optionally renders the trex SVG view.

        Args:
            status_update: Optional callable(state, message) receiving progress
                updates (preparing/running/fetching/postprocessing); None
                installs a no-op.
            console_update: Optional callable(line) receiving the remote
                console output stream.
            terminate_event: Optional threading.Event that aborts the remote
                execution when set.

        Returns:
            A list of {"name", "type"} dicts describing the fetched output files.

        Raises:
            RuntimeError: when the shell type is unknown.
            Exception: re-raises any setup/transfer failure after printing the
                traceback (a failing remote script itself is tolerated).
        """
        self.executor = RemoteExecutor(self.host_ip, self.host_user, self.host_password,
            self.workdir, self.jump_host, self.jump_user, self.jump_password, terminate_event, console_update, self.shell_type,
            raise_on_error=False, log_commands=True)

        output_files = []
        try:
            if status_update is None:
                status_update = lambda x, y: x

            status_update("preparing", f"Ping remote device: {self.host_ip}")
            # assert self.executor.ping(), f"Failed to ping {self.host_ip}"

            with NamedTemporaryFile(dir=self.tmp_folder) as script_file:
                processed_script_code = self.pipeline_script_code.replace("{TRT_INPUT_FORMATS}", "")
                processed_script_code = processed_script_code.replace("{TRT_OUTPUT_FORMATS}", "")
                script_file.write(processed_script_code.encode("utf-8"))
                script_file.flush()

                status_update("preparing", f"Creating work folder: {self.workdir}")

                if self.shell_type == "bash":
                    self.executor.ssh_cmd(f"mkdir -p {self.workdir}")
                    self.executor.ssh_cmd(f"mkdir -p {self.workdir}/inputs")
                    self.executor.ssh_cmd(f"mkdir -p {self.workdir}/outputs")
                    remote_script_file_name = "__profiling_script.sh"
                    remote_cleanup_instruction = f"rm -rf {self.workdir}"
                    remote_executation_instruction = f"cd {self.workdir} && " + f" PS4=\"$> \"  bash -x {remote_script_file_name}"
                    remote_list_file_instruction = f"ls {self.workdir}/outputs"
                elif self.shell_type == "powershell":
                    self.executor.ssh_cmd(f"mkdir -p {self.workdir} > $null")
                    self.executor.ssh_cmd(f"mkdir -p {self.workdir}/inputs > $null")
                    self.executor.ssh_cmd(f"mkdir -p {self.workdir}/outputs > $null")
                    remote_script_file_name = "__profiling_script.ps1"
                    remote_cleanup_instruction = f"rd -Recurse -Force {self.workdir}"
                    remote_executation_instruction = f"cd {self.workdir} ; .\\{remote_script_file_name}"
                    remote_list_file_instruction = f"ls -Name {self.workdir}\\outputs"
                else:
                    raise RuntimeError(f"Unknown shell type: {self.shell_type}")

                self.executor.scp_upload(remote_script_file_name, script_file.name, raise_if_error=True)

                for file in self.input_files:
                    name = os.path.basename(file)
                    status_update("preparing", f"Copying input file {name} to inputs")
                    self.executor.scp_upload(f"inputs/{name}", file, raise_if_error=True)

                for command in self.commands:
                    if command[0] == "COPY":
                        dst, src = command[1:]
                        # dst = inputs/
                        # src = current/inputs/model.onnx
                        status_update("preparing", f"Copying file {src} to {dst}")
                        self.executor.scp_upload(dst, os.path.join(self.view_profiling_folder, src), raise_if_error=True)

                status_update("running", f"Executing pipeline...")
                # The exit code decides the final run status; outputs are still
                # fetched below so the console/logs stay inspectable on failure.
                self.script_return_code, _ = self.executor.ssh_cmd(remote_executation_instruction)

                status_update("fetching", f"Fetching output files.")
                ls_files_return_code, ls_files = self.executor.ssh_cmd(remote_list_file_instruction)
                if ls_files_return_code == 0:
                    ls_files = ls_files.split("\n")
                else:
                    if console_update is not None:
                        console_update(f"Unable to execute the list file on the remote device. return code: {ls_files_return_code}, msg: {ls_files}")
                    ls_files = []

                output_files = []
                for file in ls_files:
                    subfiles = file.split(" ")
                    output_files.extend(list(filter(lambda x: x.strip() != "", subfiles)))
                # output_files = list(filter(lambda x: x.strip() != "", output_files))

                output_files = [dict(name=file.strip(), type=self.get_file_preview_type(file.strip())) for file in output_files]

                for file_meta in output_files:
                    remote_name = file_meta["name"]
                    if remote_name == "console.log":
                        # outputs/console.log is the live console stream written
                        # by the server; a remote file must not overwrite it.
                        file_meta["name"] = "remote_console.log"
                    status_update("fetching", f"Downloading output file: {file_meta['name']}")
                    self.executor.scp_download(os.path.join("outputs", remote_name),
                                               os.path.join(self.local_outputs_folder, file_meta["name"]))
                
                if self.remove_workdir:
                    status_update("fetching", f"Cleaning the work folder...")
                    self.executor.ssh_cmd(remote_cleanup_instruction)

            if self.trex_view is not None:
                layers_file = os.path.join(self.local_work_folder, self.trex_view["layers"])
                profile_file = os.path.join(self.local_work_folder, self.trex_view["profile"]) if self.trex_view["profile"] is not None else None

                if os.path.exists(layers_file):
                    trex_name = self.trex_view["name"]
                    svg_output_file = os.path.join(self.local_outputs_folder, trex_name)
                    status_update("postprocessing", f"Creating trex view [{trex_name}]...")
                    if generate_graph_svg(layers_file, profile_file, svg_output_file):
                        output_files.insert(0, dict(name=trex_name, type="svg"))
                    elif console_update is not None:
                        # Most common cause: trtexec ran without --profilingVerbosity=detailed.
                        console_update("[perfview] Failed to render the trex view from the fetched layer info; "
                                       "make sure trtexec runs with --profilingVerbosity=detailed.\n")
        except Exception as e:
            traceback.print_exc()
            raise e
        finally:
            self.executor.cleanup()
        return output_files
