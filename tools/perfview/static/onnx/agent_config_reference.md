# Agent Configuration Reference

The Agent Configuration is one JSON object per run mode (see the diagram
below): the environment to prepare, the `trtexec` command to run, and how
TensorRT plugins are compiled. PerfView strips its own fields, injects the
selected mode, writes the result as `agent_config.json` next to the model
in the task workspace and passes it via `--config`.

The agent validates this file at startup (a preflight checklist): missing
required fields, bad placeholders, an unreachable remote device or missing
`trtexec`/plugins stop the session before it begins. PerfView mirrors the
config checks when you press Submit, so most mistakes surface right here.

## Run mode (the diagram toggle - not a JSON field)

**Where the AGENT runs.** The launch window keeps TWO independent
configurations, one per mode, each in its own editor; clicking the
PerfView / Board node in the diagram selects which one you edit and submit.
The JSON itself carries no `mode` field - PerfView injects the selected
mode into the configuration handed to the agent. 

> **⚠ The mode is the AGENT's point of view - not PerfView's and not the
> board's.** "native" means the agent lives ON the board; "remote" means the
> agent lives on the x86 server and reaches the board over SSH.

<div class="agent-mode-banner" style="margin: 10px 0;">
  <div class="agent-mode-line"><span class="agent-mode-chip">mode: native</span> <b>The AGENT runs ON the board.</b>&nbsp;PerfView uploads everything over SSH (the configuration's <code>board_config</code>) and launches the script there.</div>
  <div class="agent-mode-diagram">
    <div class="agent-mode-node">
      <div class="agent-mode-node-title"><i class="el-icon-monitor"></i> PerfView</div>
      <div class="agent-mode-node-sub">this x86 server</div>
    </div>
    <div class="agent-mode-arrow"><span class="agent-mode-arrow-label">upload &amp; launch (SSH)</span><span class="agent-mode-arrow-line"></span></div>
    <div class="agent-mode-node agent-mode-node-active">
      <div class="agent-mode-node-title"><i class="el-icon-cpu"></i> Board</div>
      <div class="agent-mode-node-sub">trtexec</div>
      <div class="agent-mode-node-tag">agent runs here</div>
    </div>
  </div>
</div>

<div class="agent-mode-banner agent-mode-remote" style="margin: 10px 0;">
  <div class="agent-mode-line"><span class="agent-mode-chip agent-mode-chip-remote">mode: remote</span> <b>The AGENT runs ON THE X86 SERVER.</b>&nbsp;The script executes on this server; the agent reaches the board itself via <code>remote_device</code>.</div>
  <div class="agent-mode-diagram">
    <div class="agent-mode-node agent-mode-node-active">
      <div class="agent-mode-node-title"><i class="el-icon-monitor"></i> PerfView</div>
      <div class="agent-mode-node-sub">this x86 server</div>
      <div class="agent-mode-node-tag agent-mode-node-tag-remote">agent runs here</div>
    </div>
    <div class="agent-mode-arrow"><span class="agent-mode-arrow-label">SSH (remote_device)</span><span class="agent-mode-arrow-line"></span></div>
    <div class="agent-mode-node">
      <div class="agent-mode-node-title"><i class="el-icon-cpu"></i> Board</div>
      <div class="agent-mode-node-sub">trtexec only</div>
    </div>
  </div>
</div>

What the New Session window does per mode:

| | `"native"` | `"remote"` |
|---|---|---|
| startup script runs on | the board | this PerfView server (x86) |
| the board field | `board_config` (PerfView-only, stripped) | `remote_device` (forwarded to the agent) |
| task workspace | `board_config.workspace` (on the board) | `x86_workspace` (on this server) |
| every path in the config | the board's filesystem | the board's filesystem (profiling still happens there) |

## The LLM endpoint (not in this JSON)

The LLM settings (base URL, model, API key) are NOT part of this
configuration: they live in the browser-global **LLM Settings** window
(one shared configuration for the Perf Agent and the Chat Agent, stored
in the browser). Launching a session sends them along with the launch
request; they reach the agent as the `LLM_API_BASE` / `LLM_MODEL` /
`LLM_API_KEY` environment variables. The API key is never written into
the generated `start_agent.sh`, any other file, or the database - it only
exists in the launch request and the agent process's environment.

## agent_prelaunch (PerfView-only)

Shell lines copied verbatim into the AUTO-GENERATED startup script, BEFORE
any python call (the dependency sync included). This is where the python
environment gets activated - on the board in native mode, on this x86
server in remote mode. Stripped before the config reaches the agent; the
final script is visible in the session's detail dialog.
The default lines also carry commented-out installs of the agent's optional
TREx engine-graph dependencies (graphviz and TensorRT's `trex` package);
uncomment them to install once in the activated environment.

```json
"agent_prelaunch": [
    "# Activate the agent's python environment ON THE BOARD",
    "# - uncomment and adjust:",
    "# source ~/perf_agent_env/bin/activate",
    "# Optional: the TREx engine graph on the agent's profiling page needs",
    "# graphviz (the dot executable + its python binding) and TensorRT's trex",
    "# package. Without them the graph is hidden. Uncomment to install once",
    "# (apt needs root):",
    "# sudo apt-get install -y graphviz",
    "# python -m pip install -q graphviz==0.20.3"
]
```

## board_config (native mode, PerfView-only) / remote_device (remote mode)

The board carries a mode-specific field name (each mode's configuration is
independent - set the board in both if you use both modes):

- `mode: "native"` → **`board_config`**: PerfView's SSH target to UPLOAD the
  agent to and LAUNCH it on (`workspace` = the task folder on the board).
  **Stripped before the config reaches the agent** - the agent already runs
  there and never needs it.
- `mode: "remote"` → **`remote_device`**: the AGENT's own SSH target for
  profiling (`workspace` = the profiling working directory on the board;
  each run gets its own subfolder). **Forwarded to the agent as-is**;
  PerfView itself opens no board connection in this mode (nothing to
  upload). Needs `sshpass` on this server.

```json
"board_config":  {"ip": "...", "port": 22, "username": "nvidia", "password": "<pw>", "workspace": "/tmp/perf_agent_{TIME_NOW}"}
"remote_device": {"ip": "...", "port": 22, "username": "nvidia", "password": "<pw>", "workspace": "/tmp/profiling"}
```

The password is used for the launch/profiling SSH connections; the session
snapshot PerfView stores for the detail page masks it.

## x86_workspace (PerfView-only)

Only used with `mode: "remote"`: the task workspace folder on THIS x86
server where PerfView copies the agent repo, model, config and script
before running them locally. Stripped before the config reaches the agent.
`{TIME_NOW}` expands to a unique timestamp.

```json
"x86_workspace": "/tmp/perf_agent_{TIME_NOW}"
```

## description

Free-form, human-readable notes about the profiling environment. The agent
reads it as context (platform, TensorRT version, OS...), so accurate values
help it pick the right optimization knowledge.

```json
"description": {
    "TensorRT Version": "10.13.3.7",
    "Platform": "NVIDIA ThorU Linux",
    "OS": "Ubuntu 20.04",
    "Architecture": "aarch64"
}
```

## pre_definitions / post_definitions

Shell lines written into the generated profiling script BEFORE and AFTER the
`trtexec` command. Use them for library paths, environment switches, cleanup.

```json
"pre_definitions": [
    "export LD_LIBRARY_PATH=/opt/TensorRT-10.13/lib:${LD_LIBRARY_PATH}"
],
"post_definitions": []
```

## default_options

The default `trtexec` flags, substituted into the command as
`{default_options}`. They apply to BOTH full-graph and subgraph profiling.

```json
"default_options": [
    "--profilingVerbosity=detailed",
    "--useCudaGraph",
    "--separateProfileRun",
    "--noDataTransfers",
    "--useSpinWait",
    "--verbose"
]
```

Do NOT put `--loadInputs` or `--inputIOFormats` here: they can break subgraph
profiling (the subgraph has different tensors). Tell the agent about them in
conversation instead - it applies them only where they are valid.

## profiling_command

The command template that launches profiling: a single string, or an array
of lines joined with spaces (recommended - easier to read and edit). Four
placeholders are substituted at run time; `{onnx_model_path}` is mandatory
and no other placeholder names are allowed.

| Placeholder | Substituted with |
|-------------|------------------|
| `{onnx_model_path}` | the model (or subgraph) being profiled |
| `{default_options}` | the `default_options` list joined together |
| `{timing_cache_option}` | `--timingCacheFile=...` when a cache is used |
| `{extra_options}` | flags the agent adds for a specific experiment |

```json
"profiling_command": [
    "/opt/TensorRT-10.13/bin/trtexec",
    "--onnx={onnx_model_path}",
    "{default_options}",
    "{timing_cache_option}",
    "{extra_options}"
]
```

Point it at the exact `trtexec` binary for the TensorRT build you are
benchmarking - on the remote device when `mode` is `"remote"`.

## plugin_compiler

How TensorRT plugins (V2/V3) are compiled when the agent attempts
plugin-based optimizations. When this section is missing or its compiler is
not found, the agent still runs - plugin compilation is just unavailable
(a preflight warning, not an error).

```json
"plugin_compiler": {
    "mode": "native",
    "timeout": 600,
    "command": [
        "/usr/local/cuda/bin/nvcc -shared -Xcompiler -fPIC -O2 -std=c++17",
        "-I/usr/local/cuda/include -L/usr/local/cuda/lib64",
        "-I/opt/TensorRT-10.13/include -L/opt/TensorRT-10.13/lib",
        "-lnvinfer -lnvinfer_plugin",
        "-gencode arch=compute_101a,code=sm_101a",
        "{input_file} -o {output_file}"
    ]
}
```

- `command` is a user-defined bash command - a single string or an array of
  lines joined with spaces. It must use exactly two placeholders:
  `{input_file}` (the rendered `.cu` source) and `{output_file}` (the `.so`
  to produce). Include paths, libraries and `-gencode` arch flags (e.g.
  `sm_87` Orin, `sm_101a` Thor) are entirely up to the command.
- `timeout` (optional, seconds, default 600) bounds one compile.
- `mode` selects WHERE the command runs. `"native"` compiles on the agent
  machine; `"remote"` compiles over SSH. An optional
  `plugin_compiler.remote_device` (same shape as the top-level one) selects
  a dedicated compile machine; when omitted, the top-level `remote_device`
  is inherited. The compiled `.so` is transferred automatically between the
  compile and profiling machines whenever the two differ.

## timeout

Maximum seconds a single profiling run may take before it is killed. Size it
to your slowest expected build + run - engine builds for big models can take
many minutes.

```json
"timeout": 1800
```

## Complete example - NATIVE (agent on the board)

The board lives in `board_config` (stripped before the config reaches the
agent); the workspace is on the board.

```json
{
    "agent_prelaunch": [
        "# Activate the agent's python environment ON THE BOARD",
        "# - uncomment and adjust:",
        "# source ~/perf_agent_env/bin/activate",
        "# Optional: the TREx engine graph on the agent's profiling page needs",
        "# graphviz (the dot executable + its python binding) and TensorRT's trex",
        "# package. Without them the graph is hidden. Uncomment to install once",
        "# (apt needs root):",
        "# sudo apt-get install -y graphviz",
        "# python -m pip install -q graphviz==0.20.3"
    ],
    "board_config": {
        "ip": "192.168.1.100",
        "port": 22,
        "username": "nvidia",
        "password": "<password>",
        "workspace": "/tmp/perf_agent_{TIME_NOW}"
    },
    "description": {
        "TensorRT Version": "10.13.3.7",
        "Platform": "NVIDIA ThorU Linux",
        "OS": "Ubuntu 20.04",
        "Architecture": "aarch64"
    },
    "pre_definitions": [
        "export LD_LIBRARY_PATH=/opt/TensorRT-10.13/lib:${LD_LIBRARY_PATH}"
    ],
    "post_definitions": [],
    "default_options": [
        "--profilingVerbosity=detailed",
        "--useCudaGraph",
        "--stronglyTyped",
        "--separateProfileRun",
        "--noDataTransfers",
        "--useSpinWait",
        "--verbose",
        "--maxAuxStreams=0"
    ],
    "profiling_command": [
        "/opt/TensorRT-10.13/bin/trtexec",
        "--onnx={onnx_model_path}",
        "{default_options}",
        "{timing_cache_option}",
        "{extra_options}"
    ],
    "timeout": 1800,
    "plugin_compiler": {
        "mode": "native",
        "command": [
            "/usr/local/cuda/bin/nvcc -shared -Xcompiler -fPIC -O2 -std=c++17",
            "-I/usr/local/cuda/include -L/usr/local/cuda/lib64",
            "-I/opt/TensorRT-10.13/include -L/opt/TensorRT-10.13/lib",
            "-lnvinfer -lnvinfer_plugin",
            "-gencode arch=compute_101a,code=sm_101a",
            "{input_file} -o {output_file}"
        ]
    }
}
```

## Complete example - REMOTE (agent on this x86 server)

The board lives in `remote_device` (forwarded to the agent, which reaches
it over SSH); `x86_workspace` is the task folder on this server. Every path
in the config still means the board - profiling happens there.

```json
{
    "agent_prelaunch": [
        "# Activate the agent's python environment ON THIS X86 SERVER",
        "# (the PerfView host) - uncomment and adjust:",
        "# source ~/perf_agent_env/bin/activate",
        "# Optional: the TREx engine graph on the agent's profiling page needs",
        "# graphviz (the dot executable + its python binding) and TensorRT's trex",
        "# package. Without them the graph is hidden. Uncomment to install once",
        "# (apt needs root):",
        "# sudo apt-get install -y graphviz",
        "# python -m pip install -q graphviz==0.20.3"
    ],
    "remote_device": {
        "ip": "192.168.1.100",
        "port": 22,
        "username": "nvidia",
        "password": "<password>",
        "workspace": "/tmp/profiling"
    },
    "x86_workspace": "/tmp/perf_agent_{TIME_NOW}",
    "description": {
        "TensorRT Version": "10.13.3.7",
        "Platform": "NVIDIA ThorU Linux",
        "OS": "Ubuntu 20.04",
        "Architecture": "aarch64"
    },
    "pre_definitions": [
        "export LD_LIBRARY_PATH=/opt/TensorRT-10.13/lib:${LD_LIBRARY_PATH}"
    ],
    "post_definitions": [],
    "default_options": [
        "--profilingVerbosity=detailed",
        "--useCudaGraph",
        "--stronglyTyped",
        "--separateProfileRun",
        "--noDataTransfers",
        "--useSpinWait",
        "--verbose",
        "--maxAuxStreams=0"
    ],
    "profiling_command": [
        "/opt/TensorRT-10.13/bin/trtexec",
        "--onnx={onnx_model_path}",
        "{default_options}",
        "{timing_cache_option}",
        "{extra_options}"
    ],
    "timeout": 1800,
    "plugin_compiler": {
        "mode": "remote",
        "command": [
            "/usr/local/cuda/bin/nvcc -shared -Xcompiler -fPIC -O2 -std=c++17",
            "-I/usr/local/cuda/include -L/usr/local/cuda/lib64",
            "-I/opt/TensorRT-10.13/include -L/opt/TensorRT-10.13/lib",
            "-lnvinfer -lnvinfer_plugin",
            "-gencode arch=compute_101a,code=sm_101a",
            "{input_file} -o {output_file}"
        ]
    }
}
```

Tips:

- The launch window remembers both configurations in this browser.
- Older configurations using the retired `compile_config` / `remote`
  sections are rejected on Submit - move the toolchain into
  `plugin_compiler.command` and the device into board_config /
  remote_device.
- The board session exports `PERFVIEW_SERVER` / `PERFVIEW_VIEW_ID` /
  `PERFVIEW_REFERENCE_URL` automatically, so the agent publishes its
  experiments back to this PerfView and links back to your selection.
