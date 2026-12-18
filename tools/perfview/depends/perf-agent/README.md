# Perf Agent

An LLM + skill driven optimization agent for model inference on TensorRT. Tell
it in the conversation what to optimize (an ONNX model, a project, ...) and
pick a target device: it analyzes the graph, profiles candidates with
`trtexec`, iterates on rewrite ideas (fusions, QDQ placement, custom plugins),
keeps accuracy consistent, and delivers a report with the best model and the
conversion script that produced it. It runs standalone (built-in web/terminal
frontends with their own LLM loop) or as a capability server driven by an
external agent harness such as Claude Code (see
[Third-Party Harness Integration](#third-party-harness-integration-skillmd--capability-server)).

![](./assets/snapshot.jpg)

## Highlights

- **Autonomous optimization loop**: an entry agent scopes the request and
  hands it to a workflow agent, which decomposes the task, spins up expert
  sub-agents in isolated ONNX execution environments, profiles every
  candidate and keeps what wins.
- **Real device profiling**: local `trtexec` or remote boards over SSH, with
  timing-cache reuse and robust interrupt/timeout cleanup.
- **Plugin path**: can generate, compile (CUDA) and benchmark TensorRT
  plugins (V2/V3) when graph rewrites are not enough.
- **Reusable experience**: successful optimizations are written back as
  examples (grouped by platform and TensorRT version, optionally shared via an
  example server) and loaded into future sessions.
- **Web UI**: live-streamed conversation with a clickable message map, a page
  per profiling run (file previews/downloads and PerfView), a Session Configuration panel (config, launch arguments,
  profiling runs) and one-click HTML/Markdown export.
- **PerfView native**: every profiling experiment can be published to a
  [PerfView](../../) server as comparable views, deep-linked back to the exact
  node selection the session was launched from.

## How It Works

```
you ──> chat (entry) ──> workflow agent ──> expert sub-agents ──> ONNX environments ──> trtexec profiling
                               │                                                              │
                               └── examples (reusable skills) <── reports/artifacts <────────┘
```

Agent prompts are English Jinja2 templates under `agents/` (roles + shared
fragments + per-platform knowledge); rendering uses `StrictUndefined`, so a
missing placeholder fails at startup instead of producing a silent half-prompt.

Roles are declared, not hard-coded: each `agents/roles/<role>.md` starts with
a JSON frontmatter giving its `tier`, a one-line `description`, its `tools`
and the `subagents` roles it may create.

| Tier | Roles | Job |
| --- | --- | --- |
| `entry` | `chat` | the agent the user talks to: scopes the request, starts the matching agent (a workflow for whole tasks, an expert directly for one narrow piece), relays questions and plans, reports the outcome and finishes the task |
| `workflow` | `onnx-trt-optimization` | runs one kind of task end to end (here: one ONNX model's TensorRT latency) and plans/dispatches experts |
| `expert` | `onnx-graph-optimization-expert`, `tensorrt-pluginv3-expert`, `tensorrt-pluginv2-expert` | executes one delegated piece and reports back |

`CreateNewSubagent` only offers a role the roles it lists (`["*"]`: every
role except the entry, which is what `chat` uses), and all roles
share one delegation contract (`agents/fragments/handoff.md`): a task brief
that quotes the user's request verbatim on the way down, a handoff report
(outcome, key results, where things are, deliverables, open items) on the way
up. A new task type is just a new role file: `chat` can start it right away.

The agents work autonomously. Any agent can still ask the user directly with
the `AskUser` tool when it cannot continue without them (missing information,
or a decision such as trading accuracy for speed); agents run one at a time,
so the answer always reaches the asking agent. The question is shown once,
as the asking tool call itself (the web UI renders an `AskUser` call as a
question card whose status turns from waiting to answered or canceled; a
`RunBash` deletion approval appears inside that command's card), and the
page enters an answering state: the next message
the user sends is the answer (messages queued before the question stay
queued), while ESC / Stop cancel only the question - the agent gets
"canceled" back and continues. In autorun mode the default reply answers.
Workflow agents brief every expert with where the baseline profiling result
lives (environment and variable) and the exact profiling arguments to reuse.

Every agent can run shell commands with `RunBash` (bash, in its workspace,
with a timeout; ESC / Stop kill it). A command that runs `rm` is shown to the
user first and runs only after an explicit "yes" - any other answer, ESC or
Stop blocks it (so autorun never deletes files) - unless the session runs in
permissive mode:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PERF_AGENT_SHELL_PERMISSIVE` | unset | `1`/`true`/`yes`/`on` runs every `RunBash` command without asking |
Every run is recorded in a timestamped session directory for later inspection.

Execution environments are persistent Python namespaces with built-ins such
as `load_onnx_from_path`, `run_tensorrt_profiling` and graph helpers; no
model is preloaded - the agents load what the user points them to
themselves. As a memory optimization, after every execution every ONNX object and every
numpy array or bytes/bytearray object above a size limit is removed from the variables the code
created (searched at any depth): a variable that is such an object is
deleted, inside containers/objects only the offending member is removed
(dict entry deleted, list/tuple element set to `None`, attribute deleted),
so models and large tensors live as files in the agent workspace and
environments only remember their paths. Cloning an
environment deep-copies its variables (modules and un-copyable values are
shared). Both knobs are environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PERF_AGENT_EXEC_MEMORY_CLEANUP` | `1` | `0`/`false`/`off`/`no` disables the post-execution cleanup |
| `PERF_AGENT_EXEC_CLEANUP_SIZE_MB` | `20` | numpy arrays and bytes/bytearray objects larger than this many MB are removed |

The agent system prompts are rendered from the same settings: the memory
cleanup rules (and the stated size limit) appear only when the cleanup is
enabled, otherwise the prompts describe a plain persistent namespace.

## Requirements

- Python 3.10+ for the editable package; Python 3.11+ for the pinned
  `requirements.txt` (NumPy 2.4 / pandas 3 require it)
- TensorRT and a working `trtexec` binary (on the profiling target)
- `sshpass` and SSH access when profiling remote devices

## Installation

Recommended: editable install from a checkout (prompts, configs and templates
are loaded from the checkout):

Keep `LICENSE` and `THIRD-PARTY-NOTICES.md` with standalone copies. A
non-editable wheel does not contain the runtime prompt/config/template tree;
use the editable install or run `main.py` from the complete directory.

```bash
pip install -e .

perf-agent --mode web
perf-agent --version
```

Alternative, pinned dependencies via uv:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv env && source env/bin/activate
uv pip install -r requirements.txt
python main.py --mode web
```

For remote profiling: `sudo apt install sshpass -y`.

## Quick Start

1. Configure the LLM endpoint (get an API key from your LLM provider):

```bash
export LLM_API_BASE=https://your-llm-provider/v1   # required (OpenAI-compatible endpoint)
export LLM_MODEL=your-model-name                   # required
export LLM_API_KEY=sk-xxx                          # required
export LLM_MAX_TOKENS=128000                       # output cap of every request
export LLM_CONTEXT_WINDOW=1000000                  # the model's context window (history is compacted at 80%)
export AGENT_EXAMPLE_SERVER=          # optional shared example server (host:port,
                                      # "discover" for UDP lookup; empty = local examples only)
```

2. Run:

```bash
# Interactive web UI (recommended to watch and steer the agent); tell the
# agent what to optimize in the conversation
python main.py --mode web --config configs/70-thoru-10.13.3.7.json

# Unattended batch run: the first message must say what to optimize
python main.py --mode autorun --config configs/70-thoru-10.13.3.7.json \
    --first-reply "Optimize the ONNX model /path/to/model.onnx."
```

The agent never assumes an input at launch: it learns what to optimize (an
ONNX model path, a project folder, ...) from the conversation.
`--first-reply` sends that first message automatically in any mode (PerfView
uses it to hand over the model it launched the session for).

Whether profiling runs locally or on a remote device is decided by the
config's top-level `mode` field (`"native"` or `"remote"`), not by a CLI
flag - see Profiling Configuration below.

`autorun` replies automatically whenever the workflow pauses for input;
`web` serves the UI (open the printed URL, default `http://127.0.0.1:8080`).

Both front-ends use a Claude-Code-style persistent input: type at ANY time.
Messages sent while an agent is running are queued and injected into the
running agent's conversation between steps; when the agent is idle they are
delivered immediately. In the terminal, ESC recalls the newest queued message
back into the input box (when the queue is empty, ESC interrupts the running
agent, killing in-flight profiling safely); inside tmux the session-level
`mouse` option is switched on while running (and restored on exit, Ctrl-C
included) so the wheel keeps scrolling the message stream. On the web, queued
messages show in a compact floating card above the input with per-message
send-now / remove controls.

`/ask a<N> <question>` (terminal command, or the Ask button at the web
header's top right) asks a parallel READ-ONLY question to a fork of
`agent_00N` without disturbing the run: the fork may inspect environments
but not modify them (new variables must use the `__ask_` prefix) and is
deleted right after answering. In the terminal, Ctrl+W toggles the ask
window (pinned above the input) and Shift+Up/Down pages it with a one-line
overlap; on the web the Ask button opens a floating window - draggable,
resizable, with an `@ agent` chip in the input's corner to pick the target
agent. Ask conversations are stored separately (`ask-history.jsonl`) and
never mix with the main history or exports.

Every session stores its effective launch options (`launch_options.json`
in the session folder). Ctrl-C prints the session path and the exact
resume command; `--load-session <folder>` restores the stored options
(so no other argument is needed) and any flag you pass explicitly
overrides the stored value. Every agent (entry, workflow and experts) is
rebuilt with its role and its (compacted) history from the creation records
in `history-raw.jsonl`, so the conversation continues where it stopped;
Python environments and plugin ids are not persisted, files on disk are.

Smoke test (no real optimization, just a full round trip):

```bash
python main.py --mode=autorun --first-reply="The model is assets/example.onnx. Deliver nothing and finish the task immediately."
```

## Preflight Checks

Startup validates the environment before the session begins and prints a
checklist. Fatal issues (✖) stop the program immediately; warnings (⚠) only
degrade optional features:

- ✖ autorun without `--first-reply` on a new session (nothing says what to
  optimize), unreadable/invalid config JSON, required config fields absent,
  invalid `profiling_command` placeholders
- ✖ `trtexec` and every plugin from `--staticPlugins=`/`--plugins=` options
  missing on the profiling target (checked locally for `mode: "native"`, or
  over SSH on the device for `mode: "remote"`)
- ✖ `mode: "remote"` without a `remote_device` section, remote device
  unreachable within the timeout (with retries), SSH login failure, or
  `sshpass` not installed (a dedicated `plugin_compiler.remote_device` is
  probed the same way)
- ✖ `LLM_API_BASE` / `LLM_MODEL` / `LLM_API_KEY` unset, prompt resources
  (`agents/`) missing
- ✖ remote plugin compilation with no device information available (native
  profiling + `plugin_compiler.mode: "remote"` + no
  `plugin_compiler.remote_device`)
- ⚠ `plugin_compiler` missing/broken or its compiler not found locally
  (plugin compilation unavailable), `PERFVIEW_SERVER` unset

## Profiling Configuration

Runtime behavior is controlled by a JSON config (sample:
`configs/70-thoru-10.13.3.7.json`):

| Field | Meaning |
|-------|---------|
| `mode` | **first field**: `"native"` (profile on this machine) or `"remote"` (every path in the config refers to the remote device; `remote_device` becomes mandatory) |
| `remote_device` | `{ip, port, username, password, workspace}`; only read when `mode` is `"remote"` (`workspace` = remote working directory for uploads/results, default `/tmp/profiling`) |
| `description` | human-readable notes about the profiling environment |
| `pre_definitions` | shell exports / setup commands run before profiling |
| `post_definitions` | optional shell commands appended after setup |
| `default_options` | default `trtexec` flags |
| `profiling_command` | the command template that launches profiling; a single string or an array of lines joined with spaces |
| `plugin_compiler` | how TensorRT plugins are compiled: `mode` + `command` (see below) |
| `timeout` | maximum profiling time in seconds |

A remote-profiling config carries the device at the top level:

```json
{
    "mode": "remote",
    "remote_device": {
        "ip": "192.168.1.100",
        "port": 22,
        "username": "nvidia",
        "password": "nvidia",
        "workspace": "/tmp/profiling"
    },
    "description": { "...": "..." },
    "profiling_command": "...",
    "plugin_compiler": { "...": "..." }
}
```

`configs/116-thoru-10.16.1.11-remote.json` is a complete remote reference.
With `"mode": "native"` the `remote_device` section is simply absent.

### Plugin Compilation (`plugin_compiler`)

```json
"plugin_compiler": {
    "mode": "native",
    "timeout": 600,
    "command": [
        "/usr/local/cuda/bin/nvcc -shared -Xcompiler -fPIC -O2 -std=c++17",
        "-I/usr/local/cuda/include -L/usr/local/cuda/lib64",
        "-I/opt/TensorRT-10.13.3.7/include -L/opt/TensorRT-10.13.3.7/lib",
        "-lnvinfer -lnvinfer_plugin",
        "-gencode arch=compute_101a,code=sm_101a",
        "{input_file} -o {output_file}"
    ]
}
```

`command` is a user-defined bash command - a single string, or an array of
lines joined with spaces (recommended). `timeout` (optional, seconds, default
600) bounds one compile. The command must use exactly two placeholders:
`{input_file}` (the rendered `.cu` source) and `{output_file}` (the `.so` to
produce) - include paths, libraries, `-gencode` arch flags etc. are entirely
up to the command.

`plugin_compiler.mode` selects **where the command runs**. For remote
compilation an optional `plugin_compiler.remote_device` (same shape as the
top-level `remote_device`) selects a dedicated compile machine; when omitted,
the top-level `remote_device` is inherited. Remote compilation with no
device information available at all is rejected at startup.

How the compile mode combines with the profiling `mode`:

| compile `mode` | profiling `mode` | `{input_file}`/`{output_file}` | transfers |
|--------|-----------|--------------------------------|-----------|
| `native` | `native` | local paths | none |
| `native` | `remote` | local paths | the `.so` is **uploaded** to the profiling device automatically; later runs use the remote path |
| `remote` | `remote` | remote paths on the compile device | the `.cu` is uploaded before compiling; when the compile device IS the profiling device the `.so` stays in place, otherwise it is bridged automatically (downloaded, then uploaded to the profiling device) |
| `remote` | `native` | remote paths on the compile device | the `.cu` is uploaded, and the `.so` is **downloaded** back automatically for local profiling |

When `remote` compilation inherits the profiling device, the compiled `.so`
lands directly where profiling expects it. With a dedicated compile device
that differs from the profiling device, you are responsible for the path
being reachable from the profiling side.

Notes:

- `default_options` apply to both full-graph and subgraph profiling. Options
  like `--loadInputs` / `--inputIOFormats` should be given to the agent in
  conversation instead - they can break subgraph profiling, and the agent
  strips them there automatically.
- `plugin_compiler` only matters when plugin-based optimization is used.

## Command-Line Options

| Option | Meaning |
|--------|---------|
| `--config` | profiling configuration JSON |
| `--mode` | `autorun` or `web` |
| `--port` | web server port (`0` = auto-assign a free port) |
| `--exp-name` | experiment name suffix for the session directory (default `profiling`) |
| `--first-reply` | first user message, sent automatically when a new session starts (any mode): what to optimize plus requirements; required for `autorun` |
| `--default-reply` | automatic reply in `autorun` mode whenever the workflow waits for input |
| `--reference-perfview-url` | deep link back to the launching PerfView view/selection (defaults to `$PERFVIEW_REFERENCE_URL`); shown as a "Reference PerfView" button in the web UI |
| `--example-server` | address of a shared example server; empty (the default) uses local examples only, `discover` looks one up via UDP broadcast; the `AGENT_EXAMPLE_SERVER` environment variable overrides it |
| `--load-session` | resume from an existing session folder |
| `--disable-rich-print` | plain terminal output |
| `--save-intermediate-models` | keep every profiled model's weights (`model.data`) in the session folder; by default they are deleted as soon as each profiling run finishes, while the graph-only `model.onnx` (a few KB to MB) is always kept for PerfView export and the node statistics |

## The Web UI

`--mode web` serves a single-page UI (PerfView design language) with:

- the live conversation: streamed thinking/tool output, syntax-highlighted
  code, collapsible tool results, markdown rendering;
- a **message map** rail on the left: one block per message, profiling runs
  enlarged and heat-colored by latency (green -> red), hover tooltips, click
  to jump;
- **View Files** buttons on profiling results (and the `[view]` links the
  agents write) open the run's page `/profilings/<id>`:
  - key numbers: GPU latency (median), kernel count, summed kernel time,
    ONNX node count;
  - the top kernels (type, tactic, latency, share, fused ONNX nodes) and bar
    charts of kernel latency per layer type and ONNX nodes per op type;
  - the TREx engine graph, opened at 1:1 from its top: the wheel scrolls
    it, Ctrl/Cmd + wheel zooms, drag pans, fit / 1:1 buttons and SVG
    download - rendered with TensorRT's `trex` package (TensorRT Engine
    Explorer, `tools/experimental/trt-engine-explorer` in the TensorRT
    repository) and graphviz's `dot`, both optional: install them in the
    agent's environment to get the graph, without them it is simply
    absent; rendered on
    its own up to `PERF_AGENT_TREX_AUTO_RENDER_MAX_NODES` ONNX nodes
    (environment variable, default 500), on a button click above that or
    always when it is `0`;
  - every file the run produced (model, console log, layer info / profile
    JSON, script, inputs) with a preview (pretty JSON, text, ONNX graph
    summary) and a download;
  - **Open in PerfView**, disabled with an explanation when the session has
    no PerfView server.

  The Reference PerfView link sits in the header;
- **Session Configuration**: workspace, launch arguments, the config file
  content, every profiling run (with jump-to-message) and the rendered agent
  prompts;
- **Export...**: save the transcript as a standalone HTML page or Markdown;
- a persistent composer with a message queue: messages typed while the agent
  works collect in a floating PENDING MESSAGES card centered above the input,
  with per-message controls (send now - interrupts the agent and delivers
  immediately - and remove, both with hover tooltips) plus a Stop button that
  interrupts the running agent safely.

## PerfView Integration

The agent publishes profiling experiments to a running PerfView server as
comparable views. The address comes from the `PERFVIEW_SERVER` environment
variable - there is **no default**; while it is unset, a profiling run's
page still shows its files but disables Open in PerfView and says why. Sessions launched from PerfView's Perf Agent dialog
receive everything automatically:

- `PERFVIEW_SERVER`: the PerfView server to publish to
- `PERFVIEW_VIEW_ID`: the view the session was launched from
- `PERFVIEW_REFERENCE_URL`: deep link back to that view with the launching
  node selection highlighted

The client lives in `functions/perfview_cli.py` and mirrors PerfView's
`cli/perfview/cli.py` (v2 `/api` routes).

## Session Outputs

Each run creates `sessions/<timestamp>-<exp-name>/`:

- `history-raw.jsonl` - the raw LLM message history (replayable with
  `--load-session`). It always keeps every original message, also after
  context compaction (below)
- `history-show.jsonl` - the complete display messages shown by the UI
  (streaming fragments are never persisted); replayed when the web page
  reconnects
- `agent_001/`, `agent_002/`, ... - one directory per agent
  - `env_XXX/profile_XXX/` - profiling artifacts: `model.onnx`,
    `profiling.sh`, `console.log`, `layer_info.json`, `profile.json`,
    `timing.cache`, plus `inputs/` (real input data) and dumped output
    binding files (when `requires_output_tensors=True`). The profiled
    model's weights (`model.data`) exist only while trtexec runs and are
    deleted afterwards unless `--save-intermediate-models` is given; the
    graph-only `model.onnx` is kept for PerfView export and the profiling
    page's node statistics
  - `workspace/` - deliverables: `optimization_report.md`,
    `optimized_model.onnx`, `optimization_script.py`
  - `plugins/` - generated plugin sources and binaries (`plugin_001.cu`/`.so`)

**Context compaction.** Before each LLM request an agent estimates its
prompt size (the provider-reported size of the previous request plus the
messages added since). Above 80% of `LLM_CONTEXT_WINDOW` it compacts, never
touching the system prompt or the most recent rounds (up to 25% of the
window):

1. Old tool results over 2000 characters (except subagent reports) are
   replaced by a pointer to their record in `history-raw.jsonl`. This needs
   no LLM call and is enough when it brings the prompt to half of the
   threshold.
2. Otherwise the LLM summarizes the older conversation into one message -
   user requirements verbatim, progress, working state (environments,
   variables, files, profiling ids), findings and open items - which also
   points at `history-raw.jsonl` for the full original history.

`history-raw.jsonl` is append-only, so every original message survives; the
agent recovers cleared or summarized details with the built-in
`load_raw_history(agent_name=..., tool_call_id=..., contains=...)`, which the
placeholders and the summary name explicitly. A `--load-session` resume
replays these steps and starts from the compacted state. If the provider still rejects a prompt as too long, the agent compacts
and retries that round once.

Capability-server sessions (see below) use the same root with a
`sessions/<timestamp>-capability-<sid>/` folder: `<sid>_agent/workspace/` for
deliverables and `<sid>_agent/profiling/` for profiling artifacts; there is no
history file - the conversation lives in the driving harness.

## Third-Party Harness Integration (SKILL.md + capability server)

The agent core can be driven by an external agent harness (Claude Code,
Codex, or anything that can run shell commands) instead of the built-in
LLM loop. Two pieces make this work:

- **The capability server** (`python -m perf_agent.capability_server`) - an
  ephemeral localhost HTTP API exposing the agent core without the LLM:
  rendered expert system prompts per role, the named Python execution
  environments (ONNX loading, all graph helpers and `run_tensorrt_profiling`
  live inside them; ONNX objects and large arrays/bytes are cleaned up after each execution), the example database, and memory management
  (delete environments / sessions, stop the server). It prints
  `base_url: ...` on startup, binds to localhost only (no authentication),
  replies to everything in plain text (LLM-friendly: raw markdown for
  documents, `key: value` lines for structured results), and exits after an
  idle timeout or `DELETE /server`. `--save-intermediate-models` keeps the
  profiled model weights in its session folders (deleted after each run by
  default, as in the built-in frontends).
- **[SKILL.md](SKILL.md)** - the skill file that teaches a harness how to use
  the server: the non-negotiable rules (the instructions endpoint is the
  mandatory optimization workflow and MUST be loaded by the leader agent and
  every subagent; long execs go through async jobs; profiling runs serially;
  free memory as you go) and the endpoint reference. It intentionally contains
  no internal addresses and covers nothing but the server workflow.

To integrate with Claude Code, copy the skill file into a skills folder and
start Claude Code as usual:

```bash
# project-level (available when Claude Code runs inside this repository)
mkdir -p .claude/skills/perf-agent
cp SKILL.md .claude/skills/perf-agent/SKILL.md

# or user-level (available in every project on the machine)
mkdir -p ~/.claude/skills/perf-agent
cp SKILL.md ~/.claude/skills/perf-agent/SKILL.md
```

Then simply ask it to optimize a model for TensorRT; the skill triggers on the
request, starts the server, creates a session and follows the rendered
instructions. No LLM_API_* variables are needed in this mode - the harness
brings its own model. For other harnesses, feed them SKILL.md as context (or
convert it to their skill format); everything harness-specific lives in that
one file, while the optimization workflow itself is always fetched live from
`GET /sessions/{id}/instructions` so prompt updates never require skill
updates.

The system prompts render differently per frontend (the `harness` template
variable: `web` / `terminal` / `server`), so the server-driven instructions
replace built-in orchestration tools with harness-subagent rules and plain
file paths automatically.

## Remote Profiling Lifecycle

With `"mode": "remote"` (device fields at the top level of the config), the
agent uploads the model + profiling script, runs remotely and downloads
results back. When real input tensors are provided (`input_tensors_dict`),
the locally written input `.bin` files are uploaded to
`<workspace>/<run>/inputs/` and `--loadInputs` uses the device-side paths.
When outputs are requested (`requires_output_tensors=True`, default `False`),
`--dumpRawBindingsToFile` is added and the dumped output binding files are
downloaded back afterwards so outputs can be compared locally; this dump
lengthens the measured latency, so pure performance runs keep it off. Cleanup of
interrupted/timed-out runs is engineered, not hoped for:

- the script starts under `setsid` in its own process group; the group id is
  recorded in `run.pid` on the device;
- on interrupt/timeout the agent kills the recorded group over a fresh SSH
  connection and verifies it is gone (a warning is printed if anything
  survives, e.g. stuck in GPU driver IO);
- a disconnect trap on the device kills the group the moment the SSH session
  drops; local ssh processes get SIGTERM before SIGKILL so the remote side
  notices immediately;
- the kill path was verified both with a fake SSH transport and end to end
  against real devices (interrupt mid-build leaves no process behind).

## Troubleshooting

- Profiling fails immediately: verify `trtexec` exists and the path in
  `profiling_command` is correct.
- Remote profiling fails: check SSH connectivity, credentials and `sshpass`.
- Web UI shows nothing: confirm the port and that `/health` responds.
- Runs time out: raise `timeout` in the config.
- PerfView buttons error: export `PERFVIEW_SERVER` (or launch from PerfView).

## Repository Layout

- `main.py` - thin entry point (argument handling in `perf_agent/cli.py`)
- `perf_agent/` - the agent implementation
  - `cli.py` / `web.py` / `terminal.py` - entry point and the two front-ends
  - `session.py` - the session: creates and restores agents by role, relays
    user messages, and implements the session-scoped tools
  - `agent.py` / `llm.py` - agent chat loop + streaming chat-completion client
  - `definitions.py` - English system prompts rendered with Jinja2 from `agents/`
    (per-frontend conditional rendering via the `harness` variable)
  - `environment.py` / `profiling.py` - Python execution environments
    (persistent namespaces + post-execution memory cleanup) and trtexec
    profiling (local/remote)
  - `capability_server.py` - localhost HTTP API exposing the agent core to
    third-party harnesses (see [SKILL.md](SKILL.md))
  - `example_store.py` - the platform-scoped example database
  - `tools.py` - tool registry (JSON schemas + bindings)
- `functions/` - standalone helpers: plugin compilers/templates,
  the PerfView client, the example server
- `agents/` - English prompt templates (`roles/`, `fragments/`,
  `knowledge/<platform>.md`)
- `examples/` - reusable optimization examples by platform and TRT version
- `configs/` - profiling configs · `static/` - web UI (third-party libs under
  `static/depends/`) · `assets/` - bundled sample model and images ·
  `sessions/` - run outputs
