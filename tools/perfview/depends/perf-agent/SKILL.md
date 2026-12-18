---
name: perf-agent
description: Optimize model inference on TensorRT (an ONNX model, a PyTorch project, ...) by driving the Perf Agent capability server - a local HTTP API providing the expert system prompts (a mandatory optimization workflow), named Python environments with TensorRT profiling inside, and the optimization example database. Use when the user asks to optimize a model for TensorRT, profile TensorRT performance, or run a Perf Agent workflow.
---

# Perf Agent ONNX Optimization

You (the harness agent) drive the optimization yourself through the
capability server. It exposes the agent core WITHOUT an LLM: rendered expert
system prompts, named Python environments (ONNX loading, graph-analysis
helpers and `run_tensorrt_profiling` all live INSIDE the environments), and the optimization example database. You are the optimizing
agent; the server is your laboratory.

Prerequisite: a local checkout of the perf-agent repository with its
requirements installed; `sshpass` for remote profiling. The standalone
frontends (the tool's own LLM loop) and the profiling-config schema are
documented in the repository's `readme.md` - this skill only covers driving
the capability server.

## Non-negotiable rules

1. **The instructions endpoint is the law - and it contains a MANDATORY
   step-by-step optimization workflow.** Immediately after creating a
   session, fetch `GET {base_url}/sessions/{sid}/instructions?role=onnx-trt-optimization`
   and execute it step by step. It is not background reading: it prescribes,
   in order, (1) baseline profiling FIRST (before any structure inspection),
   (2) analysis of kernels and graph, (3) an explicit optimization task plan,
   (4) **stopping for user confirmation of the plan before executing**,
   (5) serial execution and verification of each optimization, (6) result
   merging with ONNX Runtime equivalence validation, (7) iteration, and
   (8) mandatory deliverables: the optimization report, the optimized model,
   a pattern-based standalone optimization script (all written to the
   workspace), plus writing back genuinely new findings as examples. Skipping
   or reordering these steps produces an invalid optimization - if the user's
   request conflicts with a step (e.g. the device is offline so baseline
   profiling is impossible), say so explicitly and get the user's agreement
   instead of silently dropping the step. The same document also defines the
   environment contract, the platform knowledge and the accuracy standards
   (cosine sim / absdiff thresholds) your verification must use.
2. **Every subagent must load its instructions too.** When you dispatch a
   subagent, its task description MUST order it to first fetch
   `GET {base_url}/sessions/{sid}/instructions?role=onnx-graph-optimization-expert`
   and obey it before touching any environment. A
   subagent working without these instructions produces invalid work.
3. **Anything that may run long goes through async exec.** Code calling
   `run_tensorrt_profiling` takes 5-15+ minutes: always send it to
   `.../exec?async=true` (a query parameter - the body stays raw python
   code) and poll the job every 15-30 seconds. Never run two profilings at
   the same time - the device serializes.
4. **Free memory as you go.** ONNX environments can hold gigabytes. `DELETE`
   environments you no longer need, `DELETE` the session when the task is
   done, and `DELETE /server` if the server was started only for this task.

## Step-by-step

### 1. Start the server (skip if the user already has one running)

```bash
cd <perf-agent-repo>
python -m perf_agent.capability_server --port 0 --idle-timeout 3600
```

The first stdout line is `base_url: http://127.0.0.1:<port>` - remember it.
Run the server in the background and keep the process handle so you can stop
it later. It binds to localhost only (no authentication) and exits by itself
after the idle timeout. Every response is plain text: documents come back as
raw markdown, structured results as short `key: value` lines, errors as an
`error: ...` line with a matching HTTP status.

Prompts are provided in English. Optional: `--example-server host:port`
connects a shared example database.

### 2. Create a session

Ask the user what to optimize (for example an ONNX model path or a project)
and which `configs/*.json` profiling config to use (the config decides local vs remote profiling and the target
platform; configs contain device credentials - private ones are named
`*-localtest*.json` and are gitignored; the schema is in the repository
`readme.md`).

```bash
curl -s -X POST $BASE/sessions \
  -d '{"config_path": "configs/<config>.json"}'
```

(Query parameters work too: `POST "$BASE/sessions?config_path=..."`.)

The session does not know what to optimize: pass the user's answer (e.g. the
model path) and requirements to the master agent in its task description.

The response is `key: value` lines: `session_id`, `initial_env` (the
baseline environment), `agent_name` (pass it as
`agent_name` to `run_tensorrt_profiling`), `workspace_folder` (a local
directory - use your own file tools there for deliverables), platform info
and the number of loaded examples.

### 3. Fetch and obey the master instructions

```bash
curl -s "$BASE/sessions/$SID/instructions?role=onnx-trt-optimization"
```

The response is the raw markdown document itself (no JSON wrapper). From this
point on, it governs your work; this skill only covers transport.

### 4. Work through the HTTP API

Complete endpoint reference - request and exact response format (every
response is plain text; on failure ANY endpoint instead returns a single
`error: <message>` line with a 4xx/5xx status):

| Endpoint | Request | Response format |
| --- | --- | --- |
| `GET /healthz` | - | `alive; sessions: <N>` |
| `POST /sessions` | small JSON body or query params: `config_path` | `key: value` lines: `session_id`, `agent_name`, `platform`, `tensorrt_version`, `platform_family`, `initial_env`, `envs`, `session_folder`, `workspace_folder`, `examples_loaded`, `instructions_roles` |
| `GET /sessions` | - | the same summaries, blank-line separated; `no sessions` when empty |
| `GET /sessions/$SID/instructions?role=<role>` | role: `onnx-trt-optimization` (default) or `onnx-graph-optimization-expert` | the rendered instructions - one raw markdown document |
| `GET /sessions/$SID/envs` | - | one `env_xxx: <description>` line per environment; `no environments` when empty |
| `POST /sessions/$SID/envs/$ENV/exec` | body = raw python code (multi-line text, `--data-binary`) | the code's printed output verbatim; on a python error, an error report with the traceback in a fenced block |
| `POST .../exec?async=true` | same body | 4 lines: `status: running`, `job_id: jobNNN`, `env: ...`, `started_at: ...` |
| `GET /sessions/$SID/jobs/$JOB` | poll every 15-30 s | while running: the same 4 status lines; when finished: `status: done` + `job_id: ...` + blank line + the output verbatim |
| `POST /sessions/$SID/envs/$ENV/clone?description=..` | - (the clone starts with a copy of every variable created in the source env) | `cloned env_001 -> env_002` (409 `error:` line while code is executing there) |
| `DELETE /sessions/$SID/envs/$ENV` | - | `deleted env_002; remaining environments: env_001` (409 `error:` line while code is executing there) |
| `GET /sessions/$SID/examples` | - | the `<examples>` schema block (name + description per example) |
| `GET /sessions/$SID/examples/<name>` | - | the example - one raw markdown document |
| `POST /sessions/$SID/examples?name=..&short_description=..` | optional `is_trt_specific=true`; body = raw markdown content | `stored example: <full_timestamped_name>` |
| `DELETE /sessions/$SID` | - | `deleted session s001 and all its environments` |
| `DELETE /server` | - | `stopping` (the process then exits; 409 `error:` line while execs are still running - retry when they finish, or pass `?force=true`) |

The exec body is plain text and the response is the raw printed output -
write the code exactly as you would in a file:

```bash
curl -s -X POST $BASE/sessions/$SID/envs/$ENV/exec --data-binary @- <<'PY'
model = load_onnx_from_path("/abs/path/model.onnx")
ops = {}
for node in model.graph.node:
    ops[node.op_type] = ops.get(node.op_type, 0) + 1
print(ops)
PY
```

(`--data-binary` preserves newlines; `-d` would mangle them.)

**Work on the model through exec - never with your own tools.** Inside an
environment, `load_onnx_from_path(path)` returns the
preprocessed `onnx.ModelProto`, and
`build_consumers_producers_and_initializer_maps(model)` builds its lookup
maps (consumers, producers, initializers, nodes by name), next to
`numpy`/`onnx` helpers - the instructions document them all. Inspect the graph, apply subgraph rewrites
and validate with onnxruntime INSIDE the environment; do not open or edit
the ONNX files with your own tools.

Environment state persists between exec calls (one long-lived Python
namespace per env), except that after each exec the memory cleanup removes every ONNX object
and large numpy array / bytes object from your variables (only the offending members;
the cleanup note at the end of the output reports how many were removed) - profile
in-memory models directly and `save_onnx_model` into the workspace only the models
that must outlive the exec (the instructions spell out the rules). Exec output is truncated server-side at the same limit
the built-in agents get - print selectively. Plugin expert agents are not
available through the capability server - do not plan plugin strategies.

### 5. Finish and clean up

Follow the instructions' delivery steps (report, optimized model and
pattern-based script written into `workspace_folder`). Then release memory:

```bash
curl -s -X DELETE $BASE/sessions/$SID   # whole session
curl -s -X DELETE $BASE/server          # stop the server
```

Only stop the server if you started it (or the user asks).
