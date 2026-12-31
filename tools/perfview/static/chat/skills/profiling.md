# Skill: profiling

Run the TensorRT profiling pipeline on a subgraph of this view. The
pipeline compiles DSL code into an ONNX model, executes a SAVED platform
script on the device it describes, fetches the result files and attaches
them to the tab.

## The fast path: the run_profiling tool
The live context lists the platform scripts saved in this browser. When at
least one exists, profiling the current selection is ONE call:
`run_profiling({platform: "<saved name>"})` (platform optional - defaults
to the user's current one). It generates the DSL code from the selection,
creates/updates the `chat_profiling` tab and starts the run. NEVER ask the
user for board credentials or trtexec flags when a saved platform exists -
the script already contains everything; you only pick it by name. Confirm
which platform to use when several are saved and the user did not say.

Then monitor (step 3 below). On success SHOW the results:
`run_js: return await pv.open_subgraph_editor("chat_profiling", "profile.json")`
opens the editor on that tab with the chosen result file in view ("ONNX
View", "profile.json", "console.log", the Trex svg, ... - the call returns
the available file list). Only fall back to the manual API below for
custom tabs/code.

## Manual pieces (advanced)
1. **Tab + code**: profiling runs against a named subgraph tab. For the
   current selection the DSL code is
   `run_js: return pv.render.get_subgraph_codelines_python().join("\n")`.
   List existing tabs (with their code and result files):
   POST `/subgraph/metas` -> `data.meta = {tab_name: {code, profiling_files,
   attached_files}}`.
2. **Platform scripts**: `run_js: return pv.profiling_platforms()` ->
   `{current, platforms: [names]}`. The script contents stay opaque - do
   not read or display them; if none exist, ask the user to add one in the
   Subgraph Editor (U key -> Profiling tab).

## Run and monitor
1. (optional, to validate the code first) POST `/subgraph/execute` with
   `{code, name, load_onnx: true}` - compile errors return
   running_status "error" with the traceback.
2. POST `/profiling/run` with
   `{code, name, profiling_script, force: false}`.
   `data.flag == "exist_profiling_pipeline"` means a run is active: ask the
   user before retrying with `force: true` (it terminates the running one).
3. Poll POST `/profiling/status` with `{name}` every few seconds.
   States: preparing -> running -> fetching -> postprocessing ->
   `success` | `error` | `terminated` (terminal). Relay `message` so the
   user sees progress; stop polling on a terminal state.
4. On error, POST `/profiling/console-log` with
   `{name, start_pos: 0, num_lines: 200}` -> `{lines, current_pos}` (pass
   current_pos back to tail incrementally) and summarize the failure.
5. Results: re-fetch `/subgraph/metas`; the tab's `profiling_files` are
   downloadable at GET `/api/views/{view_id}/profiling/files/{name}/{file}`.
6. POST `/profiling/terminate` with `{name}` stops a running pipeline.

## Guidance
- Confirm the tab name and platform with the user before launching.
- A run takes minutes: poll, report progress between polls, and keep the
  round budget in mind (poll every few seconds, not every round).
- The interactive path is the Subgraph Editor's Profiling tab (open with
  `run_js: pv.render.show_subgraph_preview()`); prefer it when the user
  wants to watch the console live.
