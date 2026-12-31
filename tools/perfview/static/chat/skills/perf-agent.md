# Skill: perf-agent

The Perf Agent is an AI performance-optimization agent for this model. Its
RUN MODE decides where it executes: **native** = the agent runs ON the
board (recommended: better stability and performance), **remote** = the
agent runs on this PerfView x86 server and reaches the board over SSH.

## What the launch needs (all browser-local, never collected in chat)
- The GLOBAL **LLM Settings** (base URL / model / API key), shared with you
  (the chat agent). Missing -> open the window for the user:
  `run_js: pv.ui.llm_open_settings(null)`.
- One **launch configuration per mode**, kept independently by the launch
  window. Each holds the agent's profiling fields plus PerfView-side ones:
  `agent_prelaunch` (env-activation lines injected into the auto-generated
  startup script before any python), the board as `board_config` (native,
  stripped before the agent sees the config) or `remote_device` (remote,
  forwarded to the agent), and `x86_workspace` (remote: task folder on this
  server). The startup script itself is AUTO-GENERATED - nobody edits it.
- Anything missing -> open the launch window: `run_js:
  pv.ui.agent_open_new_session()` (or `open_panel("new_session")`).

## The fast path: the run_perf_agent tool
The live context reports readiness per mode. When ready, launching is ONE
call after the user confirms: `run_perf_agent({scope: "selection"})` (or
"model"; default follows the current selection). Pass `mode: "native"` or
`"remote"` to override the saved selection - prefer native when both are
ready. It submits with the saved configuration + global LLM settings
(secrets never pass through you), opens the Perf Agent Sessions panel and
follows the session live - its web UI opens automatically once running.
ALWAYS confirm with the user before launching: it occupies the board and
spends LLM tokens. The tool's errors are actionable (they say which window
to open); relay them instead of improvising.

Check the setup with `pv.perf_agent_settings()` -> {llm_configured, mode,
native_ready, remote_ready, native_error?, remote_error?, configured, host,
workspace, ...} (presence-only for secrets). Query sessions with query_api
on the endpoints below; summarize the session's history log when asked what
happened. The history log carries the state transitions AND the console
output for the whole session (newest 500 lines), so failures are usually
explained right there - read it before speculating.

## Manual API (advanced)
Sessions are managed under `/api/views/{view_id}/agent/tasks/` (all POST
unless noted, standard envelope).

## Endpoints
- GET `/agent/tasks` - list sessions (newest first): task_id, status
  (queued/preparing/uploading/launching/running/completed/stopped/error),
  status_message, history log, launched_url.
- POST `/agent/tasks/submit` - create a session. The page derives the whole
  payload (board credentials, workspace, LLM settings, the auto-generated
  startup script, the agent configuration with the mode injected and the
  PerfView-only fields stripped) from the saved per-mode configuration plus
  the global LLM Settings; prefer run_perf_agent over hand-building it.
- GET `/agent/tasks/{task_id}/status` - one session's state.
- POST `/agent/tasks/{task_id}/stop` - request termination.
- POST `/agent/tasks/{task_id}/delete` - delete the record (also stops a
  still-running session).
- GET `/agent/tasks/{task_id}/events` - SSE stream of state changes (the
  page already follows it; you normally poll status instead).

## Guidance
- Never invent or ask for passwords/API keys in chat; the saved
  configurations and the LLM Settings window own them.
- Recommend native mode when the user has no preference.
- A session's web UI URL appears in launched_url once status is "running".
- Summarize the history log entries when the user asks what happened.
