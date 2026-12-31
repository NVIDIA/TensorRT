# Skill: api-reference

The PerfView REST API. Everything answers the envelope
`{"status": "ok", "data": {...}}` / `{"status": "failed", "message": ...}`;
endpoints are POST unless marked GET. `{id}` below is the view_id from the
runtime context. For the always-current list with summaries:
GET `/api/meta/routes`.

## Views
- `/api/views/search` {keywords, page, pagesize, view_type?} - list/search views
- `/api/views/{id}/info` - one view's metadata (name, folder, files, profiles)
- `/api/views/{id}/metadata` - the parsed model metadata
- `/api/views/{id}/health-check` - lint the model (unused initializers, ...)
- `/api/views/{id}/model-tree` - the module/scope tree of node names
- `/api/views/{id}/update` / `/api/views/create` - modify/create views
- `/api/views/{id}/delete` - soft-delete a view (confirm with the user!)
- GET `/subgraph/{id}?layerids=1,2,3` - extract the given node ids into a
  standalone .onnx and stream it (THE download-cropped-subgraph endpoint;
  build via pv.subgraph_url())
- GET `/related_trex_view/{id}` - jump to the view's related trex view
- POST `/api/views/{id}/subgraphs/extract` then GET `/subgraphs/download` -
  per-engine-layer subgraph zip (needs TRT layerinfo)

## Files
- `/api/files/{file_id}/info`, GET `/api/files/{file_id}/download`
- `/api/views/{id}/files/attach` {file_id, ...} - attach a file to the view
- `/api/files/import/url` {file_url, ...} / `/api/files/upload` - bring files in
- `/api/files/profile-layers/from-logfile` - convert raw
  build logs into layers+profile json files (`onnx_missing` = the model path
  named by the log that does not exist on the server, so no model was linked)

## Subgraph tabs + profiling (see the profiling skill for the full recipe)
- `/api/views/{id}/subgraph/metas` - tabs with code + result files
- `/api/views/{id}/subgraph/execute` {code, name, load_onnx} - compile DSL
- `/api/views/{id}/subgraph/tabs/create` {code, name} / `tabs/delete` {name}
- `/api/views/{id}/profiling/run|status|terminate|console-log`
- GET `/api/views/{id}/profiling/files/{tab}/{file}` - download a result

## Issues (see the issues skill)
- `/api/views/{id}/issues`, `/api/issues/create|update`,
  `/api/issues/{issue_id}/delete`

## Perf agent (see the perf-agent skill)
- GET `/api/views/{id}/agent/tasks` (list) and GET
  `/agent/tasks/{task_id}/status`; POST submit/stop/delete subpaths

## Artifacts (permanent download links minted by this assistant)
- `/api/views/{id}/chat/artifacts/create` {source_path, name?} - copy a
  server file/directory into the artifact store, get {token, url, files}
- GET `/api/chat/artifacts/{token}` - download (single file direct,
  several as a zip); GET `/api/chat/artifacts/{token}/{filename}` for one
- run_python auto-publishes files written to PERFVIEW_OUTPUT_DIR (its
  result carries the artifact url)

## Chat (this assistant's own storage - do not modify)
- `/api/views/{id}/chat/sessions...`, `/api/views/{id}/chat/tools/run-python`
