# Skill: subgraph-extraction

Extract a region of the model as a standalone ONNX model.

## Download the selection as .onnx (ONE step - use this first)
The server extracts and streams any node set directly:
`GET /subgraph/{view_id}?layerids=<comma-separated 1-based ids>`
Build it with `run_js: return pv.subgraph_url()` (uses the current
selection; pass an id array for an explicit set) and hand it over as
`[download subgraph](pv://open?url=<that url>)`. No python, no upload -
this is the same endpoint the page's own download dialog uses.

## Selection helpers
1. Select the target nodes: `select_nodes` or `pv.select([...])`.
2. Complete the region like the F/G hotkeys:
   - `run_js`: `pv.render.automatic_complete_select_nodes()` (close the
     subgraph wrapped by the selection, "F")
   - `run_js`: `pv.render.automatic_connect_nodes_to_model_input()` (connect
     the selection back to the model inputs, "G")
   Running F first usually gives a well-formed, runnable subgraph.

## Interactive flow (when the user wants to SEE or edit it)
`run_js`: `await pv.open_subgraph_editor()` opens the Subgraph Editor with
the selection's generated python code, live preview and profiling. The
code itself: `pv.render.get_subgraph_codelines_python().join("\n")`.

## Other extraction paths (advanced)
- Bulk per-engine-layer extraction (needs TensorRT layerinfo): POST
  `/api/views/{view_id}/subgraphs/extract` builds a zip of every engine
  layer's subgraph; download at GET `/api/views/{view_id}/subgraphs/download`.
- Custom protobuf-level surgery: run_python with onnx against
  PERFVIEW_MODEL_PATH, writing results into PERFVIEW_OUTPUT_DIR for a
  download link (see the python-analysis skill).

Tips:
- The selection summary (total latency of the region) is `get_selection`.
- Large selections: prefer the F/G helpers over listing hundreds of ids.
