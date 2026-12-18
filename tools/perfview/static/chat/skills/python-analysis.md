# Skill: python-analysis

Run server-side python with the run_python tool. Environment variables:
PERFVIEW_MODEL_PATH (the view's model file), PERFVIEW_VIEW_ID and
PERFVIEW_OUTPUT_DIR (see below). `onnx`, `numpy`, `requests` and the
standard library are available. Output = stdout+stderr interleaved in real
order (unbuffered), truncated at 20k characters; hard timeout 60s. Print
what you want to see.

Memory hygiene (models can be huge; the server is shared):
- Each run is a fresh short-lived process - all memory is released when it
  exits. Never load a model just to "cache" it for a later call.
- Reduce, then release: compute the numbers/files you need, `del` the loaded
  model and any big numpy arrays as soon as they are consumed, especially
  before slow tail work (API calls, file writes).
- One load per run: load the model once into one variable; do not keep
  multiple copies alive (e.g. keep either the original or the
  shape-inferred model, not both).
- Never print tensors or long lists - print aggregates (shapes, counts,
  min/max/mean); bulk data belongs in PERFVIEW_OUTPUT_DIR files.

## Downloadable files
Anything the code writes into os.environ["PERFVIEW_OUTPUT_DIR"] survives
the run and is AUTO-PUBLISHED: the tool result's `artifact` field carries a
permanent download url (one file downloads directly, several become a
zip). Give it to the user as a link: `[download](pv://open?url=<url>)`.

```python
import os, onnx
m = onnx.load(os.environ["PERFVIEW_MODEL_PATH"])
out = os.path.join(os.environ["PERFVIEW_OUTPUT_DIR"], "first_100_nodes.onnx")
onnx.save(onnx.utils.Extractor(m).extract_model(  # or any file you build
    [i.name for i in m.graph.input], [m.graph.node[99].output[0]]), out)
print("saved", out)
```

To publish an EXISTING server file/directory instead, POST
`/api/views/{view_id}/chat/artifacts/create` with
`{"source_path": "/abs/path", "name": "bundle-name"}` via query_api - the
source is copied, and the returned url never expires.

## Recipes

Op-type histogram:
```python
import os, onnx, collections
m = onnx.load(os.environ["PERFVIEW_MODEL_PATH"])
print(collections.Counter(n.op_type for n in m.graph.node))
```

Shape inference and IO shapes:
```python
import os, onnx
m = onnx.shape_inference.infer_shapes(onnx.load(os.environ["PERFVIEW_MODEL_PATH"]))
for v in list(m.graph.input) + list(m.graph.output):
    dims = [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
    print(v.name, dims)
```

Weight statistics (find large initializers):
```python
import os, onnx
from onnx import numpy_helper
m = onnx.load(os.environ["PERFVIEW_MODEL_PATH"])
sizes = sorted(((t.name, numpy_helper.to_array(t).nbytes) for t in m.graph.initializer),
               key=lambda x: -x[1])[:20]
for name, nbytes in sizes: print(f"{nbytes/1e6:8.2f} MB  {name}")
```

Notes:
- Load the model once per call; each call is a fresh subprocess.
- For long outputs, aggregate in python and print a summary.
- To download other view files first, combine with query_api (check the
  method per endpoint - GET /api/meta/routes or the api-reference skill has
  the authoritative list) or ask the user.
