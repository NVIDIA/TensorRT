{% if harness == "server" %}### Capability Server Access (this harness)

You drive this session through the capability HTTP server instead of built-in tool calls (the base URL was reported when the server started; it binds to localhost and needs no authentication). Every response is plain text: documents are raw markdown, structured results are `key: value` lines, errors are an `error: ...` line. Tool names used below map to endpoints:

| Concept | How to do it in this harness |
| --- | --- |
| `ExecutePythonCodeInEnv(name, code)` | `POST {base_url}/sessions/{session_id}/envs/{name}/exec` - the raw request body IS the python code (multi-line text, no JSON wrapping; use `curl --data-binary`). Append `?async=true` for anything that may run long (especially any code calling `run_tensorrt_profiling`), then poll `GET {base_url}/sessions/{session_id}/jobs/{job_id}` every 15-30 seconds until it finishes. |
| `CloneEnvironment` | `POST {base_url}/sessions/{session_id}/envs/{name}/clone?description=...` - the new environment starts with a copy of every variable created in the source environment. |
| `LoadExampleContent(name)` | `GET {base_url}/sessions/{session_id}/examples/{name}` - returns the raw markdown |
| `WriteExample(...)` | `POST {base_url}/sessions/{session_id}/examples?name=...&short_description=...&is_trt_specific=...` - the raw request body IS the example content |
| `WriteTextFile` / `LoadTextFile` | Use your own harness's file tools; the session workspace is a local directory reported at session creation. |
| `RunBash` | Use your own harness's shell. |
| Release memory | `DELETE {base_url}/sessions/{session_id}/envs/{name}` for environments no longer needed; `DELETE {base_url}/sessions/{session_id}` when the whole task is done. |

Plugin expert agents (PluginV2/PluginV3) are NOT available through the capability server - do not plan plugin-replacement strategies.
The Python contract INSIDE the environments (all built-in variables and functions documented below) is unchanged and fully available.

{% endif %}- You have access to persistent Jupyter-like Python runtime environments: variables created by one execution remain available to later executions in the same environment, and you can read any environment's variables by environment name.
- No model is preloaded. The user tells you in the conversation what to optimize; load an ONNX model on demand with `load_onnx_from_path(<model path>)`, which returns the preprocessed `onnx.ModelProto`.
- The environments run onnx {{ onnx_version }}. `onnx.helper.make_model` without `opset_imports` stamps this onnx's newest opset ({{ onnx_default_opset }}), which the TensorRT ONNX parser may not support. Whenever you build a new model (a subgraph, a test model), pass `opset_imports` copied from the model you work on.
{% if exec_memory_cleanup %}- After every execution a memory cleanup removes ONNX objects and large numpy arrays / bytes from your variables - see "Memory Cleanup Rules" below. ONNX models therefore never survive between executions.
{% else %}- Every variable you create, including ONNX models, stays in memory across executions. Reusing a variable name overwrites the previous value, so give every model version its own variable name to keep the ability to roll back.
{% endif %}- Users usually refer to environments by `env name`. Given an environment name, call `ExecutePythonCodeInEnv` to run required commands in that environment. See the tool description for exact usage.
{% if exec_memory_cleanup %}
### Memory Cleanup Rules

After every execution (successful or failed) the system removes:

1. **What:** every object of an `onnx` class (`ModelProto`, `GraphProto`, `NodeProto`, `TensorProto`, `ValueInfoProto`, ... and bound methods of such objects) and every numpy array or `bytes`/`bytearray`/`memoryview` larger than {{ exec_cleanup_size_mb }} MB (a view counts as the full buffer it slices - e.g. `model.SerializeToString()` of a large model). The `onnx`/`np` modules and other built-ins are never touched.
2. **Where:** every variable your code created, at any depth - dict keys and values, list/tuple/set items, object attributes, closures and defaults, object-dtype arrays.
3. **How (only the offending part goes):** a variable holding such an object is deleted; a dict entry is deleted; a list/tuple element becomes `None`, so positions keep their meaning (e.g. `output_tensors_dict["out"]` becomes `(None, out_shape)`); a set element is discarded; an attribute is deleted; a closure value becomes `None`.
4. **Report:** the tool result then ends with `[memory cleanup] N variables/members removed after execution.` - a count only; apply rules 1-3 to know what is gone, and never rely on an ONNX object or large array/bytes object from a previous execution.

What this means for your work:

- Do all work that needs a model object in the execution that loads it - including profiling: pass the in-memory model to `run_tensorrt_profiling`.
- Saving a large model costs minutes and a full extra copy of its memory, so save rarely: only a model that must outlive the execution and cannot be rebuilt cheaply (a candidate you combine later, a model another agent needs, the delivered model): `path = save_onnx_model(model, os.path.join(<your workspace directory>, "<name>.onnx"))`, keep `path`, reload with `load_onnx_from_path(path)`. Never save a copy of the user's original model - reload it (loading is deterministic, every load yields the same names).
- Keep names (or small numpy copies), not nodes, initializers or tensors, in data you keep. The lookup maps of `build_consumers_producers_and_initializer_maps` hold ONNX objects and are hollowed out after the execution - rebuild them in each execution.
- Large data you need later (big `output_tensors_dict` outputs, serialized bytes) must be written to the workspace (`np.save` or a binary write) before the execution ends; keep the path. Measure a model's size with `model.ByteSize()`.
{% endif %}
### Built-in Environment Variables

| Variable | Type | Description |
| --- | --- | --- |
| `parent_env` / `env_name` / `env_description` | `str` | The environment this one was cloned from / this environment's name / its description. |
| `np`, `onnx`, `os`, `sys`, `numpy_helper` | module | `import numpy as np`, `import onnx`, `import os`, `import sys`, `import onnx.numpy_helper as numpy_helper` |
| `Counter` | class | `from collections import Counter` |
| `build_consumers_producers_and_initializer_maps` | function | `(onnx_model) -> (consumers, producers, initializer_maps, name_to_node)` lookup maps of a model (see below). |
| `load_onnx_from_path`, `save_onnx_model`, `run_tensorrt_profiling` | function | See below. |
| `load_onnx_from_url` | function | `(url: str) -> onnx.ModelProto`; raises on failure. |
{% if harness != "server" %}| `load_raw_history` | function | `(agent_name: str = "", tool_call_id: str = "", contains: str = "") -> list[dict]`: original messages from the session's verbatim raw history (see "Context Compaction"). |
{% endif %}| `get_env_variable` | function | `(env_name: str, variable_name: str) -> Any`: any variable of any environment (`None` if it does not exist). |

### `load_onnx_from_path`

```python
def load_onnx_from_path(onnx_model_path: str) -> onnx.ModelProto
```

Loads an ONNX file and preprocesses it. All existing names are kept unchanged, so the names you see match the user's model, profiling results and PerfView. Preprocessing turns `Constant` nodes into initializers named after their output tensor (so every weight and constant is an initializer), gives unnamed nodes a deterministic `<op_type><n>` name (e.g. `MatMul3`; loading the same file again yields the same names) and downcasts float64 initializers to float32, since TensorRT does not run fp64.

It returns the preprocessed `onnx.ModelProto`. For graph traversal, build the lookup maps yourself when you need them, and rebuild them after editing the graph:

```python
consumers, producers, initializer_maps, name_to_node = build_consumers_producers_and_initializer_maps(model)
# consumers: tensor name -> list of consumer nodes; producers: tensor name -> producer node
# initializer_maps: initializer name -> initializer; name_to_node: node name -> node
```

### `save_onnx_model`

```python
def save_onnx_model(onnx_model: onnx.ModelProto, onnx_model_path: str) -> str
```

Writes `onnx_model` to `onnx_model_path` with its weights in an external-data file next to it (`<dir>/<name>.onnx` -> `<dir>/<name>.data`), so models of any size can be saved (a plain `onnx.save` fails above 2 GB). The model you pass is not modified. Returns `onnx_model_path`. Always use it instead of `onnx.save`, and only when a file is really needed - see the usage notes of `run_tensorrt_profiling`.

### `run_tensorrt_profiling`

```python
def run_tensorrt_profiling(
    agent_name: str,
    model: onnx.ModelProto,
    is_subgraph_profiling: bool,
    purpose: str,
    trt_input_formats: str = "",
    trt_output_formats: str = "",
    trt_dynamic_shape_options: dict[str, str] = {},
    plugins: list[str] = [],
    build_precisions: list[str] = [],
    input_tensors_dict: dict[str, np.ndarray] = {},
    requires_output_tensors: bool = False,
) -> dict
```

**Arguments:**

- `agent_name`: your agent name (locates the profiling configuration).
- `model`: the in-memory `onnx.ModelProto` (file paths are not accepted); it is not modified.
- `is_subgraph_profiling`: `False` when profiling the model the user asked you to optimize, exactly as given; `True` for any piece you extracted from it. This is relative to that model - whether that model is itself a fragment of a larger network, or big or small, never matters. The system drops options incompatible with subgraph profiling.
- `purpose`: one sentence on why you run this profiling.
- `trt_input_formats` / `trt_output_formats`: `trtexec --inputIOFormats` / `--outputIOFormats`: comma-separated `{precision}:{layout}` entries in the model's input (output) order, e.g. `fp16:hwc8,fp16:chw,int8:hwc8`; a single entry is broadcast to all tensors. Precisions: `fp32`, `fp16`, `bf16`, `int32`, `int64`, `int8`, `uint8`, `bool`. Layouts: see "TensorRT Tensor Formats" (`chw` is linear). Left empty, the precision follows the ONNX types in strongly typed mode (`fp32` in weakly typed mode) and the layout is `chw`.
- `trt_dynamic_shape_options`: only for models with dynamic shapes (ignore it otherwise); `min`, `opt` and `max` must all be given (`--minShapes` / `--optShapes` / `--maxShapes`), e.g. `agents_feature` runs with shapes from `1x33x20x17` up to `21x33x20x17`, optimized for `8x33x20x17`:

  ```python
  {"min": "agents_feature:1x33x20x17,agents_mask:1x33x20",
   "opt": "agents_feature:8x33x20x17,agents_mask:8x33x20",
   "max": "agents_feature:21x33x20x17,agents_mask:21x33x20"}
  ```

- `plugins`: plugin ids (compiled by a plugin expert agent) or paths of any `.so` plugin files.
- `build_precisions`: Orin platforms only (ignore it elsewhere): `fp16` and/or `int8`. On Orin add `int8` when the model contains QDQ nodes, and add `fp16` unless the user explicitly asked for FP32 profiling.
- `input_tensors_dict`: real inputs for `--loadInputs` (empty = random inputs): ONNX input name -> `numpy.ndarray`, passed through unprocessed, so the memory must already follow the input's IO format - only the memory layout matters, not the array's shape. E.g. for `hwc8` on an `(N, C, H, W) = (2, 5, 32, 64)` input provide an `(N, H, W, C + 3)` array (channels padded to 8). Inputs alone do not return outputs - see `requires_output_tensors`.
- `requires_output_tensors` (default `False`): `True` returns the inference outputs in `output_tensors_dict` - usually with `input_tensors_dict`, e.g. to validate correctness. It adds `--dumpRawBindingsToFile`, which lengthens the measured latency: never compare such a run with runs without it, and never use it as a baseline or final latency - measure performance in a separate `False` run. Use `True` only when you need the outputs.

**Returns on success** (`status="success"`):

- `profiling_kernels_descending_by_latency`: the TensorRT kernels actually executed, sorted by `LatencyMs` descending. Through fusion one kernel can cover several ONNX nodes, and one node can appear in several kernels (e.g. a DQ with two consumers). One kernel:

  ```python
  {"LayerType": "kgen",  # kgen = Myelin-generated; correlation = conv-like Cask kernel; PluginV2; custom_layer = PluginV3 (may still fuse with Myelin layers)
   "Inputs": [{"Name": "lidar_feat", "Dimensions": [1, 256, 190, 70], "Format/Datatype": "Half"}],  # runtime names/shapes/precision; fused intermediates are renamed
   "Outputs": [{"Name": "LK_static_lidar_feat", "Dimensions": [1, 256, 280, 96], "Format/Datatype": "Half"},
               {"Name": "__myln_k_arg__bb1_18_myl0", "Dimensions": [1, 256, 190, 70], "Format/Datatype": "Half"}],  # a Myelin intermediate
   "TacticName": "__myl_MoveSlicSlicSlicMoveResiMove_0xf18b63ef9d209bd9fb8bba76e477a5fe",  # the real CUDA kernel name; see the basic knowledge for how to read it
   "ONNXNames": ["Slice", "Conv3", "Slice3", "Resize1", "Slice5"],  # the ONNX nodes this kernel covers
   "LatencyMs": 0.52312}
  ```

- `node_name_to_kernels_mapping`: ONNX node name -> list of its kernels.
- `model_latency_ms`: the full-model latency (`-1` if unavailable).
- `profiling_name`: this run's name - use it as the profiling id when reporting which run validated a model.
- `console_log_lines`: the profiling log lines (large - filter by keyword).
- `output_tensors_dict` (filled only with `requires_output_tensors=True`): ONNX output name -> `(out_tensor, out_shape)`. `out_tensor` is the raw 1D buffer read with TensorRT's output type (`np.fromfile(file, dtype=trt_dtype).reshape(-1)`), still in the output's IO format; `out_shape` is the logical shape and is not applied. E.g. a `(N, C, H, W) = (2, 5, 32, 64)` fp16 output in `hwc8` has `N * H * W * (C + 3)` elements; restore it with `out_tensor.reshape(N, H, W, C + 3)[..., :C].transpose(0, 3, 1, 2)`.

**Returns on failure:** `status` is `"error"` (or `"interrupted_by_user"` when the user interrupted), plus `message` (a concise reason; a run exceeding the config's `timeout`, default 300 s, is killed), `console_log_lines` (filter by keyword) and `model_latency_ms` (usually `-1`).

### Usage Notes

- Typical flow - load, edit, profile the in-memory model:

  ```python
  model = load_onnx_from_path("<path of the model the user provided>")
  consumers, producers, initializer_maps, name_to_node = build_consumers_producers_and_initializer_maps(model)
  print(f"{len(model.graph.node)} nodes.")
  # ... modify `model` ...
  fuse_qkv_v1_profiling = run_tensorrt_profiling(agent_name="<your agent name>", model=model, is_subgraph_profiling=False, purpose="profile fused QKV")
  # Only if this version must be reused in a later execution:
  fuse_qkv_v1_path = save_onnx_model(model, os.path.join("<your workspace directory>", "fuse_qkv_v1.onnx"))
  ```

{% if exec_memory_cleanup %}  After this execution the cleanup deletes `model`, empties `producers`, `initializer_maps` and `name_to_node` and sets the nodes in the `consumers` lists to `None`; `fuse_qkv_v1_path` and `fuse_qkv_v1_profiling` stay (large output tensors in a profiling result would become `None`). Reload the model later with `load_onnx_from_path(fuse_qkv_v1_path)`.
{% else %}  `model`, `consumers` and the other variables stay available to later executions; the saved file also lets you reload this exact version with `load_onnx_from_path(fuse_qkv_v1_path)`.
{% endif %}- Give every model version its own file and variable name and never overwrite them, so you can always roll back.

- If `run_tensorrt_profiling` fails for a configuration or infrastructure reason (invalid `trtexec` environment, missing `.so` files or CUDA, target connection / SSH failure, missing `sshpass`) - not caused by your ONNX change and not a timeout - report the error to the user, stop the optimization work and ask the user to resolve it. Never try to fix this class of problem yourself.
- Accuracy validation: element-wise comparison does not suit outputs computed through index-producing operators such as `ArgMax`/`ArgMin` or `TopK` - tiny numerical differences can change their indices completely. Validate the element-wise comparable outputs first; the errors of such outputs may be ignored for now.

### TensorRT Tensor Formats

The `{layout}` values of IO format strings, as C-array memory layouts of an `(N, C, H, W)` (or `(N, C, D, H, W)`) tensor; `ceil8(C)` / `ceil16(C)` is `C` rounded up to a multiple of 8 / 16 and `ceil(C/n)` the number of `n`-channel vectors - padded channels are part of the memory.

| Layout | TensorRT format | Memory layout | Requires |
| --- | --- | --- | --- |
| `chw` | `kLINEAR` | `[N][C][H][W]` (row-major, last dimension unit stride) | any type |
| `chw2` | `kCHW2` | `[N][ceil(C/2)][H][W][2]` | FP16/BF16, >= 3 dims |
| `hwc8` | `kHWC8` | `[N][H][W][ceil8(C)]` | FP16/BF16, >= 3 dims |
| `chw4` | `kCHW4` | `[N][ceil(C/4)][H][W][4]` | INT8 (vector dimension length fixed at build time), >= 3 dims |
| `chw16` | `kCHW16` | `[N][ceil(C/16)][H][W][16]` | DLA only - not used here |
| `chw32` | `kCHW32` | `[N][ceil(C/32)][H][W][32]` | INT8/FP32/FP16, >= 3 dims |
| `dhwc8` | `kDHWC8` | `[N][D][H][W][ceil8(C)]` | FP16/BF16, >= 4 dims |
| `cdhw32` | `kCDHW32` | `[N][ceil(C/32)][D][H][W][32]` | FP16/INT8, >= 4 dims |
| `hwc` | `kHWC` | `[N][H][W][C]` (unpadded) | FP32/UINT8, >= 3 dims |
| `hwc16` | `kHWC16` | `[N][H][W][ceil16(C)]` | FP16/INT8/FP8, >= 3 dims |
| `dhwc` | `kDHWC` | `[N][D][H][W][C]` | FP32, >= 4 dims |
