### Common Knowledge (All Platforms)

1. **Write every ONNX node for the opset the model imports.** An operator's inputs and attributes depend on the opset version: a node built for another version fails `onnx.checker` or the TensorRT ONNX parser, and in some cases is accepted but computes something different.
   - Read the model's opset before creating or editing nodes: `opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))`. Operators of other domains (e.g. `com.microsoft`, plugin domains) follow the version imported for their own domain.
   - Do not rely on memory for an operator's signature. `onnx.defs.get_schema(op_type, opset)` returns the definition in effect for that opset: check its `inputs` (name, order, optional or required) and `attributes` before building the node.
   - Fit the node to the model, never the model to the node: do not edit `opset_import` and do not run `onnx.version_converter` unless the user asks for it, because that changes every node in the model.
   - Parameters that moved from an attribute to an input are 1-D `int64` tensors, normally added as initializers. To leave out an optional input that precedes a used one, pass the empty name `""` in its position.
   - Validate every edited model before profiling with `onnx.checker.check_model(model, full_check=True)`; for a model above 2 GB, pass the saved file path instead of the in-memory model.
   - Operators whose signature changes with the opset (attribute -> input):

     | Operator | Older opsets | Newer opsets |
     | --- | --- | --- |
     | `Split` | up to 12: part sizes in the `split` attribute | 13-17: part sizes as the optional 2nd input `split` (no attribute); 18+: the 2nd input `split` OR the `num_outputs` attribute, never both (`num_outputs` = equal parts, the last one smaller if the size does not divide evenly) |
     | `Squeeze` | up to 12: optional `axes` attribute | 13+: optional 2nd input `axes` |
     | `Unsqueeze` | up to 12: required `axes` attribute | 13+: required 2nd input `axes` |
     | `ReduceSum` | up to 12: `axes` attribute | 13+: optional 2nd input `axes`, plus the `noop_with_empty_axes` attribute |
     | `ReduceMean`, `ReduceMax`, `ReduceMin`, `ReduceProd`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, `ReduceLogSumExp`, `ReduceSumSquare` | up to 17: `axes` attribute | 18+: optional 2nd input `axes`, plus `noop_with_empty_axes` |
     | `Slice` | up to 9: `starts`/`ends`/`axes` attributes | 10+: inputs `starts`, `ends`, optional `axes`, `steps` |
     | `TopK` | up to 9: `k` attribute | 10+: 2nd input `K` (one-element tensor) |
     | `Pad` | up to 10: `pads`/`value` attributes | 11+: inputs `pads`, optional `constant_value`; 18+: also optional `axes` |
     | `Clip` | up to 10: `min`/`max` attributes | 11+: optional inputs `min`, `max` |
     | `Resize` | 10: inputs `X`, `scales` | 11-12: `X`, `roi`, `scales` required, `sizes` optional; 13+: `roi`, `scales`, `sizes` all optional (give either `scales` or `sizes`) |

   - `Softmax`, `LogSoftmax` and `Hardmax` change meaning, not only signature: up to opset 12 the input is flattened to 2-D at `axis` (default 1) and normalized over all trailing dimensions together; from opset 13 it is normalized along `axis` alone (default -1). Both agree only when `axis` is the last dimension.

2. **Optimize repeated subgraph patterns first.** Most of a model's latency usually sits in a few subgraph structures that repeat many times (transformer layers, attention / RoPE / MLP blocks, backbone stages, per-head branches). A pattern's weight is the summed latency of all its instances, so a modest per-instance gain on a pattern repeated N times outweighs a large gain on a one-off node.
   - Find the patterns in the graph, cost them with the profile: identify structures that repeat in the ONNX graph (same op-type chain, connectivity and shapes - e.g. once per layer, or once per Q/K/V branch), give each instance the latency of the kernels whose `ONNXNames` contain its nodes (a kernel shared by several instances counts once), and rank the patterns by the summed latency of all their instances.
   - Kernel names only hint at repetition: fusion with neighboring nodes can compile two instances of one pattern into differently named kernels covering slightly different node sets, so grouping by exact `TacticName` misses instances.
   - Solve a pattern once, on one instance, then apply it to every instance by matching structure (op types, connectivity, shapes), never node names, and measure the gain on the full model.
   - Instances of one pattern may differ (shapes, constants, precision, fusion with neighbors): check the rewrite's preconditions on each instance and leave the ones that do not match unchanged.
