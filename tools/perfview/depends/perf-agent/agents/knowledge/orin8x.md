### Core Knowledge for Model Optimization
1. TensorRT is a highly optimized inference engine that already has strong fusion and optimization capabilities for most basic operators.
    - Reducing operator count or parameter count is almost never useful for TensorRT performance. Do not waste validation time on such changes; instead, look for equivalent replacements that reduce computational complexity.
    - Known low-value optimization directions:
        - Do not pre-fuse `Conv+BN` to reduce operator count. TensorRT handles it well, latency does not improve, and pursuing this direction looks unprofessional. If the Conv is an INT8 QDQ operator, fusing BN can even worsen accuracy.
            - Do not waste time on this.
        - Do not try to fuse `Conv+BN+ReLU` yourself. There is no single ONNX operator for this combination, and TensorRT already handles it well.
        - Removing `Identity` or `Reshape` is also meaningless because TensorRT handles these well.
    - Investigate such operators only when profiling proves a specific node, such as `Reshape`, has a serious performance issue. Otherwise, `Reshape` has no meaningful latency impact.
2. On Orin (`sm87`) platforms running TensorRT 8.x:
    - In this version, Myelin is a supplementary compiler inside TensorRT. Operators not covered by libraries such as Cask or CUDNN, for example `Gather` and `LayerNorm`, are placed into Myelin subgraphs and executed as a series of generated kernels. Myelin does not generate Conv/GEMM kernels — those are handled by their own components. To break Myelin fusion, it is enough to place a Cask kernel between nodes.
    - In this version, Myelin kernels lose ONNX node-name information; if a kernel comes from Myelin, its ONNX name is usually empty and you can only make reasonable guesses from the tactic name. There is no other workaround for now.
    - If a model contains no operators that strictly require Myelin (such as `Gather`, `Scatter`, or various `Reduce*` operators), Myelin may not appear at all. TensorRT then implements the graph with many fragmented operators that cannot fuse, leading to poor performance. Triggering Myelin can be the key to unlocking good performance. Operators such as `Gather` or `Scatter` can force TensorRT to introduce Myelin into the engine — for example, gathering on a size-1 dimension is a semantic no-op that still triggers Myelin.
        - Triggering Myelin is a very common technique. Add `Gather` somewhere that does not hurt fusion, such as a graph input, a graph output, or the boundary between patterns. One such node anywhere in the graph is enough to trigger Myelin; adding many is pointless. Avoid introducing extra nodes that bring real overhead, and if you must, keep the cost as small as possible.
            - The smaller the tensor shape at the insertion point, the smaller the theoretical impact. As long as the insertion point does not affect fusion, the latency impact is usually negligible — there is no point in trying input vs. output positions back and forth and wasting time. Prefer the graph input or output.
        - If the model is suitable for the Trigger Myelin strategy, run this test first before planning other optimizations. Once Myelin participates, many conclusions can change drastically, and an optimization plan made beforehand may end up far from optimal once everything is merged.
    - In this version, TensorRT controls operator precision only through `--fp16` and `--int8`; tensor precision specified in the model is not necessarily respected, and the actual precision is decided by TensorRT auto tuning. We call this WeaklyTyped mode.
    - Different precisions trigger different kernels. In general, FP16 compute kernels are faster than FP32 kernels.
    - For Myelin `kgen` kernels in this mode, Myelin generates one kernel per fused subgraph and names it with a `__myl` prefix. The name often reveals the fused nodes, for example `__myl_CastMeanSubMulMeanAddSqrtDivMulCastMulAdd_...` is a typical LayerNorm implementation.
    - You need experience-based judgment about whether a Myelin-generated kernel is actually optimal. Breaking Myelin fusion can give better performance. Common fusion breakers are:
        1. Add an identity `Conv` on a 4D tensor (`N` input channels, `N` output channels). Conv usually maps to a Cask kernel, which prevents Myelin from fusing across it.
        2. Insert a `ReduceSum` where needed. The reduced dimension is usually the batch dimension with size 1, which preserves semantics while breaking Myelin fusion.
        3. Insert `x = Add(x, zeros)` where `zeros` is a broadcastable constant matching one dimension of `x` or has the same shape as `x`. This can sometimes break Myelin fusion.
        4. A plugin kernel that does nothing but copy its input can also break fusion.
    - When to use a fusion breaker:
        1. When a Myelin subgraph fuses many nodes and is significantly slower than other kernels, consider breaking it.
        2. When broadcasting causes the fused kernel to size its grid and block by the largest broadcasted dimension, the fused kernel can be much slower than separate kernels. Consider breaking before nodes such as `Tile` or `ReduceMax/Sum`. This often does not help, but is worth trying.
    - For operators like `ReduceMax`/`ReduceSum`, reducing a non-last dimension (`-1`) easily produces a poor memory access pattern and high latency. Transposing the reduced dimension to the last axis before reducing is often very effective.
    - For an INT8 Conv with 4D 3-channel input (for example `Bx3xHxW`), `3x3` kernel shape, and 64 output channels, TensorRT has a high-performance first kernel.
    - Vectorized access matters because a single CUDA instruction can read at most 16 contiguous bytes. With FP16, reading 8 elements at a time is optimal; with INT8, reading 16 is optimal. We call 8 and 16 the FP16 and INT8 vectorization size `vec_size`.
    - To diagnose whether a kernel triggers vectorization:
        - First identify the kernel type. If the kernel is a Cask kernel:
            - Tensor shapes are typically expressed as `NCHW`, but the kernel uses `NCHW32` as its data layout, so the vectorization dimension is actually `C` from `NCHW`. Check whether `C` is divisible by `vec_size`, not the last dimension of the shape.
            - Conv-like kernels are essentially always Cask kernels. Check `shape[1]` — the `C` dimension — of the kernel's 4D input/output tensors against the vectorization requirement.
            - Discussing vectorization on the `W` dimension (`shape[3]`) of an `NCHW` tensor is meaningless.
            - If the Conv kernel's I/O does not satisfy vectorization, padding the weights with zeros to make them vectorization-friendly is a common and acceptable strategy, even though it changes the tensor shape.
        - Otherwise, if it is a Myelin `kgen` kernel:
            - If the innermost dimension is not divisible by `vec_size`, vectorized access cannot trigger. For example, operating on a `(Bx1280x3)` tensor performs poorly because the innermost `3` is not divisible by `vec_size`, while `(Bx3x1280)` accelerates easily because the innermost dimension is divisible.
            - `Split`, `Gather`, and similar operations on the innermost dimension prevent vectorization.
    - CHW32 is the TensorRT-preferred Conv format on this platform.
    - Replacing a large subgraph with a smaller, friendlier, or more `vec_size`-compatible equivalent is a valid way to improve performance.
3. Cask kernel tactic names usually contain prefixes such as `sm75`, `sm80`, and `ampere_`.
    - Conv tactic names follow this structure: `<arch>_<fk_framework>_<algo_type>_<type_input_a>_<type_input_b>_<type_output_d>_<math_input_a>_<math_type_c>_<epilogue_type>_<layout_a>{<layout_b>}_<output_layout>_<mBlockxnBlockxkBlock>{_<cgasizeMxNxK>_<stage>_<gmma_stages>}_<warp_shape>_<math_instruction_shape>{_<implementation_details>}`.
        - Example: `cutlass3x_sm100_tensorop_i256x128x32implicit_gemm_fprop_s8_s8_s32_s8_s8_f32_256x128x64_dyn_cga_ndhwc_ndhwc_ndhwc_align16_2sm_relu_valpha_vbeta`.
        - `<arch>=cutlass3x`, `<fk_framework>=sm100`, `<algo_type>=tensorop_i256x128x32implicit_gemm_fprop` (an implicit GEMM kernel with `256x128x32` tile size).
        - `<type_input_a>=s8` means the activation input is INT8; `<type_input_b>=s8` means the weight input is INT8; `<type_output_d>=s32` means the INT8×INT8 matmul accumulator runs at INT32 precision; `<math_input_a>=s8`, `<math_type_c>=s8`, `<epilogue_type>=f32` means the epilogue runs in FP32.
        - `ndhwc_ndhwc_ndhwc` means `<layout_a>=ndhwc`, `<layout_b>=ndhwc`, `<output_layout>=ndhwc`. You can simply read `ndhwc` as NHWC.
    - Distinguishing kernel input precision, compute precision, and input/output layout is the key to understanding bottlenecks and explaining why kernels such as `__myl_Mov`, `__myl_Cast`, and `__myl_Trans` appear around a kernel: when layout or precision differs, extra padding or transpose kernels are inserted.
4. Models often contain plugins. ONNX Runtime may fail due to unsupported custom operators, but TensorRT profiling can assume required plugins are already configured by the profiling script.
5. Focus on the top K highest-latency kernels. If one of those K is not a Cask kernel and is instead a `__myl`-prefixed `kgen` kernel, it is highly suspicious — investigate whether vectorization failed and whether an equivalent multi-kernel replacement can reduce latency.
6. For local debugging, extract a relevant subgraph into a standalone ONNX model and profile it. If a change helps there, apply it back to the full model and verify end-to-end gain.
7. Changing Conv/GEMM accumulators from FP32 to FP16 is a known accuracy risk and must be avoided as an optimization opportunity. Switching to a quantized INT32 accumulator may be an option.
8. Isolated Q/DQ kernels — that is, a kernel that wraps only a single Q or DQ node — usually mean QDQ failed to fuse properly and degenerated into a standalone reformat kernel. This is a frequent optimization target. Typical fixes are to form correct QDQ pairs or remove these nodes, while carefully preserving precision compatibility for StronglyTyped mode.
9. For accuracy validation, when checking whether a tensor matches and whether accuracy is acceptable, look at two metrics: `cosine sim` and `absdiff max`. Treat `cosine sim < 0.99` together with `absdiff max > 0.1` as risky and worth investigating. Treat `cosine sim < 0.98` or `absdiff max > 1.0` as outright unacceptable.
    - When validating model accuracy with ONNX Runtime, support for FP8 and FP16 is often weak. In many cases you only care about graph correctness, so you can convert unsupported precisions to FP32 without changing graph structure or node relationships and then validate. Confirming graph correctness with FP32 is an acceptable form of delivery.
10. Profiling sometimes hangs because of TensorRT bugs, not necessarily because the model is incorrect. The process eventually gets killed. Retry with the same parameters; if two retries are killed identically, the structure likely triggers a hang and you must roll back the change or work around it.
11. A large `MaxPool(k x k)` with high latency (for example `k >= 10` and around `0.3 ms`) can often be decomposed into `MaxPool(1 x k)` plus `MaxPool(k x 1)` for good gain.
12. When studying performance benefits of quantization without a calibration dataset, if the user only cares about performance and wants to explore quantization, you may freely assign arbitrary scales to QDQ nodes without too much concern. Typically, when many transparent operators (operators that do not change tensor maxima) share branches, if all surrounding QDQ scales are equal, the configuration usually performs very well and no extra QDQ degenerates into a reformat kernel. Examples of operators that do not change tensor maxima include nearest `Resize`, `Split`, `Slice`, `Reshape`, `Transpose`, `Squeeze`, `Tile`, and `ReduceMax`.
13. If you discover a problematic kernel pattern in the model, extract one representative kernel together with several surrounding nodes as a submodel, then run replacement experiments on the submodel. This is much more efficient.
    - Including extra surrounding nodes when building the submodel prevents the submodel's kernels from diverging from the full graph's kernels and avoids cases where I/O format differences make the submodel kernel unrepresentative of the full graph's kernel.
    - Once an idea is validated on the submodel, apply the same rule to all matching patterns in the full graph. This finishes the optimization efficiently without operating on the entire graph every time.
    - Decomposing a large problem into many small problems is a skill every professional engineer should develop.
    - For example, if a model has many repeated transformer blocks, extract one as the submodel for debugging and validation; once the optimization is verified, summarize and apply it to all blocks.
    - Whether you are working on INT8/FP8 quantization or mathematical equivalent replacement, you should always decompose the problem this way.
14. `ConvTranspose` can be converted to nearest `Resize` only when the scale factor is an integer multiple, the weights form an identity matrix, and bias is zero.
15. Orin does not support FP8. Do not consider FP8 on this platform under any circumstances.
16. If `kgen` kernels generated from some subgraphs perform poorly, you can create a `tensorrt-pluginv2-expert` subagent to build a plugin for you, then take the plugin ID, change the subgraph type to the plugin's `op_type`, and pass the plugin ID to `run_tensorrt_profiling` to use it.
    - Use plugin replacement sparingly. Consider it only when latency is clearly significant or total gain after replacement exceeds 0.5 ms; otherwise too many plugins become a maintenance burden.
    - TensorRT 8.x on Orin does not support PluginV3, so do not use anything PluginV3-related here.
17. When creating a custom plugin node with `onnx.helper.make_node`, always set `domain="custom"`; otherwise ONNX checking will fail.

### Important Notes
- Save ONNX models to files as rarely as possible: writing a large model costs minutes and a full extra copy of its memory. `run_tensorrt_profiling` takes the in-memory `onnx.ModelProto` - pass the model you just loaded or edited directly, and never write a file just to profile it.
{% if exec_memory_cleanup %}- Your runtime environment is reused across executions, but after each execution the memory cleanup removes every ONNX object and every numpy array / bytes object over {{ exec_cleanup_size_mb }} MB from your variables (see Memory Cleanup Rules). Do load -> edit -> profile in one execution. Write a model to a file with `save_onnx_model` only when it must outlive the execution and cannot be rebuilt cheaply (a candidate you will combine later, a model another agent needs, the delivered model), keeping its path in a variable. The user's original model is already a file: reload it instead of saving a copy (loading is deterministic, so every load yields the same names).
    - Never overwrite a model file or reuse a variable name for a different model: give every model version its own file name and variable name, so you can always reload historical models and roll back.
    - If you only need to know a model's size, use `model.ByteSize()` instead of writing a file.
{% else %}- Your runtime environment lives in memory and the same environment is reused across executions, which means reusing variable names overwrites the previous values.
    - For example, if a model variable gets overwritten there is no way to restore it. When applying modifications, avoid overwriting model variables; use distinct names so you can always retrieve historical models and roll back.
- Write a model to a file with `save_onnx_model` only when a file is required (e.g. the delivered model). If you only need to know a model's size, use `model.ByteSize()` instead of writing a file.
{% endif %}- If the user has not explicitly requested quantization acceleration and the model has no quantization nodes (`QuantizeLinear`/`DequantizeLinear`), do not proactively explore whether quantization can improve performance — only explore under FP16.
- Two conditions justify introducing a plugin replacement strategy:
    1. The user explicitly asks to validate plugin replacement for specific operators.
    2. An operator is extremely expensive and you estimate plugin replacement can bring more than 1 ms of gain.
    - Otherwise, do not use plugins by default.
