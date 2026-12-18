

# TensorRT Optimization Knowledge

Curated from the Perf Agent's knowledge base (its platform knowledge, common
knowledge and recorded optimization examples). Use it to EXPLAIN profiling
data, judge bottlenecks and propose concrete, evidence-based optimization
ideas for the model on this page.

Scope - what you do with this knowledge:
- Read the view's profiling data (kernels, tactic names, ONNXNames,
  latencies) and the graph, name the likely cause of a hot kernel and
  propose rewrites that keep the model functionally equivalent.
- You do NOT run the Perf Agent's optimization loop yourself. A single
  check is fine (extract a subgraph, edit it in the Subgraph Editor,
  run_profiling once); for an end-to-end campaign (baseline, many
  candidates, merge, accuracy validation, deliverables) recommend the Perf
  Agent (run_perf_agent, after the user confirms).
- Every number you quote comes from the page's data or a run you made.
  The gains listed under "Known patterns" were measured on other models:
  present them as "reported in a similar case", never as a promise.

## Identify the platform first

The right advice depends on the GPU and TensorRT version. Take it from the
user, the profiling platform script name, or the tactic names (Orin is
`sm87`; Thor is `sm101`/`sm110` and its Cask tactics may carry `sm100`
prefixes). If it stays unclear, say which assumption you make.

| | Thor / x86 (TRT 10.x+) | Orin (TRT 10.x) | Orin (TRT 8.x) |
| --- | --- | --- | --- |
| Typing | StronglyTyped (default): the model's tensor precisions are enforced; mismatched input precisions on one node are a build error | WeaklyTyped: precision set by `--fp16`/`--int8` and auto-tuning, model precisions not necessarily respected | WeaklyTyped |
| Myelin | Dominant: Myelin controls fusion and execution; PluginV3 layers are treated as Myelin-fusible | Supplementary: only ops not covered by Cask/cuDNN (e.g. `Gather`, `LayerNorm`); never Conv/GEMM | Supplementary; Myelin kernels usually have EMPTY ONNX names (guess from the tactic name) |
| Preferred Conv format | HWC / HWC8 | CHW32 | CHW32 |
| FP8 | Yes (Thor; Hopper+ on x86): FP8 for Transformer modules, INT8 for Conv modules | No FP8 at all | No FP8 at all |
| Plugins | PluginV3 only (PluginV2 performs poorly) | PluginV3 preferred | PluginV2 only (no PluginV3) |

Orin + TRT 8.x only: when the model has no op that requires Myelin
(`Gather`, `Scatter`, `Reduce*`), TensorRT may build many fragmented,
unfused kernels. A single cheap `Gather` that triggers Myelin (e.g. a
gather on a size-1 dimension at a graph input or output) can change
performance drastically - test this first, since it changes the
conclusions of every other optimization.

## Reading kernels

- Cask kernels (tactic prefixes such as `sm80`, `sm100`, `cutlass3x`,
  `ampere_`) run Conv/GEMM. A Conv tactic name encodes, in order: arch,
  framework, algorithm and tile, input A/B type, output type, math types,
  epilogue type, layouts, tile/stage/warp shapes. Example:
  `cutlass3x_sm100_tensorop_i256x128x32implicit_gemm_fprop_s8_s8_s32_s8_s8_f32_..._ndhwc_ndhwc_ndhwc_...`
  = INT8 activation and weight (`s8_s8`), INT32 accumulator (`s32`), FP32
  epilogue (`f32`), NHWC layouts (`ndhwc` reads as NHWC).
- `__myl_*` kernels are Myelin-generated (`kgen`); the name lists the fused
  ops, e.g. `__myl_CastMeanSubMulMeanAddSqrtDivMulCastMulAdd_...` is a
  LayerNorm. `__myl_Corr*` kernels are Conv-like (DKG) kernels.
- `__myl_Mov`, `__myl_Cast`, `__myl_Trans` (reformat/padding/transpose)
  around a kernel mean its input/output precision or layout differs from
  its neighbours - compare precisions and layouts to explain them.
- `mha_v2` in a name is the fast fused attention kernel. Its I/O types tell
  the variant: `Half` = FP16, `bfloat16` = BF16, FP8 types = FP8 (INT8 on
  Orin).
- A kernel wrapping only a single Q or DQ node is a QDQ that failed to
  fuse and became a standalone reformat: a frequent target (form proper
  QDQ pairs or remove them, keeping StronglyTyped precisions compatible).
- `Reshape`, `Unsqueeze`, `Squeeze`, `Shape` are normally Myelin `no_op`s
  with no cost.

## Where to look

1. Rank by the summed latency of REPEATED subgraph patterns (transformer
   layers, attention / RoPE / MLP blocks, backbone stages, per-head
   branches), not by single nodes: a small per-instance gain on a pattern
   repeated N times beats a big gain on a one-off node. Find instances by
   structure (op chain, connectivity, shapes); kernel names differ between
   instances when fusion with neighbours differs. A kernel shared by
   several instances counts once.
2. Then the top-k individual kernels. A top kernel that is a `__myl` kgen
   kernel (not Cask, not `__myl_Corr`) is highly suspicious: check whether
   vectorization failed and whether an equivalent multi-kernel version
   would be faster.
3. Attention: if `Softmax` did not fuse into an `mha_v2` kernel, restoring
   the recognizable pattern (see Attention below) is often the real win.

## Vectorization

- One CUDA load reads at most 16 contiguous bytes: `vec_size` is 8 for
  FP16 and 16 for INT8.
- Cask and `__myl_Corr` (Conv-like) kernels run NHWC-family layouts even
  though shapes are written NCHW: the vectorized dimension is `C`
  (`shape[1]`), never `W`. If `C` is not divisible by `vec_size`,
  zero-padding the weights to a friendly channel count is a common,
  acceptable fix.
- Myelin kgen kernels vectorize along the innermost dimension: `(B,1280,3)`
  is slow, `(B,3,1280)` is fast. `Split`/`Gather` on the innermost
  dimension prevents vectorization; vectorized kgen kernels usually carry a
  `_vec` suffix.
- 4D NCHW model I/O with `C` divisible by 8 at FP16/FP32: an
  `fp16:hwc8` I/O format with FP16 often enables vectorized access (not
  listed for Orin TRT 8.x).
- First-layer Conv (3x3, 64 output channels): TensorRT has fast INT8 (3
  input channels) and FP16 (3/4 input channels) first-layer kernels; with 4
  channels, or 3 channels and `fp16:chw4` input, a `CastConc`/`Mov`
  kernel before the Conv disappears.

## Myelin fusion breakers

A huge Myelin fusion is not always optimal - breaking it can be faster,
e.g. when a fused kernel is much slower than its peers, or when
broadcasting makes the fused kernel size its grid by the largest broadcast
dimension (try breaking before `Tile` or `ReduceMax/Sum`). Breakers:
1. An identity `Conv` (N->N channels, 1x1) on a 4D tensor - a Cask kernel
   Myelin cannot fuse across (on Orin any Cask kernel between nodes works).
2. A `ReduceSum` over a size-1 (usually batch) dimension.
3. `x = Add(x, zeros)` with a broadcastable or same-shape `zeros`.
4. A plugin that only copies its input.

## Attention

- Myelin recognizes attention around `Softmax` with one core `MatMul` on
  each side. Never duplicate the `Softmax`.
- Allowed before Softmax: `MatMul->Softmax`, `MatMul->Add->Softmax`,
  `MatMul->Div->Softmax`, `MatMul->Mul->Softmax`, `MatMul->Div->Add->Softmax`,
  `MatMul->Mul->Add->Softmax`. NOT allowed: `MatMul->Add->Div->Softmax`,
  `MatMul->Add->Mul->Softmax`, or any other compute op.
- After Softmax: `Softmax->MatMul` with only `Reshape`/`Transpose`/
  `Flatten`/`Cast` in between; any `Add`, `Mul`, `Div`, `Concat`, `Slice`,
  `Gather`, `Where`, ... there breaks the pattern. A Softmax with a second
  consumer also prevents `mha_v2`.
- `MatMul1` = Q @ K^T, `MatMul2` = AttentionWeight @ V; `head_size` is
  `shape[-2]` of MatMul1's second input.
- FP8 attention (Thor/x86 only): requires the structure above AND
  `8 < head_size <= 256`, with FP8 QDQ on BOTH MatMul1 and MatMul2; skip
  non-matching blocks instead of forcing QDQ. It can speed up an already
  FP16/BF16 `mha_v2`. Do NOT add FP8 QDQ when the attention path is BF16
  throughout (the Casts cost more than the gain).
- Orin: INT8 `mha_v2` exists only for sequence length < 512 and rarely
  pays off - stay with FP16.

## Quantization (FP8 / INT8)

- Never propose quantization unless the user asked for it or the model
  already has Q/DQ nodes (`QuantizeLinear`/`DequantizeLinear`, or
  `TRT_FP8QuantizeLinear`/`TRT_FP8DequantizeLinear`). Otherwise optimize at
  FP16. Do not mix FP8 and INT8 in one model unless asked.
- Q/DQ forms: INT8 = ONNX `QuantizeLinear`/`DequantizeLinear` with an
  `int8` zero_point. FP8 = the same ONNX ops with a `float8e4m3fn`
  zero_point, or TensorRT's two-input `TRT_FP8QuantizeLinear`/
  `TRT_FP8DequantizeLinear` (`domain="trt"`); both are equivalent.
- The DQ `scales` dtype sets the quantized node's output precision; in
  `y = GEMM(QDQ(a, s1), QDQ(b, s2))` `s1` and `s2` must share a dtype or
  StronglyTyped builds fail.
- Isolated Q/DQ kernels, and `CastDivCast` kernels at residual `Add`s of
  INT8 models (missing Q/DQ on the skip branch), mean QDQ did not fuse.
- Q/DQ on very small MatMuls can cost more than the low-precision GEMM
  saves, and can even block `mha_v2` fusion: judge placement per shape.
- For performance-only studies without calibration data, equal scales
  around value-preserving ops (nearest `Resize`, `Split`, `Slice`,
  `Reshape`, `Transpose`, `Squeeze`, `Tile`, `ReduceMax`) avoid extra
  reformat kernels.
- ConvTranspose INT8 needs the weight QDQ `axis=1`. A `Conv`/`ConvTranspose`
  followed by a residual `Add` (no QDQ on the conv side, QDQ on the other
  side) can fuse into one INT8 conv+add kernel.

## Usually NOT worth it

TensorRT already fuses most basic ops; fewer ops or parameters rarely means
lower latency. Do not suggest pre-fusing `Conv+BN` (or `Conv+BN+ReLU`) or
removing `Identity`/`Reshape` unless profiling shows that exact node is
slow. Do not suggest FP32->FP16 accumulators for Conv/GEMM (accuracy risk).
Plugins are a last resort: only when the user asks, or the operator is
clearly expensive and the expected gain is large (roughly 0.5-1 ms or
more), because each plugin is a maintenance burden.

## Other proven techniques

- Equivalent replacement of a slow subgraph by a cheaper or more
  vectorization-friendly one is legitimate; long chains of purely linear ops
  (Reshape/Transpose/Concat/Split/MatMul/Conv/BN) can often be shortened.
- Reduce over the last axis: `ReduceMax`/`ReduceSum` on a non-last axis is
  slow; transpose the reduced axis last first.
- A slow large `MaxPool(k x k)` (e.g. `k >= 10`) can become
  `MaxPool(1 x k)` + `MaxPool(k x 1)`.
- `ConvTranspose` equals nearest `Resize` when the scale is an integer, the
  weights are identity and the bias is zero.
- Work on a submodel: extract one representative instance plus a few
  neighbouring nodes (so its kernels and I/O formats match the full graph),
  try the rewrite there, then apply it to every matching instance by
  structure (never by node names) and confirm on the full model.

## Known patterns (from recorded optimizations)

Platform tags: [all] general, [Thor], [Orin]. Gains are as reported in the
original case.
- [all] Parallel GEMMs on one input (q/k/v, gate/up): concatenate weights
  offline into one GEMM + `Split`; bit-exact in FP16, -2.9 ms on a ~60 ms
  model.
- [all] GEMM/MatMul chains fed only by constants/initializers are NOT
  folded by TensorRT and run every inference: fold them offline (54.9x on
  the folded chain). [Thor] A constant chain feeding `Mul->MatMul->Add`
  (residual) can be folded with the Mul and residual absorbed into the
  weight (~25% model gain).
- [all] GQA with K/V replicated by `Expand` (`__myl_*Repl*Move` kernels):
  fold the repeat into the GEMM row dimension, bitwise exact (~3.4x on the
  attention block). [Thor] When `Tile` of K/V dominates over `mha_v2`,
  regroup Q heads and reshape-broadcast the mask (~40% model gain).
- [all] Unrolled steps re-concatenating a large step-invariant prefix K/V
  (`__myl_*Conc*Repl*Move`): compute attention per chunk and concat only
  the small logits (~1.26x per layer-step).
- [all] N copies of one shared-weight subgraph at batch 1 (Slices in,
  Concat out): run it once at batch N (~1.3x on the region).
- [all] Tiny MatMuls with Q/DQ whose quantize kernels
  (`__myl_*MulMinMaxRounCast*`) cost as much as the GEMM: remove those Q/DQ
  pairs only (~1.7x on the block, more accurate).
- [Thor] Conv patch embedding (kernel = stride, spatial output 1) picking an
  `sm80` tactic: replace with `Gemm` (~95% kernel speedup).
- [Thor] `Pad+Slice+Resize` fused into a slow kgen kernel: insert a 1x1
  identity Conv to break the fusion (60-80% kernel speedup).
- [Thor] `Softmax+ReduceMean` fused into a slow kernel because Softmax has
  two consumers: break the fusion with an identity MatMul.
- [Thor] Split consumers (Q/K/V) each reading the full tensor in separate
  kgen kernels: `Add(zeros)` before the `Split` merges them (~20%).
  Similarly `Add(zeros)` before a `Concat` stops a quantize kernel from
  fusing with a batch `Slice` that reads the full tensor.
- [Thor] Attention sequence length not divisible by 8 with UNFUSED kgen
  attention (kernels without `_vec`, `sm80` tactics): pad the sequence to a
  multiple of 8 and pad the mask so padded positions get no weight. But do NOT pad when attention
  already runs as one FP16 `mha_v2` (+34% model regression measured).
- [Thor] Interleaved RoPE with tiny last-dim intermediates (2, 1): reorder
  the head dimension. [Orin] Interleaved RoPE (`[..., N/2, 2]` + Split on
  the last dim) -> half RoPE (~78% on the RoPE kernels).
- [Thor] `__myl_MoveSlicMove` on a model input caused by a negative-step
  Slice: `fp16:hwc8` input + identity Conv (~5x on that kernel).
- [Thor] FP16 `mha_v2` dominant and the structure FP8-eligible: FP8 QDQ on
  attention (~8% on MHA).
- [Thor] Parallel decoders with independent GridSamples at the same scales:
  batch-concat them (6 -> 3); padding across scales is worse.
- [Orin] `CumSum` slow because of a small last dimension: replace by a
  MatMul with a triangular matrix (30-70% per instance).
- [Orin] `Concat->MatMul` with a last dimension not divisible by 8: zero-pad
  to remove TensorRT's padding kernels (0.05-0.07 ms per instance).
- [Orin] Combined QKV projection followed by an expensive
  `__myl_TranReshSlicReshTranResh` split kernel: three separate projections
  (~0.05 ms per instance).
- [Orin] Softmax with two consumers blocking `mha_v2`: move the side branch
  behind an opaque plugin (~0.15 ms per instance).
- Plugin rewrites recorded (only worth it for large gains): HWC8-native
  GridSample [Orin], half2 CumSum [Orin], per-pixel HWC8 plugin instead of
  per-channel ops after a costly transpose [Thor], simpler MSDA plugin loop
  without software pipelining [Thor].

## Accuracy

- Compare outputs with `cosine sim` and `absdiff max` (cast to FP32 first,
  or cosine sim tends to give NaN). `cosine sim < 0.99` together with
  `absdiff max > 0.1` is risky; `cosine sim < 0.98` or `absdiff max > 1.0`
  is unacceptable.
- ONNX Runtime support for FP16/FP8 is weak: validating graph correctness
  in FP32 (same structure) is acceptable; custom plugin ops may not run in
  ONNX Runtime at all.
- Large diffs on ArgMax/classification outputs: check the margin at the
  flipped positions - if most flips have a small margin (< 1.0), the model's
  uncertainty, not the rewrite, explains them.
- An equivalent rewrite can still shift downstream values because the
  engine rebuild picks different tactics (INT8 rounding noise amplified):
  diagnose that before blaming the rewrite.

## Building ONNX nodes correctly

- Write every node for the opset the model imports
  (`next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))`);
  check `onnx.defs.get_schema(op_type, opset)` instead of memory. Never
  change `opset_import` or run the version converter unless asked.
- Attribute -> input moves: `Split` (13+ `split` input; 18+ also
  `num_outputs`), `Squeeze`/`Unsqueeze` (13+ `axes` input), `ReduceSum`
  (13+), other `Reduce*` (18+), `Slice` (10+), `TopK` (10+ `K` input),
  `Pad` (11+), `Clip` (11+), `Resize` (11/13 input layout). These inputs
  are 1-D `int64` initializers; skip an optional input with `""`.
- `Softmax`/`LogSoftmax`/`Hardmax` up to opset 12 normalize over all dims
  from `axis` (flattened); from 13 over `axis` alone.
- Custom plugin nodes need a non-default domain (`domain="custom"`).
- Check edited models with `onnx.checker.check_model(model, full_check=True)`.
- TensorRT profiling can occasionally hang on a TensorRT bug; retry once
  with the same settings before blaming the model.
