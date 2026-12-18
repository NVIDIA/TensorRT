---
name: 2026_08_26_10_00_06_parallel-gemm-weight-fusion
time: 2026-08-26 10:00:06
description: Multiple Gemm/MatMuls consuming the same input tensor (q/k/v projections, gate/up MLP) - fuse them into one GEMM by concatenating weights offline along the output dimension plus one Split; bit-exact in fp16, measured -2.9 ms on a ~60 ms production model (largest single win)
---

# Fuse Parallel GEMMs That Share One Input (QKV / gate-up Weight Fusion)

## What You See
- Graph: several MatMul/Gemm nodes whose data input is the SAME tensor and whose weights are initializers, e.g. per transformer layer: `q_proj [1024->2048]`, `k_proj [1024->256]`, `v_proj [1024->256]`, and `gate_proj [1024->4096]` + `up_proj [1024->4096]`. Find them by grouping `consumers[x]` (from `build_consumers_producers_and_initializer_maps`) by op_type.
- Profiling: N small GEMM kernels back-to-back, each re-reading the same activation; at small M (e.g. decode M=10) each GEMM has poor tile amortization.

## Method
1. Concatenate the weight initializers along the OUTPUT dimension with numpy: `W_qkv = np.concatenate([Wq, Wk, Wv], axis=1)` (`[1024, 2048+256+256]`). Column concatenation does not change any dot product.
2. Replace the N MatMuls with one MatMul on `W_qkv` followed by one `Split` (sizes = original output widths), rewiring each original consumer to the corresponding Split output. If the originals were `Gemm` with bias, concatenate the biases the same way.
3. Apply per matching group across all layers (q/k/v is one group, gate/up another).
4. **Quantized graphs:** the fused weight now shares ONE per-tensor scale where there used to be N. Fuse the Q/DQ accordingly and verify accuracy afterwards - measured cosine >= 0.9991 vs the unfused engine; if a group's weights have very different value ranges, per-tensor sharing may not be acceptable - skip that group.

Boundary: this applies when the outputs are separated by a plain `Split`. When a combined projection is instead pulled apart by an expensive Reshape/Transpose/Gather rearrangement kernel, splitting it into separate projections can win - remove the rearrangement, not the fusion.

## Verification
Bit-exact in fp16 (identical dot products, the input is simply read once instead of N times). For quantized groups compare outputs against the unfused model (cosine + absdiff max per the standard thresholds).

## Performance (Jetson Thor, production transformer model, measured)
**-2.9 ms on a ~60 ms model** - the largest single optimization in the deployment. Wins are biggest at small M where per-GEMM tile amortization is worst.
