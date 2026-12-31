---
name: 2026_08_26_10_00_01_gqa-repeat-kv-zero-copy-reshape
time: 2026-08-26 10:00:01
description: GQA attention where K/V are physically replicated by Expand before the matmuls (profiling shows __myl_*Repl*Move kernels next to the attention kernel) - fold the repeat factor into the GEMM row dimension instead, bitwise exact, ~3.4x on the attention block when repeated KV is much larger than Q
---

# GQA repeat_kv: Fold Query Heads into the GEMM Row Dimension (zero-copy, bitwise exact)

## What You See
- Profiling: `__myl_...ReshReplResh...Move...` kernels ("Repl" = replicate) adjacent to the attention kernel (`_gemm_mha_v2` or plain GEMMs), together taking a large share of the block (measured: 0.0486 ms of 0.0911 ms = 37% at q_len=10, kv_len=976, n_rep=8).
- Graph: `Unsqueeze -> (shape-calc chain: ConstantOfShape/Mul/Equal/Where) -> Expand -> Reshape` on K and on V, feeding the two attention MatMuls; K/V have 1 (or H/n_rep) heads while Q has H heads. This is the exported form of HuggingFace `repeat_kv`.

## Fixes That Look Right but Are Worse
- "Delete the Expand and hope the MHA kernel broadcasts K/V across heads" - whether `mha_v2` accepts mismatched head counts is version-dependent; not guaranteed.
- "Pre-broadcast K/V at the model input" - the copy still happens, just outside this graph.

The rewrite below is guaranteed, needs no kernel support, and is bitwise exact.

## Method
With a single KV head, `q [B,8,M,d]` and `[B,1,8M,d]` are the SAME memory layout - the reshape is a zero-copy view, and the 8 query heads become extra rows of one GEMM against the un-repeated K/V (GEMM rows 10 -> 80, much better tile utilization). With Q `[b, H, m, d]`, KV `[b, H_kv, kv, d]`, `n_rep = H / H_kv`:
1. Delete the whole repeat chain on K and V (`Unsqueeze`, the shape-calc Constant chain, `Expand`, `Reshape`); feed K/V to the matmuls as-is. Use the consumer/producer maps of `build_consumers_producers_and_initializer_maps` to rewire.
2. Insert Reshape on Q: `[b, H, m, d] -> [b, H_kv, n_rep*m, d]` before the QK MatMul.
3. Insert Reshape on the QK output: `[b, H_kv, n_rep*m, kv] -> [b, H, m, kv]` so scale/mask/Softmax see the original layout unchanged.
4. Same fold around the AV MatMul: reshape the Softmax output to `[b, H_kv, n_rep*m, kv]`, matmul with un-repeated V, reshape the result back to `[b, H, m, d]`.

## Verification
Bitwise exact - identical multiply-adds in identical order (measured max diff 0.0 with onnxruntime). Any nonzero diff means the head grouping order in step 2 is wrong. Re-profile: the `Repl` kernels must be gone.

## Performance (Thor, TRT 10.16 stronglyTyped, measured)
0.0911 ms -> 0.0269 ms (**3.39x**) at q=10, kv=976, n_rep=8; total activation memory 7.9 MB -> 0.64 MB (12x - the engine no longer holds 8 materialized copies of K and V). Note: the rewritten graph ran as two plain GEMM kernels instead of the fused `_gemm_mha_v2` and STILL won by 3.4x - losing an MHA fusion is not automatically a regression; judge only by `model_latency_ms`. Boundary: the win is the eliminated copy traffic; at prefill shapes (q ~ kv, GEMM-dominated) it measured neutral. Estimate `n_rep * kv / m` first - large ratio = large win. Production scale: the repeat pattern existed in EVERY attention layer (thousands of copy layers); removing all of them measured -3.9 ms on a ~59 ms model.
