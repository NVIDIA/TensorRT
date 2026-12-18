---
name: 2026_08_26_10_00_02_chunked-attention-prefix-kv
time: 2026-08-26 10:00:02
description: Unrolled steps each Concat a large step-invariant prefix K/V with a small per-step suffix before attention, so the prefix is re-copied every step (per-step __myl_*Conc*Repl*Move kernels) - compute attention per chunk and concat only the small logits, ~1.26x per layer-step
---

# Chunked Attention: Never Concat a Large Fixed Prefix with a Small Varying Suffix

## What You See
- Graph: N unrolled steps; in each step `Concat(prefix_k, new_k)` / `Concat(prefix_v, new_v)` where `prefix_k`/`prefix_v` are the same tensors for every step (e.g. 976 tokens) and the suffix is small (e.g. 10 tokens), followed by attention over the concatenated K/V.
- Profiling: one `__myl_...ConcReshRepl...Move...` kernel PER STEP, each re-copying (and re-repeating, if GQA) the full prefix. TensorRT CSE only merges nodes whose input tensors are literally identical - the Concat output differs per step (the suffix depends on the step), so everything downstream of the Concat counts as per-step-new even though 98% of its content is fixed.

## Method
Restructure so the step-varying data never mixes with the fixed prefix until the smallest possible tensor:
```
logits_p = q @ prefix_k^T * scale + mask_p    # prefix path: step-invariant operand, CSE-friendly, no per-step copy
logits_n = q @ new_k^T    * scale + mask_n    # tiny per-step chunk
attn     = Softmax(Concat(logits_p, logits_n, axis=-1))   # ONE standard Softmax; this concat is on [1,8,10,S] logits, ~25x smaller than concatenating KV
out      = Slice(attn)[..., :P] @ prefix_v + Slice(attn)[..., P:] @ new_v
```
Hard rules learned from failed attempts:
- **Keep the single standard `Softmax` over the concatenated row.** A mathematically equivalent hand-fused "joint softmax" (per-chunk max/sum recombination) fails to build on TRT 10.16. Block-structured QK is bitwise-identical to `q @ concat(pk, nk)^T`; only the softmax must stay whole.
- Supply the mask per chunk (`mask_prefix`, `mask_new`); if the model input is one full-width mask, Slice it into the two chunks inside the graph.
- AV = `Slice + two MatMuls + Add`; the prefix AV operand stays step-invariant.

## Verification
Max diff ~2.4e-4 vs the unchunked graph (fp16 reassociation from the AV Add) - validate with onnxruntime before profiling.

## Performance (Thor, TRT 10.16 stronglyTyped, measured)
1 layer x 3 steps: 0.339 ms -> 0.269 ms (**1.26x**); scales with layers x steps (production 18 x 10, measured -2.4 ms on a ~66 ms model; the step-invariant prefix path is auto-reused by the builder, once per layer instead of once per step). Honest profiling note: the chunked form no longer matches the `mha_v2` pattern (the fused MHA kernel disappears) and the per-layer kernel dump can even look worse - the win is real only in end-to-end `model_latency_ms`. Never judge this rewrite by kernel-level aesthetics.
