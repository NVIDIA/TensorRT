---
name: 2026_08_27_07_47_24_mha-v2-seq-padding-regression
time: 2026-08-27 07:47:24
description: Do NOT pad attention seq len to a multiple of 8 when attention already fuses into one fp16 mha_v2 kernel - the padded mha_v2 (with the required additive mask) ran 65% slower, net model regression +34%; padding only helps unfused kgen attention
---

# Sequence padding regression on fused mha_v2 attention

## Context
`2026_04_21_15_26_20_attention-seq-padding-vectorization` showed gains from
padding an attention sequence length to a multiple of 8 when the attention
math ran as unfused kgen kernels lacking `_vec` variants. This experiment
establishes the boundary of that technique.

## Setup
- Thor (sm101), TensorRT 10.13.3.7, StronglyTyped fp16.
- Single-block self-attention, 3 heads, head_dim 64, seq len 990 (not
  divisible by 8), batch 8. Attention already fused into ONE
  `_gemm_mha_v2` kernel (0.106 ms; model total 0.221 ms).

## What was tried
Pad seq 990 -> 992: zero-pad rows after the graph input (Concat), pad the
per-position rotation constants, add a precomputed additive mask
(0 / -60000 fp16) between the score MatMul and Softmax — the legal
`MatMul -> Add -> Softmax` shape, so mha_v2 stays fused — and Slice the
output back to 990. Semantically exact (ORT bit-identical to unpadded).

## Result: net regression +34.5% (0.221 -> 0.298 ms)
- `_gemm_mha_v2` slowed 65% (0.106 -> 0.175 ms) at seq 992 with the fused
  additive-mask bias.
- Real but small wins elsewhere: projection GEMM -0.021 ms (padded row
  count hit an exact 128-row tile multiple), V-path/output-move kernels
  slightly cheaper.
- The new pad-Concat kernel (+0.020 ms) alone cancels the GEMM win.

## Reusable conclusions
1. TensorRT fast MHA (`mha_v2`) handles non-multiple-of-8 sequence lengths
   fine. If profiling shows attention already fused into one mha_v2 kernel,
   do NOT pad the sequence — the fused attention bias (mask Add) and/or the
   larger tile make mha_v2 substantially slower.
2. Seq padding remains a candidate ONLY when attention runs as unfused kgen
   kernels without `_vec` variants.
3. Zero-padding K columns without a mask is NEVER a legal shortcut: padded
   columns get logit 0 and corrupt Softmax. Any padding scheme must mask
   padded columns to a large negative value (fp16-safe, e.g. -60000).
4. A standalone padding win on a feeding GEMM (exact tile-multiple row
   count) is typically ~ the cost of the pad Concat kernel itself — check
   both sides before spending a profiling run.

## Expected module-level impact
Avoids a wasted profiling iteration and a 30-65% attention-kernel
regression when the technique is misapplied to fused-MHA models.
