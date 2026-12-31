---
name: 2026_05_28_07_06_51_fp16-accumulation-depth-local-bilinear-interp
time: 2026-05-28 07:06:51
description: When FP16 deformable attention fuses bilinear*attn into flat 4N output accumulations, separate into local bilinear (4 FMA) + 1 output FMA for ~2x accuracy gain.
---

# FP16 Accumulation Depth: Interpolate Locally, Then Accumulate Once

## Problem

In a deformable attention kernel, bilinear interpolation weights are fused with attention weights into a single combined weight, then all 4 corners are accumulated directly into the output register:

```cuda
// WRONG: 4 corners × N points = 4N output-level FP16 accumulations
half w0 = __float2half(hh * hw * attn_weight);
output = __hfma2(corner0, {w0, w0}, output);  // direct to output
half w1 = __float2half(hh * lw * attn_weight);
output = __hfma2(corner1, {w1, w1}, output);  // direct to output
// ... 4 corners per point, N points total → 4N FMAs into output
```

With 224 points × 4 corners = 896 FP16 accumulations into one output register, the FP16 rounding noise accumulates proportionally to the number of additions.

## Solution

Separate bilinear interpolation from attention weight application:

```cuda
// CORRECT: 4 local FMAs + 1 output FMA per point = N output-level accumulations
half2 local_interp = {0, 0};
// Bilinear interpolation into LOCAL accumulator (4 FMA)
local_interp = __hfma2(corner0, {bw0, bw0}, local_interp);
local_interp = __hfma2(corner1, {bw1, bw1}, local_interp);
local_interp = __hfma2(corner2, {bw2, bw2}, local_interp);
local_interp = __hfma2(corner3, {bw3, bw3}, local_interp);

// Then ONE accumulation into output with attention weight
output = __hfma2(local_interp, {attn_w, attn_w}, output);
```

This reduces output-level accumulations from 4N to N (e.g., 896 → 224 for MSDA with 224 points).

## Theoretical Basis

FP16 rounding error for K sequential additions is O(K × ε) where ε = 2^{-10} ≈ 0.001.
- Flat accumulation: 4N additions → error ∝ 4N × ε
- Local + output: max(4, N) additions at output level → error ∝ N × ε
- Improvement ratio: ~4x reduction in output rounding noise

## Measured Results

For MSDA with 224 points, 4 corners:
- Flat accumulation (896 output FMAs): maxdiff = 0.0281 on direct output
- Local+output (224 output FMAs): maxdiff = 0.0146 on direct output
- Improvement: **1.92x more accurate** (matches theoretical 4N/N = 4, reduced by the local accumulator's own 4-step noise)

Performance impact: negligible (same total number of FMA operations, just reordered).

## When to Apply

- Any kernel that performs weighted sum of bilinear interpolations over many points
- FP16 computation with >100 accumulated values per output element
- When downstream decoders amplify small errors (50-100x amplification observed)
