---
name: 2026_07_07_03_55_00_fp8-mha-bf16-model-incompatibility
time: 2026-07-07 03:55:00
description: When model uses BFloat16 throughout attention path, DO NOT insert FP8 QDQ for MHA - Cast overhead exceeds kernel gain.
---

# FP8 MHA Incompatibility with BFloat16 Models

## When to Apply (Anti-Pattern — Avoid This)
- Model uses **BFloat16** as its primary attention path precision
- TensorRT profiling shows `_gemm_mha_v2_` kernels with `BFloat16` inputs
- You are tempted to insert FP8 QDQ to trigger the FP8 MHA variant
- **DO NOT DO THIS** — it will make performance worse

## Problem
On Thor (sm100/sm101) with TensorRT 10.x:
- The FP8 `mha_v2` kernel implementation only supports **FP16 (Half)** precision, NOT BFloat16
- Inserting FP8 QDQ on BF16 tensors triggers one of two outcomes:
  1. **BF16 DQ scale**: TRT does NOT recognize MHA fusion pattern → decomposes into separate FP8 GEMMs + Softmax (worse)
  2. **FP16 DQ scale**: FP8 MHA triggers, BUT requires BF16→FP16 Cast kernels on all 3 inputs (Q, K, V) and FP8→BF16 Cast on output

## Quantified Impact (per attention head)

| Component | BF16 mha_v2 | FP8 MHA (with BF16→FP16 conversion) |
|-----------|-------------|--------------------------------------|
| Input conversion (3× Cast) | 0 ms | ~0.029 ms |
| MHA kernel | 0.023 ms | 0.013 ms |
| Output conversion (Cast) | 0 ms | ~0.007 ms |
| **Total per head** | **0.023 ms** | **0.049 ms (2.1× worse)** |

For 48 heads: **1.1 ms baseline vs 2.35 ms with FP8 (+1.25 ms worse)**

## Root Cause
- TRT's FP8 fast MHA kernel is implemented for Half (FP16), not BFloat16
- BF16→FP16→FP8 conversion requires explicit Cast kernels that are NOT fused into MHA
- The 0.010 ms MHA kernel saving per head is overwhelmed by 0.036 ms of conversion overhead

## Decision Rule
```
IF model attention path uses BFloat16:
    → Keep existing BF16 mha_v2 (do NOT insert FP8 QDQ)
    
IF model attention path uses Float16 (Half):
    → FP8 QDQ insertion MAY help (~8% MHA kernel gain)
    → See `2026_05_15_06_39_56_fp8-qdq-mha-attention-acceleration`
```

## How to Identify BF16 vs FP16 MHA
Check the profiling kernel's input `Format/Datatype`:
- `BFloat16` → BF16 model, DO NOT insert FP8 QDQ for MHA
- `Half` → FP16 model, FP8 QDQ for MHA is worth exploring

## Key Takeaway
FP8 MHA acceleration only works when the model's native precision is FP16/Half. For BF16 models, the type conversion overhead dominates any compute savings from the FP8 kernel.