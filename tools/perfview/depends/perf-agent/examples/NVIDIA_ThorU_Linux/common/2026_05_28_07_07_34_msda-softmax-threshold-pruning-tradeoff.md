---
name: 2026_05_28_07_07_34_msda-softmax-threshold-pruning-tradeoff
time: 2026-05-28 07:07:34
description: When MSDA attention weights are concentrated, softmax threshold can skip 50-90% of bilinear loads, but branch divergence makes threshold<0.003 slower. Net gain only at aggressive thresholds with accuracy tradeoff.
---

# MSDA Softmax-Threshold Pruning: Speed/Accuracy Tradeoff

## Problem

A deformable attention plugin's attention weights come from Softmax and are highly concentrated. Analysis on real model data shows:
- At threshold 0.001: 51.3% of points have weight < threshold
- At threshold 0.005: 80.9% of points can be skipped
- At threshold 0.01: 89.5% of points can be skipped, 19.1/28 entire scales skippable on average

The idea is to skip bilinear interpolation for points with negligible attention weight, potentially saving 50-90% of memory loads.

## Implementation

Add a compile-time `softmax_threshold` parameter to the MSDA kernel:

```cuda
for (int idx_scale = 0; idx_scale < NumScales; ++idx_scale) {
    // Scale-level threshold check (uniform across all threads in channel dim)
    if (use_threshold) {
        float max_w = 0.0f;
        for (int p = 0; p < NumPointsPerScale; ++p)
            max_w = fmaxf(max_w, __half2float(data_attn[idx_scale * NumPointsPerScale + p]));
        if (max_w < threshold_val) continue;  // skip entire scale
    }
    
    for (int idx_point = 0; idx_point < NumPointsPerScale; ++idx_point) {
        half attn_w = data_attn[point_idx];
        if (use_threshold && __half2float(attn_w) < threshold_val) continue;  // skip point
        
        // bilinear interpolation + accumulate...
    }
}
```

## Results (MSDA: 10752 queries, 28 scales, 8 points/scale)

| Threshold | Model Latency | MSDA Kernel | MSDA Output Cosine |
|-----------|--------------|-----------------|------------|
| 0 (none)  | 45.4 ms      | 4.04 ms         | 0.999999   |
| 0.001     | 46.0 ms      | 4.55 ms         | 0.999968   |
| 0.005     | 44.7 ms      | 3.28 ms         | 0.998789   |
| 0.01      | 44.1 ms      | 2.65 ms         | 0.995427   |

## Critical Finding: Branch Divergence Breakeven

**Threshold < 0.003 is SLOWER than no threshold** due to CUDA warp divergence:
- Different queries have different skip patterns
- 16 queries share the same warp (threadIdx.y dimension)
- When skip rate < ~60%, branch overhead > memory load savings

The breakeven point depends on:
- Number of queries per CTA (warp divergence factor)
- Memory bandwidth vs compute balance
- Skip rate distribution across queries

## When to Apply

- Deformable attention with many scales/points (>100 total points per query)
- Attention weights from Softmax are highly concentrated (>70% below threshold)
- Only beneficial when threshold is aggressive enough (>0.003 for this problem size)
- Must validate accuracy: threshold causes proportional output error
