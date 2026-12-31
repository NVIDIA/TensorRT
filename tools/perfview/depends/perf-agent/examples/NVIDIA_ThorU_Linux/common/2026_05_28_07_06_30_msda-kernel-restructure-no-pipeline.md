---
name: 2026_05_28_07_06_30_msda-kernel-restructure-no-pipeline
time: 2026-05-28 07:06:30
description: When MSDA plugin uses 3-stage software pipelining that causes register pressure on sm101, rewrite as simple direct loop for ~1.9x kernel speedup.
---

# MSDA Plugin: Replace Software Pipelining with a Direct Loop

## Problem

A Multi-Scale Deformable Attention (MSDA) plugin uses 3-stage software pipelining to overlap memory loads with computation. On sm101 (Thor) platform, this pipelining:
- Increases register pressure
- Adds complex control flow
- Prevents compiler from optimizing the simple inner loop

The kernel processes many queries (e.g., 10752) with many points (e.g., 28 scales × 8 points = 224 bilinear interpolations per query).

## Solution

Replace the 3-stage software pipeline with a simple direct loop:

```
for scale in 0..NumScales:
    for point in 0..NumPointsPerScale:
        loc = sampling_offset[point] + reference_point[scale]
        if (out_of_bounds(loc)) continue;
        
        // Local bilinear interpolation (4 FMA into local accumulator)
        half2 interp = {0, 0};
        interp = __hfma2(corner0, {bw0, bw0}, interp);
        interp = __hfma2(corner1, {bw1, bw1}, interp);
        interp = __hfma2(corner2, {bw2, bw2}, interp);
        interp = __hfma2(corner3, {bw3, bw3}, interp);
        
        // Accumulate with attention weight (1 FMA into output)
        output = __hfma2(interp, {attn_w, attn_w}, output);
```

Key implementation choices:
1. **Bake all problem-size parameters as compile-time constants** (NumQueries, NumHeads, NumScales, etc.) for better loop unrolling and register allocation
2. **Use PluginV3** (not PluginV2) so the kernel integrates as a Myelin-fusible node
3. **Match the reference's accumulation structure** for precision (see `2026_05_28_07_06_51_fp16-accumulation-depth-local-bilinear-interp`)

## Results

- MSDA kernel: 3.8ms → 2.0ms per instance (~1.9x speedup)
- Total model improvement: ~3.6ms for 2 MSDA instances
- Performance gain comes from: reduced register pressure, simpler control flow, better compiler optimization on sm101

## When to Apply

- MSDA/deformable attention plugin with software pipelining on Thor/sm101 platform
- Large number of sampling points per query (>100)
- The pipelining overhead (registers, control) exceeds the memory latency hiding benefit
