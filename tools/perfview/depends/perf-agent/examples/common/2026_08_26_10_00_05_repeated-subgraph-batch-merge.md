---
name: 2026_08_26_10_00_05_repeated-subgraph-batch-merge
time: 2026-08-26 10:00:05
description: N sequential copies of the same shared-weight subgraph (duplicate node-name families like blocks.0 / blocks.0_2, fed by Slices of one input, outputs re-Concat), each at batch 1 - rewire to run the subgraph once at batch N, ~1.3x on the repeated region
---

# Merge N Copies of a Shared-Weight Subgraph onto the Batch Dimension

## What You See
- Graph: the same op sequence repeated N times with duplicated node-name families (`/blocks.0/fc1/MatMul` vs `/blocks.0_1/...` vs `/blocks.0_2/...`), the copies consuming the SAME weights (directly or via `Identity`), fed by N `Slice`s of one input tensor and joined by a final `Concat`. This is what an exported per-view/per-stream loop looks like (e.g. a vision tower called once per camera view).
- Profiling: the same kernel families appear N times back-to-back, each instance at batch 1 - at M=256 tokens per view these are small GEMMs with poor tile amortization, run three times instead of once. Check independence: no edge from one copy's output into another copy's input.

## Method
Pure graph surgery - the math is unchanged because each sample computes independently:
1. Delete the N input `Slice`s; feed the full `[N*B, ...]` tensor into ONE copy of the subgraph.
2. Delete the other N-1 copies and the final `Concat` (its output order equals the batch order; if downstream expects `[B, V, S, D]`, insert one Reshape).
3. Confirm the subgraph has no cross-batch coupling: per-sample attention and LayerNormalization (last-dim) are safe; anything computing statistics across the batch axis is not.

## Verification
Exact in fp32; in fp16 expect small tiling differences (~3.9e-3 measured) because the larger batch selects different kernel tilings. Confirm no cross-sample mixing by comparing each sample's output slice against the original per-copy run.

## Performance (Thor, TRT 10.16 stronglyTyped, measured)
2 transformer blocks x 3 views: 0.754 ms -> 0.587 ms (**1.29x**); production tower (27 blocks) measured -2.3 ms on a ~74 ms model. Kernel count fell 54 -> 18 (every kernel now runs once at batch 3 instead of three times at batch 1) and total activation memory fell 37 MB -> 13.7 MB (2.7x) - the merged graph reuses one copy's activations instead of holding three. Gains shrink once per-copy batch already saturates the GPU - the win comes from unsaturated hardware.
