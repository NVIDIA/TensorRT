---
name: 2026_06_02_08_48_51_merge-gridsample-batch-concat-parallel-decoders
time: 2026-06-02 08:48:51
description: When parallel (independent) decoder layers each run GridSamples at the same scales, batch-concat merging them was about latency-neutral (TensorRT already fuses them); padding scales to merge across scales was much worse - only for truly parallel decoders.
---

# Batch-Concat GridSamples of Parallel Decoders

## Problem Pattern
In a deformable-attention decoder (here after its value projection MatMul was merged into a Conv), each decoder layer has 3 separate GridSamples at different spatial scales:
```
Scale1: [N*heads, head_dim, 160, 320] @ grid [N*heads, queries, points, 2]
Scale2: [N*heads, head_dim, 80, 160]  @ grid [N*heads, queries, points, 2]
Scale3: [N*heads, head_dim, 40, 80]   @ grid [N*heads, queries, points, 2]
```

If multiple decoder layers are **truly parallel** (their grid inputs do NOT depend on each other's outputs), their GridSamples can be merged by batch-concatenation to create larger, more efficient kernel launches.

## Solution: Batch-Concat Parallel Decoders' GridSamples

### When to Apply
- Multiple decoder layers share the same network features (same Conv+BN output)
- Their grid coordinate inputs are independent (e.g., both come from model inputs, not from each other's outputs)
- **DO NOT apply** if decoder layers are sequential (layer1's grid depends on layer0's output)

### How to Detect Sequential vs Parallel
Trace each decoder's grid source backward. If grid_source[1] transitively depends on the output produced by decoder_layer_0's GridSample chain, the layers are **sequential** and CANNOT be merged.

### Implementation (for parallel decoders)

1. **Feature preparation**: Conv output [N, C*N_dec, H, W] → Reshape [N, N_dec, C, H, W] → Transpose [N_dec, N, C, H, W] → Reshape [N_dec*N*heads, head_dim, H, W]

   This interleaves decoders in the batch dimension so one GridSample handles both.

2. **Grid concatenation**: For each scale, concat all decoders' grids along batch:
   ```
   grid_dec0 [N*heads, queries, points, 2]  ┐
   grid_dec1 [N*heads, queries, points, 2]  ┘→ Concat(axis=0) → [N*heads*N_dec, queries, points, 2]
   ```

3. **Single GridSample per scale**:
   ```
   GridSample([N_dec*N*heads, head_dim, H, W], [N_dec*N*heads, queries, points, 2])
   → [N_dec*N*heads, head_dim, queries, points]
   ```
   This reduces 6 GridSamples (3 scales × 2 decoders) to 3 GridSamples (3 scales).

4. **Split back**: Split batch dimension to recover per-decoder outputs:
   ```
   Split(axis=0, [N*heads, N*heads]) → per-decoder [N*heads, head_dim, queries, points]
   ```

### Why NOT to Pad to Merge Across Scales
An alternative approach pads all features to the largest spatial size [160,320] and does ONE GridSample [48, 32, 160, 320]. This is **much worse** because:
- Pad operations are extremely expensive (~0.95 ms total to write zeros)
- Even though the single GridSample is faster (0.08 ms vs 0.36 ms), the padding overhead kills all gains
- Total: 1.67 ms (WORSE than baseline 0.96 ms)
- TensorRT already fuses the 3 different-sized GridSamples into one kernel anyway

### Results
- Without merging decoders: 6 GridSamples → TensorRT fuses into 2 kernels (one per decoder), ~0.17 ms each
- With merging parallel decoders: 3 GridSamples → TensorRT fuses into 1 kernel, ~0.36 ms total
- Net effect: similar latency for GridSample itself, but slightly better due to fewer kernel launches and overhead
- The main gain from this optimization is architectural simplicity (fewer nodes)

### Key Constraint
**Sequential decoder layers cannot be merged.** In real models like deformable DETR, decoder layers are typically sequential (each layer's output feeds the next layer's cross-attention). In this case, keep 3 separate GridSamples per decoder, executed in sequence.
