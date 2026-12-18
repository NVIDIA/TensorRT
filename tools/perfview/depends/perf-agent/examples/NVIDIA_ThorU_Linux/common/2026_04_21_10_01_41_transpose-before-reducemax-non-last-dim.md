---
name: 2026_04_21_10_01_41_transpose-before-reducemax-non-last-dim
time: 2026-04-21 10:01:41
description: When ReduceMax/ReduceMin on axis=-2 fuses with preceding elementwise ops into a slow kgen kernel without _vec suffix, Transpose the last two dims and reduce on axis=-1 - ~50-60% on that path.
---

# Transpose Before a Reduce on a Non-Last Dimension

## Problem: ReduceMax on Non-Last Dimension Causes Slow Fused Kernels

When a ReduceMax (or ReduceMin) node operates on `axis=-2` instead of `axis=-1`, TensorRT's myelin may fuse it with preceding elementwise operations (e.g., LayerNorm+Relu) into a single kgen kernel. This fused kernel is slow because:

1. **No shuffle-based reduction**: CUDA shuffle instructions only work efficiently for reductions on contiguous (last) dimensions
2. **Lost vectorization**: The fused kernel may lose the `_vec` suffix, meaning vectorized memory access is disabled
3. **Suboptimal fusion**: The monolithic kernel can be 2-5x slower than separate optimized kernels

### Symptoms in Profiling
- A large `__myl_*Maxr*` or `__myl_*Minr*` kgen kernel (e.g., `__myl_AddSqrtDivMulCastMulAddAddMulReluMaxr_...`)
- The kernel does NOT have `_vec` suffix
- The kernel fuses many operations (LayerNorm, Relu, ReduceMax) into one
- Disproportionately high latency for the data volume

### Solution: Transpose + Reduce on Last Dimension

Insert a `Transpose` node before the ReduceMax to swap the last two dimensions, then change the reduction axis to `-1`:

```python
# Original (slow):
# tensor shape: [batch, ..., N, D]
output = ReduceMax(tensor, axis=-2)  # reduce over N

# Optimized (fast, mathematically equivalent):
# Transpose swaps last two dims: [batch, ..., N, D] -> [batch, ..., D, N]
transposed = Transpose(tensor, perm=[0, ..., -1, -2])
output = ReduceMax(transposed, axis=-1)  # reduce over N (now contiguous)
```

### Why It Works

1. **Breaks the fusion**: The Transpose naturally separates the preceding operations (LayerNorm+Relu) from ReduceMax, because myelin cannot easily fuse through a Transpose
2. **Enables vectorization**: The separated LayerNorm+Relu kernel can now use vectorized memory access (gets `_vec` suffix)
3. **Shuffle reduction**: ReduceMax on the last dimension uses efficient CUDA shuffle instructions
4. **Net positive**: Even though Transpose adds overhead (pure memory bandwidth), the sum of three separate optimized kernels is significantly faster than the fused slow kernel

### Implementation Notes

- For 4D tensors `[B, C, H, W]` with `axis=-2`: use `perm=[0, 1, 3, 2]`
- For 5D tensors `[B, C, D, H, W]` with `axis=-2`: use `perm=[0, 1, 2, 4, 3]`
- The optimization applies to any Reduce operation (ReduceMax, ReduceMin, ReduceSum) on non-last dimensions
- Use ONNX shape inference or producer chain tracing to determine tensor dimensionality
- Validate mathematical equivalence: `Reduce(X, axis=-2) == Reduce(Transpose(X, swap_last_two), axis=-1)`
- This is especially effective when the reduction dimension is large (e.g., 1000 elements) and the last dimension satisfies vectorization (divisible by 8 for fp16)

### Expected Improvement
- **50-60% reduction** for paths where the fused kernel was dominating latency
- **Transpose overhead**: typically bandwidth-limited, ~0.1-0.2ms for multi-million element tensors
- **Vectorized ReduceMax**: gets `_vec` suffix, 2-5x faster than non-vectorized version
