---
name: 2026_05_14_15_31_27_cumsum-replaced-by-matmul-triangular-matrix
time: 2026-05-14 15:31:27
description: When CumSum kernel is slow due to small last dim preventing vectorization, replace with MatMul using triangular matrix for ~30-70% speedup per instance.
---

# CumSum Replaced by MatMul with Triangular Matrix

## Problem
CumSum nodes with small last dimension (e.g., 2) on a non-last axis generate slow myelin kernels (`__myl_Cums`) because the last dim prevents fp16 vectorization (vec_size=8). Typical shape: `[batch, ..., N, D]` with `D < 8` and CumSum on the `N` axis.

## Key Insight
CumSum along a dimension of size N is mathematically equivalent to matrix multiplication with an upper-triangular ones matrix of size [N, N]:
```
cumsum(x) = x @ triu(ones(N, N))
```
Where x is treated as row vectors. The MatMul operation is highly optimized in TRT via GEMM kernels.

## Solution Pattern
For input shape `[..., N, D]` with CumSum on axis=-2:

1. **Reshape** to `[-1, N, D]` (flatten batch dimensions)
2. **Transpose** `[0, 2, 1]` → `[-1, D, N]` (move CumSum dim to last)
3. **Reshape** to `[-1, N]` (flatten batch*D for efficient GEMM)
4. **MatMul** `[-1, N] @ L^T[N, N]` → `[-1, N]` (L^T = upper triangular ones)
5. **Reshape** to `[-1, D, N]`
6. **Transpose** `[0, 2, 1]` → `[-1, N, D]`
7. **Reshape** back to original shape `[..., N, D]`

## Implementation Notes
- The triangular matrix `L^T = np.triu(np.ones((N, N)))` is stored as an initializer
- Use `-1` in reshape shapes to handle dynamic batch dimensions
- When tracing back to find original shape for final reshape, follow through element-wise ops (Add, Mul, Relu, Elu, etc.) which preserve shape
- The approach works best when N is moderate (8-64) and D is small (1-4)
- TRT often fuses the reshape+transpose ops into the GEMM kernel

## Verification
```python
# Verify equivalence
L_T = np.triu(np.ones((N, N), dtype=np.float32))
original = np.cumsum(input_data, axis=-2)
# After reshape/transpose to [batch*D, N]:
flat = input_data.reshape(-1, N, D).transpose(0, 2, 1).reshape(-1, N)
result = (flat @ L_T).reshape(-1, D, N).transpose(0, 2, 1).reshape(original_shape)
assert np.allclose(original, result)
```

## Expected Performance
- Original CumSum [1,600,3,13,2] axis=-2: ~0.20ms per instance
- MatMul replacement: ~0.06-0.14ms per instance (depends on context)
- Savings: 30-70% per CumSum instance
- A half2 plugin (`2026_05_14_11_13_26_cumsum-small-last-dim-plugin-vectorization`) went further (~21x) where plugins are allowed
