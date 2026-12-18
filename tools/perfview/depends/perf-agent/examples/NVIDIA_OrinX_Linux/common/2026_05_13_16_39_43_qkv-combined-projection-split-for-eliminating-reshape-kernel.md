---
name: 2026_05_13_16_39_43_qkv-combined-projection-split-for-eliminating-reshape-kernel
time: 2026-05-13 16:39:43
description: When combined QKV projection has expensive __myl_TranReshSlicReshTranResh split kernel (>0.2ms), split into 3 separate projections to eliminate it. ~0.05ms saving per instance.
---


# QKV Combined Projection Split to Eliminate Reshape/Transpose/Gather Kernel

## Problem Pattern

When a model uses a combined Q/K/V linear projection followed by a reshape-and-split pattern, TensorRT's myelin compiler generates a single expensive data movement kernel to split and rearrange the combined output into separate Q, K, V tensors.

### Example Pattern:
```
t_combined = MatMul(input[seq, batch, D], weight[D, 3*D])  # Combined QKV projection
t_biased = Add(bias[3*D], t_combined)
t_reshaped = Reshape(t_biased, shape=[seq, batch, 3, D])
t_unsqueezed = Unsqueeze(t_reshaped, axes=[0])
t_transposed = Transpose(t_unsqueezed, perm=[3,1,2,0,4])  # Move the "3" dim to front
t_squeezed = Squeeze(t_transposed, axes=[3])  # [3, seq, batch, D]
Q = Gather(t_squeezed, index=0, axis=0)  # [seq, batch, D]
K = Gather(t_squeezed, index=1, axis=0)  # [seq, batch, D]
V = Gather(t_squeezed, index=2, axis=0)  # [seq, batch, D]
```

### Profiling Symptoms:
- A `__myl_TranReshSlicReshTranReshTranReshMove` kernel (or similar complex reshape/transpose kgen kernel) appears with high latency
- The kernel's ONNXNames include the Reshape, Unsqueeze, Transpose, Squeeze, and Gather nodes
- Input shape is like `[1, seq, batch, 3, D]`, output is the split+reshaped tensors

## Solution

Replace the combined projection with 3 separate Q, K, V projections:

```python
# Split weight [D, 3*D] into 3 parts along columns
W_q = weight[:, :D]       # [D, D]
W_k = weight[:, D:2*D]    # [D, D]
W_v = weight[:, 2*D:]     # [D, D]

# Split bias [3*D] into 3 parts
b_q = bias[:D]
b_k = bias[D:2*D]
b_v = bias[2*D:]

# Create 3 separate projection nodes
# Each outputs directly to where the Gather output was consumed
Q = Add(MatMul(input, W_q), b_q)  # Directly [seq, batch, D]
K = Add(MatMul(input, W_k), b_k)  # Directly [seq, batch, D]
V = Add(MatMul(input, W_v), b_v)  # Directly [seq, batch, D]

# Remove: MatMul_combined, Add, Reshape, Unsqueeze, Transpose, Squeeze, Gather×3
```

### Key Insight:
TensorRT is smart enough to **re-batch** the 3 separate MatMuls (with same input shape but different weights) back into a single combined gemm kernel, preserving compute efficiency. The win comes purely from eliminating the complex data movement kernel.

## Expected Benefits

- **Complex split kernel eliminated**: The `__myl_TranReshSlicReshTranReshTranReshMove` kernel (typically 0.2-0.3ms for large tensors) is replaced by simpler per-head reshape/transpose operations
- **Net saving**: ~0.05ms per instance (reshape kernels still needed but are simpler)
- **No compute penalty**: TRT re-batches the projections automatically

## When to Apply

- Look for expensive kgen kernels whose tactic name contains multiple `Tran`, `Resh`, `Slic`, `Move` operations
- Check if the ONNXNames include Reshape→Unsqueeze→Transpose→Squeeze→Gather pattern
- Verify the source is a MatMul with weight shape [D, 3*D] followed by 3 Gathers with indices 0,1,2
- Not when the combined output is only cut by a plain `Split` on the last dim: then the combined GEMM is the better form (see `2026_08_26_10_00_06_parallel-gemm-weight-fusion`); this split pays off only by removing the expensive rearrangement kernel
- Most beneficial when tensor sizes are large (>1M elements causing bandwidth-limited kernels)
