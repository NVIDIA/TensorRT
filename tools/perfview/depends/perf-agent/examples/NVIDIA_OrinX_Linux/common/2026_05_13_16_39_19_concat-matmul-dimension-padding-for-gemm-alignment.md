---
name: 2026_05_13_16_39_19_concat-matmul-dimension-padding-for-gemm-alignment
time: 2026-05-13 16:39:19
description: When a Concat→MatMul path has last-dim not divisible by 8, pad with zeros to eliminate TRT padding kernels and improve gemm performance. Can yield 0.05-0.07ms per instance.
---


# Concat→MatMul Dimension Padding for GEMM Alignment

## Problem Pattern

When a `Concat` node produces a tensor whose last dimension is not divisible by 8 (the fp16 vectorization alignment requirement), and this directly feeds a `MatMul`, TensorRT may:
1. Generate a separate `__myl_MoveConc` padding kernel to align the dimension before the gemm
2. Run the gemm with suboptimal tile alignment, significantly reducing performance

### Example Pattern:
```
t_concat = Concat(feat_256, pos_2, heading_1, vel_2, time_1, axis=-1)  # Output: [..., 262]
t_matmul = MatMul(t_concat, weight[262, out_dim])  # Unaligned input dim
t_out = Add(t_matmul, bias[out_dim])
```

### Profiling Symptoms:
- A `__myl_MoveConc` or `__myl_Move` kernel appears right before the gemm kernel
- The gemm kernel's input shows a padded dimension (e.g., `[N, 264]` instead of `[N, 262]`)
- Or the gemm itself runs slower than expected for its tile size due to misalignment

## Solution

1. Add a constant zero tensor to the Concat's inputs to pad the last dimension to the next multiple of 8
2. Pad the MatMul weight with zero rows to match the new input dimension

### Implementation:
```python
# Calculate padding needed
input_dim = weight.shape[0]  # e.g., 262
pad_amount = (8 - input_dim % 8) % 8  # e.g., 2 (262 → 264)
new_dim = input_dim + pad_amount  # 264

# Pad the weight: [262, out_dim] → [264, out_dim] with zero rows
padded_weight = np.zeros((new_dim, weight.shape[1]), dtype=weight.dtype)
padded_weight[:input_dim, :] = weight

# Create zero padding tensor matching Concat's spatial dims
# e.g., if Concat output is [batch, seq, 262], pad tensor is [1, 1, pad_amount] (broadcastable)
pad_zeros = np.zeros(spatial_shape + [pad_amount], dtype=np.float32)

# Add pad_zeros as extra input to Concat
concat_node.input.append(pad_zeros_initializer_name)

# Update MatMul to use padded weight
matmul_node.input[1] = padded_weight_initializer_name
```

### Mathematical Correctness:
This is an exact transformation: `(x || 0) @ (W || 0)^T = x @ W + 0 @ 0 = x @ W`

## Expected Benefits

- **Padding kernel elimination**: 0.05-0.07ms per instance (eliminates `__myl_MoveConc`)
- **Gemm alignment improvement**: Up to 0.05ms additional per instance when the gemm tile size aligns better
- In one case, padding from 261→264 improved the gemm from 0.0948ms to 0.0401ms (2.4x speedup) due to better tile alignment

## When to Apply

- Check profiling for `__myl_MoveConc` or `__myl_Move` kernels before gemm operations
- Look for Concat→MatMul patterns where the concat output's last dimension is not divisible by 8
- Common cases: feature concatenation of heterogeneous inputs (e.g., 256+2+1+2+1=262, or 256+3+1+1=261)
- The larger the batch/spatial dimension, the more benefit from proper alignment
