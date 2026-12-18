---
name: 2026_05_13_15_17_42_interleaved-rope-to-half-rope-conversion
time: 2026-05-13 15:17:42
description: When a model has interleaved RoPE with Reshape to [...,N/2,2] + Split on innermost dim=2, convert to half RoPE for ~78% RoPE kernel speedup.
---


# Interleaved RoPE to Half RoPE Conversion

## Problem Pattern
The interleaved RoPE pattern in ONNX typically looks like:
```
x = Transpose(Reshape(input))    # [B, H, S, head_dim] e.g. [8, 3, 990, 64]
x_5d = Reshape(x, [..., N/2, 2]) # [B, H, S, 32, 2]
t0, t1 = Split(x_5d, axis=-1)    # two [B, H, S, 32, 1] tensors
even = Squeeze(t0)                # [B, H, S, 32]
odd = Squeeze(t1)                 # [B, H, S, 32]
neg_odd = Neg(odd)
neg_odd_unsq = Unsqueeze(neg_odd) # [B, H, S, 32, 1]
even_unsq = Unsqueeze(even)       # [B, H, S, 32, 1]
rotated_5d = Concat(neg_odd_unsq, even_unsq, axis=-1)  # [B, H, S, 32, 2]
rotated = Reshape(rotated_5d, [..., head_dim])          # [B, H, S, 64]
output = x * cos + rotated * sin
```

## Why It's Slow
- `Split` on innermost dim of size **2** creates tensors with stride-2 memory access
- The resulting myelin kgen kernel cannot leverage vectorized loads (fp16 vec_size=8, int8 vec_size=16)
- Measured: ~0.185ms per RoPE kernel on Orin with [24, 990, 64] tensor

## Solution: Half RoPE with Dimension Reordering

### Step 1: Reorder head dimensions
Apply permutation `[0,2,4,...,N-2, 1,3,5,...,N-1]` (even indices first, odd indices second) to:
1. **QKV weight matrix columns** (only Q and K parts, NOT V)
2. **Q and K bias vectors**
3. **cos/sin embedding constants** (last dimension)

This must be done per-head (each head's N dims are independently reordered).

### Step 2: Replace rotation subgraph with half RoPE
```
x = Transpose(Reshape(input))           # [B, H, S, head_dim]
first_half = Slice(x, 0:N/2, axis=-1)   # [B, H, S, N/2] - contiguous!
second_half = Slice(x, N/2:N, axis=-1)  # [B, H, S, N/2] - contiguous!
neg_second = Neg(second_half)
rotated = Concat(neg_second, first_half, axis=-1)  # [B, H, S, N]
output = x * cos_reordered + rotated * sin_reordered
```

### Why It's Mathematically Equivalent
- Both Q and K use the **same** dimension permutation
- The attention score `Q @ K^T` is a dot product over the head dimension
- Permuting the same indices in both Q and K doesn't change the dot product result
- V is NOT permuted, so the final output `attn_weights @ V` is unchanged

### Performance Impact
- **Before**: RoPE kernels ~0.185ms each (non-vectorizable kgen)
- **After**: RoPE kernels ~0.040ms each (vectorizable, N/2=32 >= fp16 vec_size)
- **Speedup**: ~78% per RoPE kernel, or ~0.29ms total for Q+K paths

### Key Constraints
- Only works when the same RoPE is applied to both Q and K consistently
- V must NOT be reordered (it doesn't go through RoPE)
- The cos/sin constants must be static (initializers), not dynamic inputs
- The reordering only needs `N/2 >= vec_size` (e.g., head_dim >= 16 for fp16)
