---
name: 2026_04_13_05_45_41_rope-head-dim-reorder-optimization
time: 2026-04-13 05:45:41
description: When interleaved RoPE (Reshape [...,N/2,2] + Split on the last dim) makes slow kgen kernels with last-dim 2/1 intermediates, permute the Q/K head dims even-first offline and rotate with two Slices - ~5.8x per RoPE kernel.
---


# RoPE Head Dimension Reordering Optimization

## When to Apply
- Model contains **interleaved Rotary Position Embedding (RoPE)** rotation pattern
- TensorRT profiling shows RoPE kgen kernels are unexpectedly slow
- The rotation is implemented as: `Reshape[..., N/2, 2] → Split(axis=-1) → Squeeze → Neg → Unsqueeze → Concat → Reshape[..., N]`
- Root cause: intermediate tensors have **last dimension = 2 or 1**, which prevents vectorized memory access in myelin kgen kernels (vec_size=8 for fp16, vec_size=16 for int8)

## Problem Pattern

The interleaved RoPE rotation for a head dimension of N (e.g., 64):
```
# For input x with shape [..., N]:
x_pairs = Reshape(x, [..., N/2, 2])           # last dim = 2 (terrible for vectorization!)
x_even, x_odd = Split(x_pairs, axis=-1, [1,1]) # last dim = 1 (even worse!)
x_even = Squeeze(x_even)                        # [..., N/2]
x_odd = Squeeze(x_odd)                          # [..., N/2]
neg_odd = Neg(x_odd)
neg_odd = Unsqueeze(neg_odd)                     # [..., N/2, 1]
x_even = Unsqueeze(x_even)                      # [..., N/2, 1]
rotated = Concat(neg_odd, x_even, axis=-1)       # [..., N/2, 2]
rotated = Reshape(rotated, [..., N])             # [..., N]
result = x * cos + rotated * sin                 # element-wise with cos/sin constants
```

The semantic: for each pair (x[2i], x[2i+1]), produce (-x[2i+1], x[2i]).

## Solution: Compile-time Dimension Reordering

### Core Insight
Instead of runtime pair manipulation (which creates tiny last dimensions), **reorder the head dimensions at compile time** so that even-indexed elements are contiguous in the first half and odd-indexed in the second half.

### Permutation
```python
head_dim = 64  # example
perm = list(range(0, head_dim, 2)) + list(range(1, head_dim, 2))
# perm = [0, 2, 4, ..., 62, 1, 3, 5, ..., 63]
```

After reordering, the first half `[0:N/2]` contains all even-indexed elements and the second half `[N/2:N]` contains all odd-indexed elements. The rotation becomes:

```
even_half = Slice(x, axis=-1, start=0, end=N/2)      # [..., N/2] - contiguous!
odd_half = Slice(x, axis=-1, start=N/2, end=N)        # [..., N/2] - contiguous!
neg_odd = Neg(odd_half)                                 # [..., N/2]
rotated = Concat(neg_odd, even_half, axis=-1)           # [..., N]
result = x * cos_reordered + rotated * sin_reordered
```

All intermediate tensors have last dimension N/2 or N — fully vectorizable!

### What Must Be Reordered (compile-time constant modifications)

1. **Projection weight matrix columns**: Apply the permutation to Q and K column groups (per head). V columns are unchanged since V doesn't go through RoPE.
   ```python
   # For each head h in Q and K portions:
   weight[:, h*head_dim:(h+1)*head_dim] = weight[:, h*head_dim:(h+1)*head_dim][:, perm]
   ```

2. **Bias vectors**: Apply the same per-head permutation to Q and K biases. V bias unchanged.
   ```python
   for h in range(num_heads):
       bias[h*head_dim:(h+1)*head_dim] = bias[h*head_dim:(h+1)*head_dim][perm]
   ```

3. **Cos/Sin constant tensors**: Apply permutation to the last dimension.
   ```python
   cos_reordered = cos[..., perm]
   sin_reordered = sin[..., perm]
   ```

### Mathematical Correctness Proof
- **Attention invariance**: Q@K^T is a dot product over head dimension. Applying the same permutation P to both Q and K: `(Q·P) @ (K·P)^T = Q·P·P^T·K^T = Q·K^T` (P is orthogonal permutation matrix, P·P^T = I).
- **RoPE semantics preserved**: The cos/sin constants are reordered with the same permutation, so the rotation computation produces identical results in the reordered basis.
- **V unaffected**: V does not participate in RoPE, and the attention output `softmax(Q@K^T) @ V` only multiplies V by attention weights (no head-dim dependency).

## Step-by-Step Implementation

### Step 1: Identify the RoPE rotation pattern
Look for the `Reshape[...,N/2,2] → Split(axis=-1) → ... → Concat → Reshape[...,N]` chain. There will typically be one per Q and one per K.

### Step 2: Trace upstream to find the projection
Follow the RoPE input tensor backwards to find:
- The `MatMul` (linear projection) node and its weight initializer
- The `Add` (bias) node and its bias initializer  
- The `Split` node that separates Q/K/V

### Step 3: Reorder constants
Apply the even-odd permutation to:
- Weight matrix columns (Q and K portions only, per head)
- Bias vectors (Q and K only, per head)
- Cos and sin constant tensors (last dimension)

### Step 4: Replace rotation nodes
Remove the 9 nodes per RoPE branch (Reshape, Split, 2×Squeeze, Neg, 2×Unsqueeze, Concat, Reshape) and replace with 4 nodes (2×Slice, Neg, Concat).

### Step 5: Verify correctness
Run ONNXRuntime inference on both original and optimized models with the same random input. Check:
- Cosine similarity > 0.99
- Max absolute difference < 0.1 (within fp16 precision)

## Example Performance Impact
On NVIDIA Thor (sm100/sm101) with TensorRT 10.13:

| Component | Before | After | Speedup |
|-----------|--------|-------|---------|
| Q-RoPE kernel | 0.161ms | 0.028ms | 5.8x |
| K-RoPE kernel | 0.163ms | 0.028ms | 5.9x |
| **Total model** | **0.493ms** | **0.224ms** | **2.2x** |

The RoPE kernels went from 62% of total time to 11%, achieving an overall **54.6% latency reduction**.

## Key Takeaways
1. **Tiny last dimensions kill kgen kernel performance**: Dimensions of 1 or 2 completely prevent vectorized memory access, which is critical for myelin-generated kernels.
2. **Compile-time reordering is free**: Moving the permutation from runtime to compile-time (modifying constants) has zero runtime cost.
3. **Attention dot-product is permutation-invariant**: As long as Q and K use the same permutation, the attention scores are mathematically identical.
4. **Slice is much better than Reshape+Split for this pattern**: Slice on contiguous ranges produces tensors with reasonable last dimensions, while Reshape to introduce a dim=2 axis is the root cause of the problem.
