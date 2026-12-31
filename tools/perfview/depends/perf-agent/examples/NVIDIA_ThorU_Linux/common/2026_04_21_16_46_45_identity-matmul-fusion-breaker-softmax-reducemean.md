---
name: 2026_04_21_16_46_45_identity-matmul-fusion-breaker-softmax-reducemean
time: 2026-04-21 16:46:45
description: When Softmax+ReduceMean fuse into a slow DivMulMoveReshMean kgen kernel because the Softmax has two consumers, insert an identity MatMul before the side branch's Reshape - ~10% on that block.
---

# Identity MatMul as Fusion Breaker for Softmax + ReduceMean

## Problem: Softmax + ReduceMean Fused into Slow DivMulMoveReshMean Kernel

When a Softmax node has two consumers — a MatMul (main attention path) and a Reshape→ReduceMean (side branch for attention weight averaging) — TensorRT's myelin may fuse the Softmax normalization (division by sum) with the Reshape and ReduceMean into a single `__myl_DivMulMoveReshMean` kgen kernel that lacks `_vec` suffix and is disproportionately slow.

### Symptoms in Profiling
- `__myl_DivMulMoveReshMean` kgen kernels without `_vec` suffix
- Each kernel costs ~0.24ms for attention dimensions like [B*heads, seq, seq]
- The Softmax computation is split across two kernels: `AddMaxrSubExpSum` (exp+sum) and `DivMulMoveReshMean` (div+reshape+mean)
- The Softmax node appears in BOTH kernels' ONNXNames

### Root Cause
The Softmax output feeds two branches:
```
Softmax [B*H, S, S]
├── MatMul (attention @ V)  — main attention path
└── Reshape [B, H, S, S] → ReduceMean(axis=heads_dim) → [B, S, S]  — attention weight averaging
```
Myelin fuses the Softmax's normalization step (Div by sum) with Reshape and ReduceMean into one slow kernel because they share the same data.

### Solution: Identity MatMul as Fusion Breaker

Insert an identity MatMul between the Softmax output and the Reshape node:

```python
# Create shared identity matrix initializer [S, S] in float16
identity_matrix = np.eye(S, dtype=np.float16)

# For each affected Softmax:
# Original: Softmax -> Reshape -> ReduceMean
# Modified: Softmax -> MatMul(identity_S×S) -> Reshape -> ReduceMean
```

The identity MatMul `Y = X @ I` computes the exact same tensor but forces a kernel boundary, since the MatMul is implemented as an efficient `__myl_Fc` kernel that myelin cannot fuse through.

### Why It Works
1. **Breaks the fusion**: The MatMul creates a kernel boundary between Softmax normalization and ReduceMean
2. **Softmax improves**: The Softmax becomes a single `AddMaxrSubExpSumDivMul_vec` kernel instead of being split
3. **ReduceMean separates**: Runs as a standalone `ReshMean` kernel
4. **Net positive**: The identity MatMul overhead (~0.07ms per instance) is less than the fusion break savings (~0.09ms per instance)

### Why Other Fusion Breakers Don't Work
- `Add(x, 0)`: Absorbed by myelin → becomes `DivMulAddReshMean` (still fused)
- `ReduceSum(x, axis=batch)`: Absorbed → becomes `DivMulMoveReshSum`  
- `Reshape` to different shape: Absorbed by myelin
- `Transpose + ReduceMean(axis=-1)`: Transpose overhead exceeds gains
- **Here only `MatMul(identity)` or `Conv` broke the fusion**, and MatMul had lower overhead
- If the side branch also blocks MHA v2, replacing it with a plugin that recomputes the attention weights can enable MHA v2 (larger gain, needs a plugin)

### Implementation Notes
- Use a shared identity matrix initializer across all attention blocks to save memory
- The identity matrix shape must match the last dimension of the Softmax output (typically seq_len)
- Only update the Reshape consumer of Softmax, NOT the MatMul consumer
- Mathematical equivalence is exact: `X @ I = X`

### Expected Improvement
- ~10% reduction in per-layer Softmax+ReduceMean cost
- Marginal overall model improvement (~0.1ms for 6 attention layers)
- The improvement is small because the identity MatMul adds overhead
- Most beneficial when many attention layers share this pattern
