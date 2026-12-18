---
name: 2026_05_15_03_14_28_add-zeros-hint-merge-split-consumers
time: 2026-05-15 03:14:28
description: When Split consumers (Q/K/V paths) create 3 separate kgen kernels each reading the full tensor, Add(zeros) before Split merges them. ~20% kernel gain.
---

# Add(zeros) Fusion Hint to Merge Split Consumer Paths

## When to Apply
- A projection MatMul output (e.g., [B, S, 576]) feeds into a Split node that produces Q/K/V (or similar parallel branches)
- TensorRT creates **separate kgen kernels** for each Split consumer path, each reading the full unsplit tensor
- The separate kernels have similar computation patterns (e.g., all do Reshape+Transpose+RoPE or similar transformations)
- Combined latency of separate kernels is higher than a potential single merged kernel

## Problem Pattern
```
t0 = MatMul(input, W)           # [B, S, D_total]
t1, t2, t3 = Split(t0, axis=-1) # [B, S, D_q], [B, S, D_k], [B, S, D_v]
q_out = PathQ(t1)                # kgen kernel 1: reads [B, S, D_total], outputs Q
k_out = PathK(t2)                # kgen kernel 2: reads [B, S, D_total], outputs K
v_out = PathV(t3)                # kgen kernel 3: reads [B, S, D_total], outputs V
```

Profiling shows 3 separate `__myl_Slic...` kernels, each with the full pre-split tensor as input.

## Root Cause
Without an explicit materialization point between MatMul and Split, TRT's Myelin compiler creates separate subgraphs for each downstream path. Each subgraph independently handles the slice extraction, resulting in redundant memory reads of the full tensor.

## Solution: Insert Add(zeros) Before Split
```python
zeros = numpy_helper.from_array(np.zeros((1,), dtype=np.float16), name='fusion_hint_zeros')
model.graph.initializer.append(zeros)

hint_node = helper.make_node("Add",
    inputs=[matmul_output, 'fusion_hint_zeros'],
    outputs=['matmul_output_hinted'],
    name='FusionHint_Add')

# Update Split to consume the hinted output
split_node.input[0] = 'matmul_output_hinted'
```

## Why It Works
The Add(zeros) is mathematically a no-op but creates an explicit tensor materialization point in the graph. This signals to Myelin that the MatMul output should be treated as a stable intermediate result. TRT then recognizes that multiple downstream paths share this common input and merges them into a single kernel that:
1. Reads the full tensor only **once**
2. Produces all output tensors (Q, K, V) in a single pass
3. Reduces total memory traffic from 3× to 1× for the shared input

## Expected Results
| Metric | Before (3 kernels) | After (1 merged kernel) | Change |
|--------|--------------------|-----------------------|--------|
| Q-path | 0.027 ms | — | merged |
| K-path | 0.028 ms | — | merged |
| V-path | 0.014 ms | — | merged |
| Merged kernel | — | 0.055 ms | new |
| **Net saving** | 0.069 ms total | 0.055 ms | **-20%** |

## Important Notes
- This optimization is **counterintuitive**: Add(zeros) is typically used as a "fusion breaker" but here it acts as a "fusion merger" by providing a materialization hint
- Only works when the consumer paths have similar computation patterns that Myelin can combine
- Does NOT help if consumer paths are already merged, or if paths have very different computation requirements
- The zeros tensor should be scalar `(1,)` or shape-compatible to avoid actual computation overhead
- Verify with profiling that TRT actually merges the kernels (check for single large `__myl_` kernel with all consumer ONNXNames)
