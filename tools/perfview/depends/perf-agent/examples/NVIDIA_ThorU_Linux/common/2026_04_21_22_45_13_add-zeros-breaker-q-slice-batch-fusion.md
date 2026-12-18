---
name: 2026_04_21_22_45_13_add-zeros-breaker-q-slice-batch-fusion
time: 2026-04-21 22:45:13
description: When a MulMinMaxRounCastSlic kernel quantizes the full batch tensor before a batch Slice, insert Add(zeros) between the Slice and its Concat consumer so Q runs on the sliced tensor - 0.2-0.4 ms per kernel.
---

# Add(zeros) Fusion Breaker so Q Runs on the Batch-Sliced Tensor

## Problem: Expensive Q+Slice Fusion on Batch-Sliced Tensors

### Symptom
A `__myl_MulMinMaxRounCastSlic` kgen kernel reads a full batch tensor (e.g., [3,C,H,W]) but only outputs a batch-sliced and quantized subset (e.g., [2,C,H,W] Int8). The kernel fuses a `QuantizeLinear` with a `Slice(axis=0)` into one operation, performing quantization on the full tensor before slicing — wasting computation on the unused batch elements.

Typical scenario: multi-camera network outputs at batch=3 being split to batch=2 for different heads.

### Pattern
```
# Backbone feature at full batch
x = Relu(BN(Conv(...)))               # [3, C, H, W] fp16

# Path A: Full-batch quantization (for other consumers)
x_q = QuantizeLinear(x, scale)        # [3, C, H, W] → int8

# Path B: Batch-slice to subset, then into ConvTranspose-based feature fusion
x_sliced = Slice(x, starts=[0], ends=[2], axes=[0])  # [2, C, H, W] fp16
x_concat = Concat(ConvTranspose_output, x_sliced)     # Feature fusion
x_concat_q = QuantizeLinear(x_concat, scale2)          # [2, C+C', H, W] → int8
```

Myelin fuses `x_concat_q + Slice + Concat` into `__myl_MulMinMaxRounCastSlic`, reading the full [3,C,H,W] tensor and performing Q on all 3 batches even though only 2 are needed.

### Root Cause
When a Slice output feeds both a QuantizeLinear and a Concat, Myelin traces backward through the Concat and Slice to the original full-batch tensor and fuses the Q computation across the full tensor. This wastes 33% (for 3→2 slice) of Q computation.

### Solution
Insert `Add(x_sliced, zeros)` between the Slice output and the Concat input, where zeros has shape `[1,C,1,1]` (broadcastable). This breaks the Myelin fusion path from Q back through Concat to the full tensor.

```python
# Before: Slice → [QuantizeLinear, Concat]
# After:  Slice → [QuantizeLinear, Add(zeros) → Concat]

zeros = np.zeros([1, C, 1, 1], dtype=np.float16)  # Broadcastable
x_fb = Add(x_sliced, zeros)                         # Fusion breaker
x_concat = Concat(ConvTranspose_output, x_fb)        # Now uses broken tensor
```

After breaking, the Q now runs on the smaller [2,C,H,W] tensor instead of [3,C,H,W].

### Detection Criteria
1. Find `__myl_MulMinMaxRounCast*Slic*` kernels in profiling
2. Check that input is larger than output (batch dimension reduced)
3. Verify the Slice output has exactly 2 consumers: QuantizeLinear + Concat
4. Confirm the Concat also receives input from a ConvTranspose (feature fusion pattern)

### Expected Gain
- 0.2–0.4ms per kernel, depending on tensor size
- Only beneficial for the largest tensor scale; at smaller scales the Add overhead may exceed the Q savings
- Apply conservatively: pick the single largest matching pattern first and profile

### Important Notes
- `Add(x, zeros)` works as a fusion breaker here because Myelin cannot trace the quantization path backward through the Add. However, in other contexts Myelin may fuse through `Add(x,0)` — effectiveness depends on the specific fusion graph.
- `Conv(identity)` would also work but has higher overhead for this use case (`2026_04_21_01_06_06_identity-conv-fusion-breaker-pad-slice-resize` is a case where only the Conv worked).
- Only apply to batch-dimension Slice (axis=0) with starts=0.
