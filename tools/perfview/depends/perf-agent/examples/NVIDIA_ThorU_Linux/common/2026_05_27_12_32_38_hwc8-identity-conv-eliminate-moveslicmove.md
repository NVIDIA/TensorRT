---
name: 2026_05_27_12_32_38_hwc8-identity-conv-eliminate-moveslicmove
time: 2026-05-27 12:32:38
description: When __myl_MoveSlicMove kernel on model input is caused by negative-step Slice, change input to fp16:hwc8 + identity conv. ~5x kernel speedup.
---

# HWC8 Input + Identity Conv to Remove a Negative-Step Slice MoveSlicMove Kernel

## Problem Pattern
A model input tensor with shape [1, C, H, W] (C divisible by 8) is consumed by a negative-step Slice (flip/reverse) that creates an expensive `__myl_MoveSlicMove` kernel in TensorRT.

### Symptoms
- A `__myl_MoveSlicMove` kernel takes 0.4+ms processing a model input tensor
- The Slice node uses negative steps (e.g., starts=[169,66], ends=[1,2], axes=[2,3], steps=[-1,-1])
- The input tensor has C divisible by 8 and dtype FP16
- Fusion breaking with Add(zeros) makes it WORSE (Myelin absorbs it)

### Root Cause
TensorRT in CHW format must reverse data along spatial dimensions, which requires reading the full tensor with non-sequential access patterns. The kernel outputs both the original tensor (for another consumer) and the flipped result.

## Solution
Change the input tensor's I/O format from `fp16:chw` to `fp16:hwc8` and insert a 1x1 identity Conv after it.

### Step 1: Insert identity Conv
```python
# Create identity weight [C, C, 1, 1]
identity_weight = np.zeros((C, C, 1, 1), dtype=np.float16)
for i in range(C):
    identity_weight[i, i, 0, 0] = 1.0

# Insert Conv node after the input, before all consumers
conv_node = helper.make_node('Conv',
    inputs=[input_name, weight_name],
    outputs=[conv_output_name],
    kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0])
```

### Step 2: Change input format
Change the `--inputIOFormats` for this tensor from `fp16:chw` to `fp16:hwc8`.

### Step 3: Provide input data in HWC8 layout
```python
# Convert CHW to HWC8 for the input tensor
input_hwc8 = input_chw.transpose(0, 2, 3, 1)  # [N,C,H,W] → [N,H,W,C]
```

### How it works
- HWC8 input format gives TRT the data in a different memory layout
- The identity Conv serves as a layout conversion point
- TRT can now handle the downstream Slice operation more efficiently
- The `__myl_MoveSlicMove` kernel is replaced by a simple `__myl_Slic` kernel + small identity Conv

### Key Results
| Metric | Before (CHW) | After (HWC8) |
|--------|-------------|--------------|
| MoveSlicMove kernel | 0.41ms | Eliminated |
| Identity Conv | N/A | 0.04ms |
| Slice kernel | (fused above) | 0.04ms |
| **Total** | **0.41ms** | **0.08ms** |

### Applicability
This optimization applies when:
1. A model input has C divisible by 8 and FP16 dtype
2. The input is consumed by a negative-step Slice (flip/reverse operation)
3. The expensive `__myl_MoveSlicMove` kernel appears in profiling
4. The input format can be changed from CHW to HWC8
5. The caller can provide the tensor in NHWC memory layout
