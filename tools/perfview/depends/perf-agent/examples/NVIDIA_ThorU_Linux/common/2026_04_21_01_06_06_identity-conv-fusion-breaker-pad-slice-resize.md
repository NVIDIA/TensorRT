---
name: 2026_04_21_01_06_06_identity-conv-fusion-breaker-pad-slice-resize
time: 2026-04-21 01:06:06
description: When Pad+Slice+Resize pattern fuses into slow kgen kernel (>5x slower than expected), insert 1x1 identity Conv to break fusion. ~60-80% kernel speedup.
---

# Identity 1x1 Conv as Fusion Breaker for Pad + Slice + Resize + Q

## Problem: Slow Myelin Fusion of Pad + Slice + Resize + QuantizeLinear

### Symptom
A kgen kernel with tactic name containing `ReplReplConcSlicResiSlicMulMinMaxRounCast` (or similar Pad+Slice+Resize+Q combination) is 5-15x slower than the individual operations would be separately. This occurs when:

1. A tensor is fed to a `Pad` node (typically padding one spatial dimension)
2. The Pad output feeds 2+ `Slice` nodes (cropping different regions)
3. Each Slice feeds a `Resize` (bilinear) node
4. The resized results feed `QuantizeLinear` nodes
5. The same input tensor also feeds other `QuantizeLinear` nodes directly

Myelin fuses all these operations into a single huge kernel with irregular memory access patterns.

### Pattern
```
# Input tensor has multiple consumers sharing the same source
t = Relu(...)                                    # [B, C, H, W], fp16
t_q = QuantizeLinear(t, scale, zp)               # Isolated Q (one consumer path)
t_slice = Slice(t, batch_start, batch_end)       # [b, C, H, W] where b < B
t_padded = Pad(t_slice, pads=[0,0,0,0, 0,0,X,0])# Pad H dimension
t_crop1 = Slice(t_padded, ...)                   # [1, C, h1, W]
t_crop2 = Slice(t_padded, ...)                   # [1, C, h2, W]
t_resized1 = Resize(t_crop1, mode="linear")      # [1, C, H, W]
t_resized2 = Resize(t_crop2, mode="linear")      # [1, C, H, W]
t_concat = Concat(t_resized1, t_resized2, axis=0)# [b, C, H, W]
t_concat_q = QuantizeLinear(t_concat, ...)        # Another Q
```

### Root Cause
Myelin sees that `t_q`, `Pad`, and `t_concat_q` all trace back to the same input tensor, so it fuses everything into one kgen kernel. The resulting kernel has:
- Padding logic (irregular memory writes)
- Multi-axis slicing (non-contiguous reads)
- Bilinear interpolation (compute-heavy per-element)
- Quantization (scale+clip+round)

All in one kernel with poor memory access patterns, making it much slower than separate specialized kernels.

### Solution: Insert 1×1 Identity Conv Before Pad

Insert a **fp16 1×1 identity Conv** (weights = eye matrix, no bias) between the tensor feeding the Pad and the Pad node itself:

```python
import numpy as np
from onnx import numpy_helper, helper

def insert_identity_conv_before_pad(model, pad_node, pad_input_tensor, channel_count, suffix):
    """Insert fp16 1x1 identity Conv before a Pad node to break myelin fusion."""
    # Create identity weight [C, C, 1, 1] in fp16
    eye_weight = np.eye(channel_count, dtype=np.float16).reshape(channel_count, channel_count, 1, 1)
    weight_name = f"fb_weight_{suffix}"
    weight_tensor = numpy_helper.from_array(eye_weight, name=weight_name)
    model.graph.initializer.append(weight_tensor)
    
    # Create Conv node
    conv_output = f"{pad_input_tensor}_fb_out"
    conv_node = helper.make_node(
        'Conv',
        inputs=[pad_input_tensor, weight_name],
        outputs=[conv_output],
        name=f"FusionBreaker_Conv_{suffix}",
        dilations=[1, 1], group=1, kernel_shape=[1, 1],
        pads=[0, 0, 0, 0], strides=[1, 1]
    )
    
    # Update Pad's input to use Conv output
    for i, inp in enumerate(pad_node.input):
        if inp == pad_input_tensor:
            pad_node.input[i] = conv_output
            break
    
    # Insert Conv before Pad in the graph
    pad_idx = list(model.graph.node).index(pad_node)
    model.graph.node.insert(pad_idx, conv_node)
```

### Why This Works
- **Conv nodes generate Cask kernels** (cutlass/cublas), which myelin cannot fuse through
- This creates a hard boundary: operations before the Conv and after the Conv become separate myelin subgraphs
- The identity Conv itself runs as an efficient Cask kernel (low overhead)
- `Add(x, 0)`, `Mul(x, 1)`, and `Q→DQ` pairs did **NOT** work as fusion breakers in this pattern — myelin fused through them (elsewhere `Add(zeros)` can work, see `2026_04_21_22_45_13_add-zeros-breaker-q-slice-batch-fusion`; always confirm with profiling)

### Why Other Approaches Failed Here
| Approach | Result | Reason |
|----------|--------|--------|
| `Add(x, zeros)` | ❌ Fused through | Myelin recognizes it as no-op |
| `Q → DQ` pair | ❌ Fused through | Myelin handles Q/DQ natively |
| `Mul(x, ones)` | ❌ Fused through | Myelin optimizes away |
| **1×1 Conv (identity)** | ✅ Breaks fusion | Cask kernel boundary |
| Depthwise 1×1 Conv | ✅ Works but slightly slower | Higher overhead than regular Conv |

### Expected Speedup
The slow fused kernel is typically reduced by **60-80%**. For a 1.98ms fused kernel, the replacement is:
- Identity Conv: ~0.21ms
- Separate Pad+Resize kernel: ~0.12ms
- Other Q kernels: ~0.34ms
- **Total: ~0.67ms** (save ~1.3ms, 66% reduction)

### How to Identify This Pattern
1. Look for kgen kernels with tactic names containing `Repl` + `Slic` + `Resi` + `MulMinMaxRounCast`
2. Check if the kernel's ONNX names include `Pad`, `Slice`, `Resize`, and `QuantizeLinear`
3. Verify the kernel is significantly slower than expected (>5x what individual ops would take)
4. Confirm the Pad node has H-only or W-only padding, feeds 2 Slices, each feeding a Resize
