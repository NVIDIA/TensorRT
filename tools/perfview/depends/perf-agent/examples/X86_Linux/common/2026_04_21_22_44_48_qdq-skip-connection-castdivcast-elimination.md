---
name: 2026_04_21_22_44_48_qdq-skip-connection-castdivcast-elimination
time: 2026-04-21 22:44:48
description: When CastDivCast kernels appear at residual Add nodes of an INT8 model because the skip connection has no Q/DQ, add a Q/DQ pair on the skip input reusing the existing scale - 0.1-0.5 ms per residual Add.
---

# Add Q/DQ on Residual Skip Connections to Remove CastDivCast Kernels

## Problem: Isolated CastDivCast Kernels at Residual Add Nodes

### Symptom
In an INT8-quantized CNN, `__myl_CastDivCast` kgen kernels appear at residual Add nodes. These kernels perform `Cast(FP16→FP32) → Div(by scale) → Cast(FP32→INT8)` — essentially an implicit quantization step. They appear when one input to the Add (the skip/shortcut connection) has no explicit Q/DQ, but the downstream fused Conv+BN+Add+Relu Cask kernel requires INT8 input on both paths.

Typical latency: 0.1–0.5ms per kernel depending on tensor size (e.g., 0.46ms for [3,32,320,640]).

### Pattern
```
# INT8-quantized residual block
# Main path (has Q/DQ):
x_q = QuantizeLinear(x_relu, scale1, zp)     # [B, C, H, W] fp16 → int8
x_dq = DequantizeLinear(x_q, scale1, zp)     # int8 → fp16
conv_out = Conv(x_dq, weights)                # INT8 Conv
bn_out = BatchNormalization(conv_out)          # Fused with Conv

# Skip path (MISSING Q/DQ — causes CastDivCast):
# x_relu goes directly to Add without quantization
add_out = Add(bn_out, x_relu)                 # ← skip input is FP16, no Q/DQ
relu_out = Relu(add_out)
```

TRT needs the skip input in INT8 to fuse `Conv+BN+Add+Relu` into a single Cask kernel with residual addition. Without explicit Q/DQ, TRT creates a standalone `__myl_CastDivCast` kernel to convert the skip tensor from FP16 to INT8.

### Root Cause
The model's quantization calibration or export process missed inserting Q/DQ nodes on the residual skip connection paths. The main Conv paths have proper Q/DQ, but the identity shortcut paths bypass quantization. TRT's StronglyTyped mode then forces an implicit quantization kernel.

### Solution
Insert explicit Q/DQ pairs on the skip connection input to each residual Add node. Reuse the scale from an existing QuantizeLinear that already quantizes the same tensor (the Relu output).

```python
# For each Add node matching the pattern:
# 1. Identify the Relu input (skip path) and BN input (main path)
# 2. Find the existing Q node on the same Relu output
# 3. Copy its scale and zero_point
# 4. Insert Q_new → DQ_new between Relu output and Add input

# Before: x_relu → Add
# After:  x_relu → Q_new(scale) → DQ_new(scale) → Add
```

### Detection Criteria
1. Find `__myl_CastDivCast` kernels in profiling output
2. Check their ONNXNames — they typically show just an `Add` node name
3. Verify the Add node has: one input from `Relu` (skip) + one from `BatchNormalization` (main)
4. Confirm the Add output feeds a single `Relu` consumer
5. Confirm the Relu (skip) output also feeds a `QuantizeLinear` (provides the scale to reuse)

### Expected Gain
- Each CastDivCast kernel is fully eliminated (0ms replacement cost)
- The Q_new fuses into the upstream Conv's Cask kernel
- The DQ_new fuses into the downstream Conv's Cask kernel
- Typical gain: 0.1–0.5ms per residual Add, with larger tensors yielding larger gains
- For 7 residual blocks in a network: ~1.5–2.0ms total gain

### Important Notes
- This optimization adds quantization to the skip path, which introduces minor numerical differences (INT8 round-trip). Typically acceptable for INT8 models.
- Only apply when the Add pattern matches exactly: `Relu + BN → Add → Relu` with Q available on the Relu output.
- The scale reuse from the existing Q node ensures consistent quantization parameters.
