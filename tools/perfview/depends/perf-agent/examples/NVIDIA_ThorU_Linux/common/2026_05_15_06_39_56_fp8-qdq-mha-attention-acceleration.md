---
name: 2026_05_15_06_39_56_fp8-qdq-mha-attention-acceleration
time: 2026-05-15 06:39:56
description: When FP16 mha_v2 kernel is the dominant bottleneck and attention structure satisfies FP8 MHA requirements, insert FP8 QDQ for ~8% MHA gain.
---

# FP8 QDQ Insertion for MHA Attention Acceleration

## When to Apply
- TensorRT profiling shows an `_gemm_mha_v2_` kernel running in FP16 (inputs show `Format/Datatype: Half`)
- The MHA kernel is a significant fraction of total latency (>20%)
- The attention structure is legal for FP8 MHA:
  - `MatMul -> Softmax -> MatMul` (simplest case)
  - `MatMul -> Mul/Div -> Softmax -> MatMul` (with scaling)
  - `MatMul -> Mul/Div -> Add -> Softmax -> MatMul` (with scaling and mask)
- `8 < head_size <= 256`
- Platform supports FP8 (Thor sm100/sm101/sm110)

## Problem Pattern
```
# Attention subgraph (already triggers FP16 mha_v2):
Q = [B*H, S, D]    # FP16
K_T = [B*H, D, S]  # FP16  
V = [B*H, S, D]    # FP16
scores = MatMul(Q, K_T)        # [B*H, S, S]
weights = Softmax(scores)      # [B*H, S, S]
output = MatMul(weights, V)    # [B*H, S, D]
```
Profiling shows: `_gemm_mha_v2_` with `Format/Datatype: Half` inputs.

## Solution: Insert TRT FP8 QDQ on All Attention MatMul Inputs

Insert `TRT_FP8QuantizeLinear` → `TRT_FP8DequantizeLinear` pairs on ALL 4 inputs to the two attention MatMuls:

```python
import numpy as np
import onnx
from onnx import helper
import onnx.numpy_helper as numpy_helper

# Create FP16 scalar scale (value=1.0 for arbitrary quantization without calibration)
fp8_scale = numpy_helper.from_array(np.array(1.0, dtype=np.float16), name="fp8_scale")
model.graph.initializer.append(fp8_scale)

# For each attention MatMul input tensor, insert QDQ pair:
def insert_fp8_qdq(model, tensor_name, consumer_node, input_idx, prefix):
    q_out = f"{prefix}_quantized"
    dq_out = f"{prefix}_dequantized"
    
    q_node = helper.make_node("TRT_FP8QuantizeLinear",
        inputs=[tensor_name, "fp8_scale"], outputs=[q_out],
        name=f"{prefix}_Q", domain="trt")
    dq_node = helper.make_node("TRT_FP8DequantizeLinear", 
        inputs=[q_out, "fp8_scale"], outputs=[dq_out],
        name=f"{prefix}_DQ", domain="trt")
    
    consumer_node.input[input_idx] = dq_out
    # Insert Q and DQ nodes before consumer_node in graph
    return [q_node, dq_node]

# Insert on MatMul1 (Q @ K^T):
#   input[0] = Q tensor
#   input[1] = K^T tensor
# Insert on MatMul2 (Softmax_out @ V):
#   input[0] = Softmax output tensor
#   input[1] = V tensor
```

## Key Requirements
1. **DQ scale must be FP16** (elem_type=10): This ensures DQ output is FP16, maintaining StronglyTyped compatibility with surrounding nodes.
2. **QDQ on ALL 4 inputs**: Both MatMuls need QDQ on both inputs. If only one MatMul has QDQ, MHA fusion may break.
3. **domain="trt"**: TRT FP8 QDQ nodes use the `trt` domain, not standard ONNX domain.
4. **Scale value**: Use 1.0 for exploration without calibration data. In production, use calibrated scales.

## Why It Works
- On Thor (sm100+), TensorRT's `mha_v2` kernel has an FP8 variant that performs attention computation in FP8 precision
- FP8 uses fewer bits → higher arithmetic throughput and less memory bandwidth per element
- The QDQ nodes fuse INTO the MHA kernel (appear in kernel's ONNXNames), adding no standalone reformat kernels
- Upstream preparation kernels (e.g., RoPE) can also fuse the QuantizeLinear, outputting FP8 directly

## Expected Results
| Metric | FP16 mha_v2 | FP8 mha_v2 | Change |
|--------|-------------|------------|--------|
| MHA kernel | 0.105 ms | 0.097 ms | **-7.7%** |
| Kernel inputs | `Half` | `FP8` | precision change |
| Upstream kernels | output Half | output FP8 (fused Q) | Cast absorbed |

Typical overall improvement: **5-10%** of total model latency when MHA is dominant.

## Important Notes
- FP8 QDQ introduces quantization error. For exploration (no calibration), use scale=1.0. For production, calibrate scales from representative data.
- If attention has a mask `Add` BETWEEN `Softmax` and second `MatMul`, the structure is invalid and FP8 MHA won't trigger.
- Verify with profiling that kernel inputs show `FP8` format after insertion.
- If standalone `__myl_Cast` kernels appear (QDQ not fused), the insertion point may need adjustment.
- This works best when combined with other optimizations (e.g., RoPE reorder) that already reduced non-MHA latency.
- Do NOT combine FP8 MHA with INT8 quantization on the same attention module.
