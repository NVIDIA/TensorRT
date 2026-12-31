---
name: 2026_07_07_03_01_45_conv-patch-embedding-to-gemm-replacement
time: 2026-07-07 03:01:45
description: When Conv patch embedding (kernel=stride, spatial_out=1) uses sm80 tactic on sm100, replace with Gemm for ~95% kernel speedup.
---

# Conv Patch Embedding → Gemm Replacement

## When to Apply
- Model contains a Conv node where `kernel_shape == strides` and padding is all zeros
- The Conv produces output with all spatial dimensions equal to 1 (degenerate case)
- TensorRT profiling shows this Conv using a legacy `sm80_xmma_fprop_implicit_gemm` tactic on sm100/sm101 platform
- This is common in Vision Transformers where patch embedding is implemented as Conv

## Problem Pattern

A patch embedding Conv with kernel=stride effectively computes exactly one output per spatial location, making it mathematically identical to a matrix multiplication:

```
Input: [B, C_in, D1, D2, ...] with kernel_shape = strides = [D1, D2, ...]
Weight: [C_out, C_in, D1, D2, ...]
Output: [B, C_out, 1, 1, ...] (all spatial dims = 1)
```

This is equivalent to:
```
Input reshaped: [B, C_in * D1 * D2 * ...] 
Weight reshaped: [C_out, C_in * D1 * D2 * ...]
Output: [B, C_out] = Input @ Weight^T + Bias
```

On sm100/sm101 (Thor), TensorRT lacks optimized Cask kernels for this degenerate 3D conv pattern and falls back to legacy sm80 tactics, which are 10-30x slower than the available cutlass3x Gemm kernels.

## Solution

1. Reshape the Conv weight from `[C_out, C_in, *kernel_shape]` to `[C_out, C_in * prod(kernel_shape)]`
2. Remove the Conv together with the Reshape/Cast nodes that only adapt its input and output layout
3. Insert a Gemm with `transB=1` using the reshaped weight and original bias
4. If the model uses FP8 quantization, add `TRT_FP8QuantizeLinear`/`TRT_FP8DequantizeLinear` (domain="trt") on both activation and weight to match the model's quantization scheme

## Pattern Detection

```python
for conv_node in model.graph.node:
    if conv_node.op_type != "Conv":
        continue
    kernel_shape = get_attr(conv_node, 'kernel_shape')
    strides = get_attr(conv_node, 'strides')
    pads = get_attr(conv_node, 'pads', [])
    if kernel_shape == strides and all(p == 0 for p in pads):
        # This is a degenerate patch embedding Conv
        # Check that it's preceded by Reshape and followed by Reshape
        # Replace with Gemm
```

## Replacement Structure

For an FP8 quantized model:
```
input [B, in_features] (bf16)
  → Cast (bf16 → fp32)
  → TRT_FP8QuantizeLinear (fp32 scale=1.0)
  → TRT_FP8DequantizeLinear (bf16 scale=1.0)  
  → Cast (→ bf16)
  → Gemm (transB=1, weight=[C_out, in_features], bias=[C_out])
  → [B, C_out] (bf16)
```

## Mathematical Correctness

For Conv with kernel=stride and zero padding:
- Each output position `(n, c_out, 0, 0, ...)` = Σ over `(c_in, k1, k2, ...)` of `input[n, c_in, k1, k2, ...] * weight[c_out, c_in, k1, k2, ...] + bias[c_out]`
- Since output spatial dims are all 1, there's exactly one receptive field = the entire input spatial extent
- This is identical to: `output[n, c_out] = flatten(input[n]) · flatten(weight[c_out]) + bias[c_out]`
- Which is: `Output = Input_flat @ Weight_flat^T + Bias` = Gemm with transB=1

## Performance Impact

| Metric | Before | After | Speedup |
|--------|--------|-------|---------|
| Patch embed kernel | 0.585 ms (sm80 tactic) | 0.017 ms (cutlass3x sm100 FP8) | **34x** |
| Reshape overhead | 0.048 ms | 0 ms | eliminated |
| **Total patch embed** | **0.633 ms** | **0.032 ms** | **20x** |

The replacement triggers `cutlass3x_sm100_tensorop_s128x256x32gemm_e4m3_e4m3_f32_bf16_bf16` — the optimal sm100 FP8 Gemm kernel with all DQ/Cast nodes fused into it.

## Key Takeaways

1. **Degenerate convolutions waste hardware**: When kernel=stride produces spatial output of all 1s, the Conv is a disguised MatMul. TensorRT's Conv kernel selection may fall back to legacy tactics that are orders of magnitude slower.
2. **Gemm is universally well-optimized**: TensorRT always has the latest cutlass3x tactics available for Gemm operations, making it the preferred form for linear projections.
3. **FP8 quantization amplifies the gain**: Adding FP8 QDQ to the replacement Gemm allows TensorRT to select FP8 Gemm kernels which are even faster than BF16/FP16 Gemm kernels.
4. **This pattern is common in ViTs**: SigLIP, CLIP, DINOv2, and other vision transformers often implement patch embedding as Conv with large kernel/stride equal to patch size.
