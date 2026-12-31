---
name: 2026_05_14_13_01_47_gridsample-hwc8-format-plugin-vectorized-channel-access
time: 2026-05-14 13:01:47
description: When GridSample has CHW8→linear reformat before it, create HWC8-native plugin with vectorized float4 channel reads. 4.3x speedup (~0.23ms saving).
---

# GridSample with HWC8 Input Format for Vectorized Channel Access

## Problem Pattern

When a GridSample node receives input from a Conv node, TRT typically stores the Conv output in kHWC8 (or kCHW32) format. The default GridSample kgen kernel requires kLINEAR (NCHW row-major) input, forcing an expensive reformat kernel. Additionally, the GridSample in NCHW layout has terrible memory access because reading all C channels at one spatial position requires C scattered reads with stride H*W.

### Profiling Symptoms:
- A Reformat kernel before GridSample converting "Channel major FP16 format where channel % 8 == 0" to "Row major linear FP32" (~0.1ms)
- A `__myl_CastGridCastTran` kgen kernel for GridSample + Cast + Transpose (~0.2ms)
- Total: ~0.3ms for the GridSample area

### Example graph pattern:
```
Conv(input, weight) -> feature_map [N, C, H, W]  (stored in kHWC8)
GridSample(feature_map, grid) -> output [N, C, H_out, W_out]
Transpose(output, perm=[0,2,3,1]) -> transposed [N, H_out, W_out, C]
```

## Solution

Create a PluginV3 (`GridSampleFp16`) that:
1. Declares `supportsFormatCombination` to accept kHWC8 for the feature map input and output
2. Reads from HWC memory layout where all C channels at position (y,x) are CONTIGUOUS
3. Uses vectorized `float4` loads (8 halfs = 16 bytes per load) to read channels in groups of 8
4. Output logical shape is [N, C, H_out, W_out] with kHWC8 format (physical: [N, H_out, W_out, C])
5. Keep the downstream Transpose node in the ONNX graph - TRT will recognize that kHWC8 → Transpose(perm=[0,2,3,1]) is a no-op reformat

### Key kernel change (NCHW vs HWC8 reads):
```cpp
// OLD (NCHW): 128 scattered reads per position (C=32 channels × 4 neighbors)
feature_map[c * H * W + y * W + x]  // stride = H*W = 102,400 between channels

// NEW (HWC8): 16 vectorized loads per position (4 neighbors × 4 float4 loads of 8 channels)
float4* base = (float4*)(feature_map + y * W * C + x * C);
float4 data = base[group_idx];  // reads 8 contiguous half values
```

### supportsFormatCombination:
```cpp
bool support_list[] = {
    inOut[0].desc.type == DataType::kHALF && inOut[0].desc.format == TensorFormat::kHWC8,   // feature_map
    inOut[1].desc.type == DataType::kHALF && inOut[1].desc.format == TensorFormat::kLINEAR, // grid
    inOut[2].desc.type == DataType::kHALF && inOut[2].desc.format == TensorFormat::kHWC8    // output
};
```

### getOutputShapes (NCHW logical for kHWC8):
```cpp
outputs[0].d[0] = inputs[1].d[0];  // N
outputs[0].d[1] = inputs[0].d[1];  // C (from feature_map)
outputs[0].d[2] = inputs[1].d[1];  // H_out (from grid)
outputs[0].d[3] = inputs[1].d[2];  // W_out (from grid)
```

## Expected Benefits

- **4.3x speedup**: From ~0.30ms (reformat + GridSample kgen) to ~0.07ms
- **Eliminates reformat**: No CHW8→FP32 conversion needed
- **Vectorized access**: 16 contiguous `float4` reads vs 128 scattered half reads per sample point
- **C must be multiple of 8** for kHWC8 format (C=32, 64, 128 etc. work perfectly)

## When to Apply

- GridSample with bilinear mode, zeros padding, align_corners=False
- Feature map has channels divisible by 8 (C % 8 == 0)
- Feature map comes from Conv/pooling that naturally produces kHWC8 format
- A Reformat kernel appears before GridSample in profiling (converting CHW8 → linear)
- GridSample is followed by Transpose(perm=[0,2,3,1]) converting NCHW → NHWC
