---
name: 2026_05_27_12_32_18_per-channel-plugin-hwc8-per-pixel-rewrite
time: 2026-05-27 12:32:18
description: When a plugin processes per-channel ops (ArgMax/Softmax) on CHW tensor with costly pre-transpose, rewrite for HWC8 per-pixel processing. ~4.6x kernel speedup.
---

# Rewrite a Per-Channel Plugin for HWC8 Per-Pixel Processing

## Problem Pattern
A TensorRT plugin performs per-channel operations (ArgMax, Softmax, passthrough) on a 4D tensor in CHW layout, preceded by a `__myl_Tran` reformat kernel.

### Symptoms
- Plugin kernel: ~1.0ms for element-wise per-channel operations on [B, C_small, H, W] (e.g., [1, 24, 1200, 400])
- Pre-plugin transpose kernel: ~0.17ms (`__myl_Tran`)
- Theoretical I/O minimum: ~0.02ms → actual is 50× worse
- The plugin processes each output element independently with branching (if/else on channel index)
- CHW layout means strided access when reading across channels for one spatial position

### Root Cause
The original kernel uses a 1-thread-per-output-element design in CHW layout:
- For Softmax over 8 channels: each thread must read 8 values at stride H*W apart → non-coalesced
- Same data is loaded redundantly by 8 different threads (one per softmax output)
- Branch divergence from if/else chain on output channel index

## Solution
Rewrite the plugin to accept **HWC8 input format** with **1-thread-per-pixel** processing:

### Step 1: Change input format to HWC8
- In `supportsFormatCombination()`: accept `kHWC8` format for input
- Data is now stored as [B, H, W, C_padded] → coalesced 48-byte reads per pixel
- Eliminates the pre-plugin transpose kernel entirely

### Step 2: Per-pixel kernel design
```cuda
// Each thread processes ONE spatial position
int pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
if (pixel_idx >= total_pixels) return;

// Load ALL input channels contiguously - perfectly coalesced!
const half* pixel_ptr = input + pixel_idx * C_padded;
half channels[24]; // load via int4 vectorized loads (3 × 16 bytes)

// Compute ALL outputs for this pixel (no branching on output channel)
// ArgMax, Softmax, passthrough - all computed once per pixel
```

### Step 3: Vectorized I/O
- Input: 3 × `int4` loads = 48 bytes per pixel (24 FP16 channels)
- Output: Write 22 FP32 values per pixel (88 bytes)
- Block size: 256 threads → 1875 blocks for 480K pixels

### Key Results
| Metric | Before | After |
|--------|--------|-------|
| Plugin kernel | 1.06ms | 0.27ms |
| Transpose kernel | 0.17ms | Eliminated |
| **Total** | **1.23ms** | **0.27ms** |
| Accuracy | reference | bit-exact |

### Applicability
This optimization applies when:
1. A plugin performs per-channel operations (ArgMax, Softmax, reduction along C)
2. Input is in CHW layout with small channel count (C < 64)
3. A pre-plugin transpose/reformat kernel exists
4. C is divisible by 8 (for HWC8 format compatibility)
5. Spatial dimensions are large (H*W > 100K pixels)
