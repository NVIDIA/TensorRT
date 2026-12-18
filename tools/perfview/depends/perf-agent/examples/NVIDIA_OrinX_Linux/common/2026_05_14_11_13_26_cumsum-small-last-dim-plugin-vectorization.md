---
name: 2026_05_14_11_13_26_cumsum-small-last-dim-plugin-vectorization
time: 2026-05-14 11:13:26
description: When CumSum kernel is slow due to last dim=2 preventing fp16 vectorization, replace with half2-based plugin for 21x speedup (~0.19ms saving per instance).
---

# CumSum with Small Last Dimension - Plugin Replacement for Vectorization

## Problem Pattern

When a CumSum operation is applied to a tensor where the last dimension is small (e.g., 2) and not divisible by the fp16 vectorization size (8), the default TRT kgen kernel (`__myl_Cums`) has poor performance due to inability to vectorize memory accesses.

### Example:
```
input: shape [1, 600, 3, 13, 2]  (fp16)
CumSum(input, axis=-2)  # cumsum along dimension of size 13
output: shape [1, 600, 3, 13, 2]
```

### Why it's slow:
- Last dimension = 2 (fp16 vec_size = 8, so 2 % 8 ≠ 0)
- The kgen kernel cannot use vectorized loads/stores
- Each CumSum instance costs ~0.2ms despite small total data (46,800 elements)
- The cumsum dimension (13) is short, so the actual computation is trivial

## Solution

Create a custom PluginV3 (`CumSumAxis3`) that:
1. Casts the data pointer to `half2*` to read/write both last-dim elements simultaneously
2. Uses one thread per "lane" (one lane = one cumsum sequence of 13 elements)
3. Performs simple sequential prefix sum (13 steps is too short for parallel scan algorithms)
4. Uses `float2` accumulator for numerical stability

### Plugin kernel structure:
```cuda
// Total lanes = product of all dims except cumsum dim and last dim
// For [1, 600, 3, 13, 2]: lanes = 1 * 600 * 3 = 1800
__global__ void cumsum_half2_kernel(const half2* input, half2* output, 
                                     int num_lanes, int cumsum_len, int stride) {
    int lane_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane_idx >= num_lanes) return;
    
    float2 running_sum = {0.0f, 0.0f};
    int base = lane_idx * cumsum_len;  // with appropriate stride calculation
    
    #pragma unroll
    for (int t = 0; t < cumsum_len; t++) {
        half2 val = input[base + t];
        running_sum.x += __half2float(val.x);
        running_sum.y += __half2float(val.y);
        output[base + t] = __float22half2_rn(running_sum);
    }
}
```

### Key optimization: `half2` vectorization
- Since last dim = 2, adjacent elements (c=0, c=1) are contiguous in memory
- Reading/writing as `half2` provides coalesced 4-byte accesses
- This turns a scalar operation on 2 separate lanes into a vectorized operation on 1 combined lane

## Expected Benefits

- **21x speedup**: From ~0.2ms to ~0.01ms per instance
- **Savings**: ~0.19ms per CumSum node (if there are 2 instances, ~0.38ms total)
- The improvement is dramatic because the original kernel's bottleneck was entirely due to poor vectorization, not compute

## When to Apply

- CumSum (or similar scan) operations where the LAST dimension is 1 or 2 (not divisible by fp16 vec_size 8)
- The cumsum dimension is small (< 32) making sequential scan optimal
- The kernel appears as `__myl_Cums` in profiling with unexpectedly high latency (>0.1ms for <100K elements)
- Without a plugin, `2026_05_14_15_31_27_cumsum-replaced-by-matmul-triangular-matrix` gets 30-70% with a MatMul against a triangular matrix
- Total number of independent lanes is moderate (1000-10000), suitable for simple thread-per-lane approach
