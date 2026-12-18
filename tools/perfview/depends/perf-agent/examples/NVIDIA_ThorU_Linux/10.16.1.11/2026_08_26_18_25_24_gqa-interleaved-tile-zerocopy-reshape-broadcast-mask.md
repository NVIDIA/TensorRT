---
name: 2026_08_26_18_25_24_gqa-interleaved-tile-zerocopy-reshape-broadcast-mask
time: 2026-08-26 18:25:24
description: When GQA Tile(K/V) kernels dominate latency over mha_v2 compute, regroup Q heads + reshape-broadcast mask for ~40% model gain.
---

# GQA with Interleaved K/V Tile: Regroup Q Heads Instead of Tiling K/V

## Problem Pattern

GQA (Grouped Query Attention) model where K and V are physically replicated via `Tile` to match the number of query heads. The Tile kernels (`__myl_Repl*Move`) cost MORE than the actual attention computation (`_gemm_mha_v2`).

**Original graph structure**:
```
t0 = Tile(k, repeats=[1, num_groups, 1, 1])   # K replication
t1 = Tile(v, repeats=[1, num_groups, 1, 1])   # V replication
t2 = Transpose(t0, perm=[0,1,3,2])            # K^T
t3 = MatMul(q, t2)                            # Q @ K^T
t4 = Mul(t3, scale)                           # Scale
t5 = Add(t4, mask)                            # Add mask
t6 = Cast(t5, to=fp32)
t7 = Softmax(t6, axis=-1)
t8 = Cast(t7, to=fp16)
out = MatMul(t8, t1)                          # attn @ V
```

**Shapes**: q[B, num_heads, q_seq, head_dim], k/v[B, num_kv_heads, kv_seq, head_dim], mask[B, 1, q_seq, kv_seq]

## Key Insight

1. **Tile creates an INTERLEAVED pattern**, not grouped: `Tile(k[B,2,S,D], [1,4,1,1])` gives `[kv0,kv1,kv0,kv1,kv0,kv1,kv0,kv1]`, meaning heads 0,2,4,6 use KV head 0 and heads 1,3,5,7 use KV head 1.

2. **Breaking mha_v2 can be BENEFICIAL**: When the overhead of preparing mha_v2 inputs (Tile + Transpose + Move reformats) exceeds the benefit of fused attention, using separate MatMul kernels with no Tile is faster.

3. **Mask broadcast via reshape trick**: Instead of tiling mask from `[B,1,q_seq,kv_seq]` to `[B,1,merged_seq,kv_seq]`, reshape attention scores from `[B,num_kv_heads,merged_seq,kv_seq]` to `[B,num_heads,q_seq,kv_seq]`, apply mask (broadcasts on dim 1), then reshape back. This is FREE in TRT (Reshape is no-op).

## Solution

1. **Regroup Q by KV head assignment** (handles interleaved Tile pattern):
   ```
   q[B, num_heads, q_seq, D] 
   → reshape[B, num_groups, num_kv_heads, q_seq, D]
   → transpose(0, 2, 1, 3, 4) → [B, num_kv_heads, num_groups, q_seq, D]
   → reshape[B, num_kv_heads, num_groups*q_seq, D]
   ```

2. **Direct attention with ungrouped K/V** (eliminates K/V Tile):
   ```
   K^T = Transpose(K)  # [B, num_kv_heads, D, kv_seq]
   scores = MatMul(Q_regrouped, K^T)  # [B, num_kv_heads, merged_seq, kv_seq]
   ```

3. **Mask via reshape broadcast** (eliminates mask Tile):
   ```
   scores_reshaped = Reshape(scores*scale, [B, num_heads, q_seq, kv_seq])
   masked = Add(scores_reshaped, mask)  # mask[B,1,q_seq,kv_seq] broadcasts on dim 1
   scores_back = Reshape(masked, [B, num_kv_heads, merged_seq, kv_seq])
   ```

4. **Softmax + MatMul2 + output ungroup**:
   ```
   softmax_out = Softmax(scores_back, axis=-1)
   out_merged = MatMul(softmax_out, V)  # [B, num_kv_heads, merged_seq, D]
   out = ungroup_transpose(out_merged)  # [B, num_heads, q_seq, D]
   ```

## Why This Works on TRT

- Reshape is a no-op (zero cost)
- Small Q/output transposes (on `num_groups * num_kv_heads * q_seq * D` elements) are MUCH cheaper than large K/V Tile (on `num_kv_heads * kv_seq * D * num_groups` elements)
- Softmax kernel fuses with Mul, Add, Cast, and surrounding Reshapes into one efficient `__myl_MulReshAddReshCastMaxrSubExpSumDivMulCast` kernel
- Separate `__myl_Fc` MatMul kernels execute without any reformat overhead

`2026_08_26_10_00_01_gqa-repeat-kv-zero-copy-reshape` is the same idea for K/V repeated by `Expand` (grouped, not interleaved, head order).

## Measured Results

- Baseline: 0.0255 ms (mha_v2 with Tile overhead)
- Optimized: 0.01526 ms (separate kernels, no Tile)
- **Speedup: 40.2%**
- Accuracy: cosine sim = 0.99999946 (mathematically exact; tiny FP16 ordering diff)
