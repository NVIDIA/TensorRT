---
name: 2026_04_21_15_26_20_attention-seq-padding-vectorization
time: 2026-04-21 15:26:20
description: When an unfused attention's sequence length (e.g. 162) is not a multiple of 8 and its kgen kernels lack _vec or its MatMuls pick sm80 tactics, pad the sequence and mask the padded positions - ~2x per attention MatMul; not when attention already runs as one mha_v2 kernel.
---

# Pad an Unaligned Attention Sequence Length for Vectorization

## Problem: Attention Sequence Length Not Aligned to Vectorization Size

When the attention sequence length is not divisible by 8 (fp16 vec_size) or 16 (int8 vec_size), multiple attention kgen kernels lose vectorization (`_vec` suffix missing), and cask kernels may select suboptimal tactics (e.g., sm80 xmma instead of sm100 cutlass3x on Thor).

### Symptoms in Profiling
- Softmax-related kgen kernels (`DivMulMoveReshMean`, `AddMaxrSubExpSum`) lack `_vec` suffix
- Attention MatMul kernels use `sm80_xmma` instead of `cutlass3x_sm100` or `__myl_Fc`
- The sequence length appears as the last dimension in many attention tensors
- Multiple kernel patterns affected with same root cause (non-aligned sequence dim)

### Root Cause
The sequence length comes from concatenating different entity types:
```
entities = Concat(agents[B, 33, D], maps[B, 128, D], patches[B, 1, D], axis=1)
# Result: [B, 162, D] where 162 = 33 + 128 + 1
# 162 % 8 = 2 → NOT vectorization-friendly
```

### Solution: Pad Sequence to Next Multiple of 8

1. **Pad entity features** after the Concat node:
   ```python
   # [B, 162, D] → Pad → [B, 168, D] (pad 6 zeros along seq dim)
   pad_node = Pad(entity_tensor, pads=[0,0,0, 0,6,0], constant_value=0.0)
   ```

2. **Pad boolean mask** similarly:
   ```python
   # [B, 162] → Pad → [B, 168] (pad with False → padded positions are "invalid")
   pad_mask = Pad(mask_tensor, pads=[0,0, 0,6], constant_value=False)
   ```
   The `False` padding ensures: `Not(False)=True` → attention logits set to `-inf` → softmax gives 0 weight → padded positions don't affect computation.

3. **Update all Reshape constants** in the attention path that contain the old sequence length.

4. **Update value_info** entries that reference the old dimension.

### Expected Results
- Attention MatMul kernels switch to better tactics (e.g., cutlass3x sm100): **~2x speedup per kernel**
- Softmax kgen kernels may gain `_vec` suffix
- DivMulMoveReshMean kernels may get slightly worse due to larger data volume
- Net improvement depends on balance of gains vs. extra data cost

### Important Notes
- Padding BEFORE LayerNorm changes normalization statistics slightly (since LN computes over all positions including padded zeros). This causes small fp16 numerical differences (cosine sim > 0.9999).
- If exact numerical equivalence is required, pad AFTER all LayerNorm layers, just before the attention Q@K computation.
- The padded model output shapes are unchanged because downstream operations (Gather, Slice) operate on indices within the original range.
- Choose the padding target to be the next multiple of 8 for fp16, or 16 for int8.
- Only for unfused attention: when the attention already runs as one `_gemm_mha_v2` kernel, padding (with the mask it then needs) measured a net regression - mha_v2 handles unaligned sequence lengths itself.
