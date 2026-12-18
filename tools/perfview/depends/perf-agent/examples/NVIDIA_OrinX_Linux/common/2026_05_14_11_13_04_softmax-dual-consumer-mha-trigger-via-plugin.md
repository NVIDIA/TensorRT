---
name: 2026_05_14_11_13_04_softmax-dual-consumer-mha-trigger-via-plugin
time: 2026-05-14 11:13:04
description: When Softmax has dual consumers preventing MHA v2, replace the side branch with an opaque plugin to enable MHA. Saves ~0.15ms per instance.
---

# Enabling MHA v2 by Replacing Softmax Side Branch with Plugin

## Problem Pattern

When a Softmax node in an attention module has two consumers:
1. Primary path: Softmax → MatMul (attention value projection)
2. Side path: Softmax → Reshape → ReduceMean (average attention weights across heads)

TensorRT cannot trigger the fast `_gemm_mha_v2` kernel because:
- MHA v2 requires the entire chain (MatMul1 → [Scale/Mask] → Softmax → MatMul2) to have no branching
- Having ANY extra consumer on the Softmax output breaks MHA v2 selection
- Even adding the extra consumer on the Add (mask) node BETWEEN MatMul1 and Softmax breaks MHA v2

### Pattern:
```
Q_scaled = Mul(Q, scale)           # Q scaling
scores = MatMul(Q_scaled, K_T)      # Q @ K.T -> [num_heads, seq_q, seq_k]
masked_scores = Add(scores, mask)   # + attention mask
attn_weights = Softmax(masked_scores)  # attention weights
attn_out = MatMul(attn_weights, V)     # PRIMARY consumer -> attention output
reshaped = Reshape(attn_weights, [1, H, seq_q, seq_k])  # SIDE consumer
mean_attn = ReduceMean(reshaped, axes=[1])  # average over heads
```

### Key Constraints Discovered:
1. **Softmax output** must be single-consumer for MHA v2
2. **Add output** (between MatMul1 and Softmax) must also be single-consumer
3. **MatMul1 inputs** (Q_scaled, K_T) CAN have multiple consumers without breaking MHA
4. **Mask tensor** (input to Add) CAN have multiple consumers without breaking MHA
5. TRT's CSE eliminates duplicate Softmax nodes that share the same input, preventing workarounds
6. Myelin also merges two Softmax paths even with Add-zero fusion breakers

## Solution

Replace the side branch (Reshape + ReduceMean) with an opaque PluginV3 that:
- Takes inputs BEFORE or AT THE START of the MHA chain: Q_scaled, K_T, mask
- Internally recomputes: Q@K + mask → Softmax → ReduceMean
- Outputs the mean attention weights

```python
# Remove: Reshape and ReduceMean nodes that consume Softmax output
# Add: Plugin node consuming Q_scaled, K_T, mask (all inputs that are OUTSIDE the MHA chain)
plugin_node = make_node(
    'SoftmaxReduceMean',  # custom op
    inputs=[q_scaled_tensor, kt_tensor, mask_tensor],
    outputs=[reducemean_output_tensor],  # same output as original ReduceMean
    domain='custom'
)
```

After modification:
- Softmax only has MatMul (value projection) as consumer → MHA v2 triggers
- Plugin independently computes the mean attention weights (opaque to myelin)

## Expected Benefits

- **MHA v2 trigger**: Replaces scattered kernels (Q@K MatMul + Softmax kgen + @V MatMul) with single fused MHA kernel
- **Net saving**: ~0.15ms per attention instance (MHA saves ~0.85ms, plugin costs ~0.68ms for recomputation)
- The plugin must recompute Q@K internally because exposing intermediate tensors from the MHA chain would break it

## When to Apply

- A Softmax in an attention pattern has 2+ consumers
- One consumer leads to the value projection MatMul (attention output)  
- Another consumer leads to operations on the attention weights themselves (ReduceMean, output, etc.)
- If a plugin is not an option, an identity MatMul between the Softmax and the side branch can at least break a slow side-branch fusion; it does not restore MHA v2
- The attention dimensions are within MHA v2 limits (seq_length < 512 per head)
- Another attention of the same dimensions in the model already runs as MHA v2 with a single-consumer Softmax
