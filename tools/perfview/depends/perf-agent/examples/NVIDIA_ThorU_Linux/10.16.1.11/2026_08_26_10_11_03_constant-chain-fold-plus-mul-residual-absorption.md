---
name: 2026_08_26_10_11_03_constant-chain-fold-plus-mul-residual-absorption
time: 2026-08-26 10:11:03
description: When constant-only chain (Gather/Gemm/Tanh) feeds Mul→MatMul→Add(residual), fold chain + absorb Mul and residual into weight. ~25% model gain.
---

# Constant-Chain Folding plus Mul/Residual Absorption into the MatMul Weight

## Problem Pattern

A subgraph where:
1. A chain of nodes (e.g., `Gather → Gemm → Tanh`) has ALL inputs tracing back to initializers/constants with no dependency on graph inputs.
2. The chain's output is used as a broadcast constant in `Mul(graph_input, const_vector)`.
3. The `Mul` feeds into `MatMul(_, W)` with a square weight matrix.
4. The `MatMul` output is added back to the original input via residual `Add(matmul_out, graph_input)`.

```
const_chain... → const_vector[D]
input[B,S,D] × const_vector[D] → scaled[B,S,D]
scaled[B,S,D] @ W[D,D] → projected[B,S,D]
projected + input → output[B,S,D]
```

TensorRT does NOT constant-fold Gather/Gemm/Tanh chains at build time — they run as real kernels every inference. `2026_08_26_10_00_04_constant-gemm-offline-folding` covers the folding itself in depth; this example adds the absorption of the Mul and the residual Add.

## Solution (3 steps)

### Step 1: Fold constant chain offline
Evaluate the constant-only subgraph with numpy (or ONNX Runtime) and replace it with a single initializer tensor.

### Step 2: Absorb Mul into MatMul weight
`Mul(input, c) → MatMul(_, W)` is algebraically equivalent to `MatMul(input, diag(c) @ W)`.
New weight: `W_new[i,j] = c[i] * W[i,j]`

### Step 3: Absorb residual Add into weight
`MatMul(input, W_new) + input` = `MatMul(input, W_new + I)`.
Final weight: `W_final = W_new + I` (identity matrix added).

## Result
- 6 nodes → 1 node (single MatMul)
- 5 kernels → 1 kernel
- ~25% latency improvement
- Cosine similarity > 0.99999 (FP16 rounding only)

## Key Insight
The combination of constant folding + algebraic absorption can collapse an entire gating mechanism (constant-conditioned element-wise scaling + linear projection + residual) into a single GEMM kernel with modified weights.
