---
name: 2026_08_26_10_00_03_tiny-matmul-qdq-removal
time: 2026-08-26 10:00:03
description: FP8/INT8 Q/DQ pairs on very small matmuls where the quantize kernels (__myl_*MulMinMaxRounCast*) each cost as much as the adjacent GEMM - remove those Q/DQ pairs (keep them on large matmuls), ~1.7x on the small-matmul block and strictly better accuracy
---

# Tiny Matmuls: Remove Q/DQ Where the Casts Cost More Than the GEMM Saves

## What You See
- A model that already contains Q/DQ (this fix never ADDS quantization). Profiling: quantize kernels - tactic names like `__myl_MulMinMaxRounCast` (scale-clamp-round-cast) - sitting next to small `__myl_Fc`/GEMM kernels, each cast kernel costing about as much as the GEMM it wraps (measured: casts 0.0069/0.0052/0.0045 ms vs Fc 0.0075/0.0059 ms).
- Graph: `QuantizeLinear -> DequantizeLinear` on the inputs of MatMuls with tiny shapes (e.g. QK `[1,8,10,256] @ [1,8,256,10]`, AV `[1,8,10,10] @ [1,8,10,256]` - m=n=10).

Why it happens: the Q/DQ cast cost scales with tensor bytes (plus fixed launch overhead) while the low-precision GEMM saving scales with FLOPs. Below a break-even size the casts cost more than the GEMM saves - blanket quantization policies plant exactly these. Judge Q/DQ placement per matmul shape, never blanket-wise.

Worse than the cast cost alone: in the measured case the FP8 Q/DQ on the tiny attention PREVENTED the `mha_v2` fusion entirely (before: 12 separate kernels, no mha; after removal: 7 kernels including a fused `_gemm_mha_v2`). At sub-break-even shapes the Q/DQ can break the very fusion quantization was supposed to accelerate.

## Method
For each sub-break-even MatMul: rewire the `QuantizeLinear`'s input tensor directly into the MatMul, then remove the orphaned Q/DQ nodes and their scale initializers (only if unreferenced elsewhere - check the consumer map of `build_consumers_producers_and_initializer_maps`). Leave every LARGE matmul's Q/DQ untouched; this is surgical removal, not de-quantizing the model.

## Verification
Strictly MORE accurate than before (FP8/INT8 rounding removed on that path), so only latency needs proof - and end-to-end, since the win is in removed kernels. Re-profile and confirm the adjacent large matmuls still run their FP8/INT8 tactics.

## Performance (Thor, TRT 10.16 stronglyTyped, measured)
Suffix attention matmuls (m=n=10): 0.0190 ms -> 0.0110 ms (**1.73x**); at production scale 180 such sites (720 FP8 Q/DQ nodes removed, 3314 -> 2594) measured -1.8 ms on a ~62 ms model, with error reduced by ~2% of output std (strictly more accurate). Re-audit whenever shapes change - the break-even point moves with them.
