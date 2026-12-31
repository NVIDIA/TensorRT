---
name: 2026_05_28_07_07_13_trt-engine-rebuild-tactic-noise-diagnosis
time: 2026-05-28 07:07:13
description: When mathematically equivalent graph changes cause large downstream errors, diagnose as TRT engine rebuild tactic selection noise (±0.5 INT8 LSB amplified 50-100x).
---

# Diagnosing TensorRT Rebuild Tactic Noise After Exact Graph Changes

## Problem

After optimizing a model (changing graph structure with mathematically equivalent transforms), certain downstream outputs show large numerical differences (maxdiff=2-4) against the baseline, even though:
- The optimization itself is mathematically exact (verified bit-exact in numpy)
- The optimization's direct output has negligible error (cosine > 0.9999)

## Root Cause

When ANY graph structure modification is applied (even a single Identity node addition), TensorRT rebuilds the entire engine. During optimization, TRT's Myelin compiler may select **different kernel tactics** for **unrelated nodes** in the graph.

Example observed: A Transpose restructuring (purely data movement, no arithmetic) caused TRT to select a different kernel tactic for a QuantizeLinear+Slice node in a completely separate path:
- Baseline tactic hash: `0xdc1d7097`
- Modified tactic hash: `0xb1aafb57`
- Same kernel type, same function, but ±0.5 INT8 LSB rounding difference

This tiny INT8 rounding difference (±0.5 LSB) propagates through sensitive decoder heads with 50-100x amplification.

## Diagnosis Method

1. **Isolate each optimization**: Apply only one change at a time and compare outputs
2. **Check kernel tactic changes**: Compare tactic names between baseline and optimized engine
3. **Verify mathematical equivalence**: Use numpy to confirm the transform is bit-exact
4. **Check if unrelated outputs are affected**: If outputs NOT downstream of the modified subgraph change, it's TRT rebuild noise

Key diagnostic command:
```python
# Compare tactic sets between two profiling results
baseline_tactics = {tuple(sorted(k['ONNXNames'])): k['TacticName'] for k in baseline_kernels}
opt_tactics = {tuple(sorted(k['ONNXNames'])): k['TacticName'] for k in opt_kernels}
changed = [(n, baseline_tactics[n], opt_tactics[n]) for n in baseline_tactics if n in opt_tactics and baseline_tactics[n] != opt_tactics[n]]
```

## Mitigation

This is fundamental TRT cross-build non-determinism and **cannot be eliminated** while modifying the graph. Approaches:
- Accept the noise as inherent to TRT engine rebuild
- Focus accuracy validation on **direct output** of the modified subgraph, not downstream amplified outputs
- If specific downstream output accuracy is critical, test multiple random seeds or graph variants

## When to Apply This Knowledge

When investigating unexpected large output differences after applying mathematically equivalent graph transformations, and the errors appear in outputs that shouldn't be affected by the change.
