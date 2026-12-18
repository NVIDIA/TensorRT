---
name: 2026_08_26_10_00_04_constant-gemm-offline-folding
time: 2026-08-26 10:00:04
description: Gemm/MatMul whose inputs all trace back to Constant/initializer (no path from any graph input) - TensorRT does NOT constant-fold these at build time, they run as real kernels every inference; fold them offline with numpy, measured 54.9x on the folded chain
---

# Fold Constant-Fed GEMMs Offline - TensorRT Will NOT Do It at Build Time

## What You See
- Graph: `Gemm`/`MatMul` nodes whose inputs all trace back to `Constant` nodes / initializers - walk back with the producer map of `build_consumers_producers_and_initializer_maps`; if no path reaches a graph input, the node's output is a compile-time constant. Typical source: fixed conditioning chains (timestep embedding -> MLP -> per-layer dense) exported with a fixed schedule.
- Profiling: many small GEMV/GEMM kernels (here 36x `[1,1024] x [1024,1024]` `dense/MatMul` kernels, ~0.038 ms each) whose inputs never depend on the model input. At production scale this was 370 constant GEMMs re-reading 116 MB of weights per inference for nothing (-2.5 ms of the ~60 ms model).

**Do not assume TensorRT folds these at build time. It does not** - verified on TRT 10.16: `Constant x initializer` Gemm/MatMul goes into the engine as a real kernel and runs on every single inference. (An agent analyzing this exact graph predicted "TRT will constant-fold all 36 MatMuls in the build phase" - the measured profile shows all 36 running.)

## Method
1. Mark every node reachable from the graph inputs (BFS over its consumer map). Every unmarked node is compile-time-known.
2. Evaluate each foldable Gemm/MatMul with numpy using **fp32 accumulation and a single fp16 round** (`(a.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)`) so the folded value matches what the runtime GEMM would have produced - any other convention injects an accuracy drift.
3. Replace the node output with an initializer; remove the node and its now-unconsumed constant feeders. Never remove Q/DQ nodes in this sweep.
4. Keep folding transitively: if the fold makes a downstream elementwise chain all-constant (e.g. 36 sequential `Mul`s by constant vectors), collapse it too (`V = v1*v2*...*v36`, one `Mul` remains).
5. **Re-run the reachability scan after every bake/fold** - folding one stage typically turns the next stage all-constant. Measured pipeline: baking a fixed `timesteps` input alone was only 1.05x (it merely CREATED 40 constant-fed dense GEMMs downstream); folding those GEMMs is where the 54.9x landed.
6. A graph input that only feeds such a chain (e.g. `timesteps [10] -> Sin/Cos -> MLP`) is often a constant in disguise: **ask the user** whether its values are fixed in deployment; if yes, bake them as constants, drop the input, and fold the chain. This changes the model interface - it needs explicit user confirmation.

## Verification
The fold is numerically identical to the runtime computation by construction (same numerics convention); validate with onnxruntime - expect max diff of at most 1 ULP of the fp16 mantissa (accumulation order is the only difference; any two GEMM implementations differ by this one bit). Larger diffs = wrong accumulation/rounding convention.

## Performance (Thor, TRT 10.16 stronglyTyped, measured)
36 constant GEMVs + modulation chain: 0.295 ms -> 0.0054 ms (**54.9x** on the chain; ~0.3 ms of pure waste per inference at production scale 18 layers x 2 norms x 10 steps, plus fewer launches under CUDA graph). Note: merely precomputing the chain INPUTS while leaving the constant GEMMs in the graph measured only 1.05x - constants left in the graph still execute; the win is in REMOVING the nodes.
