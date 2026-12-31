---
name: 2026_05_19_02_04_55_linear-subgraph-equivalent-replacement-discovery
time: 2026-05-19 02:04:55
description: When a long chain (5+ nodes) of purely linear ops (Reshape/Transpose/Concat/Split/MatMul/Conv/BN) spans multiple kernels with significant aggregate latency, the chain can be shortened. ~30-50% subgraph gain.
---


# Identifying and Replacing Large Linear Subgraphs with Shorter Equivalents

## Core Principle

Large subgraphs that can be equivalently replaced share two key properties:

1. **Long computation chain**: 5+ operators between a branch point and a convergence point, involving multiple linear operators.
2. **All operators are linear**: Every operator on the path is mathematically linear. Since the composition of linear operations is still linear, any long chain of linear operators can theoretically be represented by fewer equivalent operators.

## Linear Operator Categories

- **Data rearrangement**: Reshape, Transpose, Split, Concat, Gather, Slice, Unsqueeze, Squeeze
- **Linear transforms**: MatMul, Conv, BatchNormalization
- **Element-wise linear**: Mul(constant), Div(constant), Add(constant)

**Non-linear operators break the chain**: Softmax, ReLU, Sigmoid, Pow, Tanh, etc. The linear subgraph boundary stops at any non-linear operator.

## Why Linear Chains Can Be Shortened

- **Consecutive matrix multiplications merge**: Conv1x1(W1) → Conv1x1(W2) = Conv1x1(W2·W1)
- **Reshape/Transpose can swap with MatMul/Conv**: e.g., Reshape → Transpose → MatMul(W) ≡ Conv1x1(W.T) on the original layout
- **Concat → Linear → Split decomposes**: If the linear op has no cross-element dependency along the Concat axis, then f(concat(A,B,C)) = concat(f(A), f(B), f(C))
- **BN folds into Conv**: Eliminates standalone BN nodes
- **Element-wise scaling absorbs into Conv**: Mul(s) → Conv(W) = Conv(W*s)

## Discovery Method (Practical Workflow)

### Step 1: Graph Structure Analysis — Find Long Linear Chains First
Do NOT start from a single high-latency kernel. Instead, analyze the ONNX graph structure directly by walking the producer/consumer maps. Look for long connected chains (5+ nodes) where ALL operators are linear. These chains may span **multiple TensorRT kernels**, each individually appearing moderate or small in latency, but their **aggregate latency** is significant.

Key indicators of a replaceable subgraph:
- A long connected path where every node is a linear operator (no non-linear activation anywhere on the path)
- Data undergoes multiple layout transformations (Reshape, Transpose) interspersed with linear compute (MatMul, Conv)
- The input tensor shape and output tensor shape have the same total element count and similar semantic structure, suggesting the chain is "going around" to achieve something that could be done more directly
- Multiple branches converge (Concat) then diverge (Split/Slice/Gather) with only linear ops in between

### Step 2: Aggregate Latency Assessment with Profiling
After identifying candidate linear chains from graph structure, run TensorRT profiling and sum up the latencies of ALL kernels that correspond to nodes in the chain. A single kernel in the chain might only cost 0.1ms, but if the chain spans 3-4 kernels totaling 0.5-0.8ms, it is a high-value optimization target.

### Step 3: Identify "Detour" Patterns
Long linear chains often exist because data undergoes unnecessary transformations and then transforms back. The "go out and come back" pattern almost always has a shorter equivalent that operates directly on the original layout. Common detour signs:
- Tensor gets flattened/transposed to apply a MatMul, then reshaped/transposed back
- Multiple tensors are concatenated just to apply a shared operation, then split apart again
- A chain of Gather/Slice/Reshape achieves what a single Transpose or Reshape could do

### Step 4: Ask "What is the mathematical essence?"
The key question: "What mathematical operation does this entire chain perform on the data?"
- If the answer is "a linear transform on the channel dimension" → one Conv1x1 suffices
- If the answer is "just rearranging data" → one Reshape or Transpose suffices
- If the answer is "project then split" → per-branch projection suffices
- If the answer is "scale and shift" → fold into a preceding or following Conv/BN

### Step 5: Verify Equivalence
Compare original and simplified graph outputs with ONNX Runtime:
- cosine_similarity > 0.9999 confirms correctness
- max_abs_diff < 0.05 is normal for FP16 precision

## Common Replaceable Patterns

| Original Long Chain | Equivalent Short Form | Reason |
|---|---|---|
| Reshape→Transpose→MatMul(W)→Reshape→Transpose | Conv1x1(W.T) | MatMul on channel dim = Conv1x1 |
| Conv→BN→Conv1x1 | Single Conv (pre-fused weights) | Linear ops compose |
| Concat→Linear→Split | Per-branch independent Linear | No cross-element dependency on Concat axis |
| Multiple Gather/Slice→Concat | Single Transpose or Reshape | Rearrangement composition is a rearrangement |
| Mul(s)→Conv(W)→Add(b) | Conv(W*s, b) | Scaling absorbs into weights |

## Decision Criteria

A subgraph is worth attempting equivalent replacement when ALL of these hold:
1. All operators on the path are linear (no non-linear activation)
2. Path length ≥ 5 operators
3. The **aggregate latency** across all kernels covering the subgraph is significant (even if no single kernel is the top bottleneck)
4. The path's input and output can logically be connected by a shorter transformation
5. The "mathematical essence" of the chain is simpler than the chain itself