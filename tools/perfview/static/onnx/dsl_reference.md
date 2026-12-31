# Subgraph DSL Reference

The code tab is plain **Python** with a small graph-building vocabulary on
top. The script runs top to bottom on the server; every value you create is
an ONNX tensor NAME (a string) flowing into the next call, and the result is
assembled into a standalone ONNX model with best-effort shape inference.
`print()` output appears in the console panel; `exit()` is disabled.

## Inputs & outputs

```python
x = Input(fp32, [1, 3, 224, 224])          # auto-named x1, x2, ...
y = Input(fp16, [1, 8], name="tokens")     # explicit tensor name

Output(x)                                  # expose a tensor as a graph output
Output(x, fp32, [1, 64, 112, 112])         # with a declared dtype/shape
Output(x, name="logits")                   # rename it on the way out
```

- `Input(dtype, shape, name=None)` declares a graph input and **returns its
  tensor name** - assign it to a variable and pass it into layers.
- `Output(tensor, dtype="float32", shape=[], name=None)` declares an output;
  a model needs at least one.

## Dtypes

Shorthand constants (they are just strings):

| Shorthand | ONNX type |
|-----------|-----------|
| `fp32` / `fp16` / `fp64` | FLOAT / FLOAT16 / DOUBLE |
| `bf16` | BFLOAT16 |
| `fp8` | FLOAT8E4M3FN |
| `fp8e5m2` / `fp8e8m0` | FLOAT8E5M2 / FLOAT8E8M0 |
| `fp4` / `nvfp4` | FLOAT4E2M1 (4-bit float) |
| `i8` / `u8` / `i32` / `i64` | INT8 / UINT8 / INT32 / INT64 |
| `i4` / `u4` | INT4 / UINT4 (packed 4-bit) |
| `bool` | BOOL |

Full names work too (`"float8e4m3fnuz"`, `"float8e5m2fnuz"`, ...); 4-bit
tensors are packed two elements per byte in the built model.

## Constants & weights

```python
w = Tensor(fp32, [64, 3, 3, 3])                  # ones (zeros for i8/u8)
b = Tensor(fp32, [64], fill=0.1)                 # broadcast a number
w2 = Tensor(fp32, [64, 3, 3, 3], fill="backbone.conv1.weight")
axes = Tensor(i64, [1], fill=0)
```

- `Tensor(dtype, shape=[1], fill=None)` builds a constant initializer.
  `fill` can be a number, or **the name of an initializer in the source
  model** - its real values are copied in (and reshaped when the element
  count matches). Missing/invalid fills fall back to ones (zeros for
  `i8`/`u8`).
- Plain Python values passed directly as layer inputs become initializers
  automatically: a float turns into a `fp32` scalar, an int into `i64`, and
  lists/`np` arrays keep their shape (`np` is available: `Tensor` is not
  required for quick `np.array(...)` constants).
- `full(value, shape, dtype)` is a shortcut for a filled numpy array.

## Layers

**Every ONNX operator is a function with the operator's name.** Positional
arguments are the inputs, keyword arguments are the node attributes:

```python
c1 = Conv(x, w, b, kernel_shape=3, strides=2, pads=1)
r1 = Relu(c1)
m1 = MatMul(r1, w2)
s1 = Softmax(m1, axis=-1)
cc = Concat(r1, m1, axis=1)
```

- Conv family (`Conv`, `ConvTranspose`, `Conv1d`): scalar `kernel_shape` /
  `strides` / `dilations` / `pads` expand to the proper rank automatically
  (`pads=1` becomes `[1, 1, 1, 1]`), and missing ones get ONNX defaults.
  `Conv1d` uses 1-D conventions and lowers to `Conv`.
- Aliases: `BN` / `BatchNorm` = `BatchNormalization`, `ReLU` = `Relu`.
- Unknown or custom/plugin ops: `layer("MyPluginOp", x, some_attr=1)` builds
  a node with any op type.

### Special keyword arguments (consumed by the DSL, not ONNX attributes)

| Key | Meaning |
|-----|---------|
| `name="conv1"` | explicit node (layer) name; auto-generated otherwise |
| `outputs=3` | number of outputs - the call returns a LIST of names |
| `onames=["a", "b"]` | explicit output tensor names (implies the count) |

```python
p1, p2 = Split(x, axis=0, outputs=2)
q = TopK(scores, 5, onames=["topk_values", "topk_indices"])[0]
```

## Quantization (QDQ pseudo-ops)

```python
config_qdq_type(fp32, i8)        # dtypes of auto-generated scale / zero-point

a  = QDQ(x)                      # QuantizeLinear + DequantizeLinear pair
a2 = QDQ(x, 0.02, 0)             # explicit scale / zero point
qw = WQDQ(w, 64, axis=0)         # per-channel weight QDQ (64 = channel count)
q  = Q(x, 0.05)                  # a single QuantizeLinear
d  = DQ(q)                       # a single DequantizeLinear
```

Missing scale/zero-point default to 1 / 0 in the configured dtypes.
`WQDQ(w, dims, scale, zero_point, axis=0)` needs the channel count as its
second argument.

## Model configuration

```python
config_onnx(opset=17, producer_name="pytorch 2.0.1", ir_version=10)
```

Call it once (anywhere) to set the opset (int or list), producer name, doc
string and IR version of the generated model.

## Editor integration

- The code compiles live (Auto Compile) or on demand; compile errors show
  the Python traceback with the failing line.
- Every node and tensor remembers its source line: selecting code highlights
  the matching nodes in the preview and vice versa.
- `Tensor(..., fill="<initializer name>")` pulls REAL weights from the view's
  model, so a cloned subgraph profiles with authentic data.

## Complete example

```python
config_onnx(opset=17)

x = Input(fp32, [1, 3, 224, 224])
w = Tensor(fp32, [64, 3, 7, 7], fill="conv1.weight")

c = Conv(x, WQDQ(w, 64), kernel_shape=7, strides=2, pads=3, name="conv1")
b = BN(c, Tensor(fp32, [64], fill=1), Tensor(fp32, [64], fill=0),
       Tensor(fp32, [64], fill=0), Tensor(fp32, [64], fill=1))
r = Relu(b)
p = MaxPool(r, kernel_shape=3, strides=2, pads=1)

Output(p, fp32, [1, 64, 56, 56], name="feat")
```
