/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Shared constants of the ONNX graph viewer.
const meta_data_file = "/static/onnx-metadata.json";
const node_color_formater = {
    Conv: {fill: "rgb(51, 85, 136)"},
    Relu: {fill: "rgb(112, 41, 33)"},
    Slice: {fill: "rgb(129, 93, 35)"},
    Resize: {fill: "rgb(133, 39, 76)"},
    Add: {fill: "rgb(36, 122, 126)"},
    Cast: {fill: "rgb(138, 35, 140)"},
    Concat: {fill: "rgb(98, 113, 37)"},
    Sigmoid: {fill: "rgb(112, 41, 33)"},
    Softmax: {fill: "rgb(112, 41, 33)"},
    BatchNormalization: {fill: "rgb(51, 85, 68)"},
    LayerNormalization: {fill: "rgb(51, 85, 68)"},
    Gather: {fill: "rgb(51, 85, 68)"},
    MaxPool: {fill: "rgb(51, 85, 68)"},
    GlobalAveragePool: {fill: "rgb(51, 85, 68)"},
    Transpose: {fill: "rgb(51, 85, 68)"},
    ConvTranspose: {fill: "rgb(51, 85, 136)"},
    Gemm: {fill: "rgb(51, 85, 68)"},
    MatMul: {fill: "rgb(112, 41, 33)"},
    Flatten: {fill: "rgb(108, 79, 71)"},
    Reshape: {fill: "rgb(108, 79, 71)"},
};

const onnxdtype_to_string = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    8: "string",
    9: "bool",
    10: "float16",
    11: "double",
    12: "uint32",
    13: "uint64",
    14: "complex64",
    15: "complex128",
    16: "bfloat16",
    17: "float8e4m3fn",
    18: "float8e4m3fnuz",
    19: "float8e5m2",
    20: "float8e5m2fnuz",
    21: "uint4",
    22: "int4",
    23: "float4e2m1",
    24: "float8e8m0"
};

const known_keywords = new Set(["Output", "Input", "Abs", "Acos", "Acosh", "Add", "AffineGrid", "And", "ArgMax", "ArgMin", "Asin", "Asinh", "Atan", "Atan2", "Atanh", "Attention", "AveragePool", "AvgPool", "BN", "BatchNorm", "BatchNormalization", "Bernoulli", "BitShift", "BitwiseAnd", "BitwiseNot", "BitwiseOr", "BitwiseXor", "BlackmanWindow", "Cast", "CastLike", "Ceil", "Celu", "CenterCropPad", "Clip", "Col2Im", "Compress", "Concat", "ConcatFromSequence", "Constant", "ConstantOfShape", "Conv", "ConvInteger", "ConvTranspose", "Cos", "Cosh", "CumSum", "DFT", "DQ", "Deconv", "DeformConv", "Dense", "DepthToSpace", "DequantizeLinear", "Det", "Div", "Dropout", "DynamicQuantizeLinear", "Einsum", "Elu", "Equal", "Erf", "Exp", "Expand", "EyeLike", "Flatten", "Floor", "GRU", "GRUCell", "Gather", "GatherElements", "GatherND", "Gelu", "Gemm", "GlobalAveragePool", "GlobalAveragePooling", "GlobalAvgPool", "GlobalLpPool", "GlobalMaxPool", "Greater", "GreaterOrEqual", "GridSample", "GroupNormalization", "HammingWindow", "HannWindow", "HardSigmoid", "HardSwish", "Hardmax", "Identity", "If", "ImageDecoder", "InstanceNormalization", "IsInf", "IsNaN", "LRN", "LSTM", "LSTMCell", "LayerNorm", "LayerNormalization", "LeakyRelu", "Less", "LessOrEqual", "Linear", "Log", "LogSoftmax", "Loop", "LpNormalization", "LpPool", "MatMul", "MatMulInteger", "Matmul", "Max", "MaxPool", "MaxRoiPool", "MaxUnpool", "Mean", "MeanVarianceNormalization", "MelWeightMatrix", "Min", "Mish", "Mod", "Mul", "Multinomial", "Neg", "NegativeLogLikelihoodLoss", "NonMaxSuppression", "NonZero", "Not", "OneHot", "Optional", "OptionalGetElement", "OptionalHasElement", "Or", "PRelu", "Pad", "Pow", "Q", "QDQ", "QLinearConv", "QLinearMatMul", "QuantizeLinear", "RMSNormalization", "RNN", "RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike", "Range", "Reciprocal", "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceMax", "ReduceMean", "ReduceMin", "ReduceProd", "ReduceSum", "ReduceSumSquare", "RegexFullMatch", "Relu", "Reshape", "Resize", "ReverseSequence", "RoiAlign", "RotaryEmbedding", "Round", "STFT", "Scan", "Scatter", "ScatterElements", "ScatterND", "Selu", "SequenceAt", "SequenceConstruct", "SequenceEmpty", "SequenceErase", "SequenceInsert", "SequenceLength", "SequenceMap", "Shape", "Shrink", "SiLU", "Sigmoid", "Sign", "Sin", "Sinh", "Size", "Slice", "Softmax", "SoftmaxCrossEntropyLoss", "Softplus", "Softsign", "SpaceToDepth", "Split", "SplitToSequence", "Sqrt", "Squeeze", "StringConcat", "StringNormalizer", "StringSplit", "Sub", "Sum", "Tan", "Tanh", "TfIdfVectorizer", "ThresholdedRelu", "Tile", "TopK", "Transpose", "Trilu", "Unique", "Unsqueeze", "Upsample", "WQDQ", "Where", "Xor", "Conv1d", "TRT_FP8QuantizeLinear", "TRT_FP8DequantizeLinear"]);

/**
 * Detect the user's operating system from the browser user-agent string.
 * @returns {string} One of "Windows", "MacOS", "Android", "iOS", "Linux" or "Unknown".
 */
function getOS() {
  const userAgent = navigator.userAgent.toLowerCase();

  if (userAgent.includes('windows nt')) {
    return 'Windows';
  } else if (userAgent.includes('mac os')) {
    return 'MacOS';
  } else if (userAgent.includes('android')) {
    return 'Android';
  } else if (userAgent.includes('iphone') || userAgent.includes('ipad')) {
    return 'iOS';
  } else if (userAgent.includes('linux')) {
    return 'Linux';
  } else {
    return 'Unknown';
  }
}

export { meta_data_file, node_color_formater, onnxdtype_to_string, known_keywords, getOS };
