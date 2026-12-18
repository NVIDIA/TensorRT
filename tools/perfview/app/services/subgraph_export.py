# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import io
import json
import os
import re
import traceback
import zipfile
from collections import deque

import onnx

from app.services.model_io import load_model_with_inferred_shapes


# Maps ONNX op types to the short names used in generated subgraph filenames.
op_type_simplify_mapping = {
    "Abs": "abs",
    "Acos": "acos",
    "Acosh": "acosh",
    "Add": "add",
    "AffineGrid": "affinegrid",
    "And": "and",
    "ArgMax": "argmax",
    "ArgMin": "argmin",
    "Asin": "asin",
    "Asinh": "asinh",
    "Atan": "atan",
    "Atan2": "atan2",
    "Atanh": "atanh",
    "Attention": "attention",
    "AveragePool": "avgpool",
    "BatchNormalization": "bn",
    "Bernoulli": "bern",
    "BitShift": "bitshift",
    "BitwiseAnd": "bitand",
    "BitwiseNot": "bitnot",
    "BitwiseOr": "bitor",
    "BitwiseXor": "bitxor",
    "BlackmanWindow": "blkw",
    "Cast": "cast",
    "CastLike": "castl",
    "Ceil": "ceil",
    "Celu": "celu",
    "CenterCropPad": "ccpad",
    "Clip": "clip",
    "Col2Im": "col2im",
    "Compress": "compress",
    "Concat": "cat",
    "ConcatFromSequence": "cfs",
    "Constant": "const",
    "ConstantOfShape": "coshape",
    "Conv": "conv",
    "ConvInteger": "convint",
    "ConvTranspose": "deconv",
    "Cos": "cos",
    "Cosh": "cosh",
    "CumSum": "cumsum",
    "Deconv": "deconv",
    "DeformConv": "defconv",
    "Dense": "dense",
    "DepthToSpace": "depth2space",
    "DequantizeLinear": "dq",
    "Det": "det",
    "DFT": "dft",
    "Div": "div",
    "Dot": "dot",
    "Dropout": "dropout",
    "DynamicQuantizeLinear": "dynquant",
    "Einsum": "einsum",
    "Elu": "elu",
    "Equal": "equal",
    "Erf": "erf",
    "Exp": "exp",
    "Expand": "expand",
    "EyeLike": "eyelike",
    "Flatten": "flatten",
    "Floor": "floor",
    "Gather": "gather",
    "GatherElements": "gatherelements",
    "GatherND": "gathernd",
    "Gelu": "gelu",
    "Gemm": "gemm",
    "GlobalAveragePool": "gapool",
    "GlobalAveragePooling": "gapool",
    "GlobalAvgPool": "gapool",
    "GlobalLpPool": "glppool",
    "GlobalMaxPool": "gmpool",
    "Greater": "greater",
    "GreaterOrEqual": "greatereq",
    "GridSample": "gridsample",
    "GroupNormalization": "gn",
    "GRU": "gru",
    "GRUCell": "grucell",
    "HammingWindow": "hammingwindow",
    "HannWindow": "hannwindow",
    "Hardmax": "hardmax",
    "HardSigmoid": "hardsigmoid",
    "HardSwish": "hardswish",
    "Identity": "identity",
    "If": "if",
    "ImageDecoder": "imagedecoder",
    "Input": "input",
    "InstanceNormalization": "instancenorm",
    "IsInf": "isinf",
    "IsNaN": "isnan",
    "LayerNorm": "ln",
    "LayerNormalization": "ln",
    "LeakyRelu": "lkrelu",
    "Less": "less",
    "LessOrEqual": "lesseq",
    "Linear": "linear",
    "Log": "log",
    "LogSoftmax": "logsoftmax",
    "Loop": "loop",
    "LpNormalization": "lpnorm",
    "LpPool": "lppool",
    "LRN": "lrn",
    "LSTM": "lstm",
    "LSTMCell": "lstmcell",
    "MatMul": "matmul",
    "MatMulInteger": "matmulint",
    "Max": "max",
    "MaxPool": "maxpool",
    "MaxRoiPool": "maxroip",
    "MaxUnpool": "maxunpool",
    "Mean": "mean",
    "MeanVarianceNormalization": "meanvarnorm",
    "MelWeightMatrix": "melwmat",
    "Min": "min",
    "Mish": "mish",
    "Mod": "mod",
    "Mul": "mul",
    "Multinomial": "multinomial",
    "MultiScaleDeformableAttention": "msda",
    "Neg": "neg",
    "NegativeLogLikelihoodLoss": "nllloss",
    "NonMaxSuppression": "nms",
    "NonZero": "nonzero",
    "Not": "not",
    "OneHot": "onehot",
    "Optional": "optional",
    "OptionalGetElement": "optgetel",
    "OptionalHasElement": "opthasel",
    "Or": "or",
    "Output": "output",
    "Pad": "pad",
    "Pow": "pow",
    "PRelu": "prelu",
    "QLinearConv": "qlinconv",
    "QLinearMatMul": "qlinmatmul",
    "QuantizeLinear": "q",
    "RandomNormal": "randn",
    "RandomNormalLike": "randnl",
    "RandomUniform": "randu",
    "RandomUniformLike": "randul",
    "Range": "range",
    "Reciprocal": "reciprocal",
    "ReduceL1": "redl1",
    "ReduceL2": "redl2",
    "ReduceLogSum": "redlogsum",
    "ReduceLogSumExp": "redlogsumexp",
    "ReduceMax": "redmax",
    "ReduceMean": "redmean",
    "ReduceMin": "redmin",
    "ReduceProd": "redprod",
    "ReduceSum": "redsum",
    "ReduceSumSquare": "redsumsq",
    "RegexFullMatch": "regexfm",
    "Relu": "relu",
    "Reshape": "reshape",
    "Resize": "resize",
    "ReverseSequence": "reverseseq",
    "RMSNormalization": "rmsnorm",
    "RNN": "rnn",
    "RoiAlign": "roialign",
    "RotaryEmbedding": "rotaryemb",
    "Round": "round",
    "Scan": "scan",
    "Scatter": "scatter",
    "ScatterElements": "scatelt",
    "ScatterND": "scatnd",
    "Selu": "selu",
    "SequenceAt": "seqat",
    "SequenceConstruct": "seqconstr",
    "SequenceEmpty": "seqempty",
    "SequenceErase": "seqer",
    "SequenceInsert": "seqins",
    "SequenceLength": "seqlen",
    "SequenceMap": "seqmap",
    "Shape": "shape",
    "Shrink": "shrink",
    "Sigmoid": "sigmoid",
    "Sign": "sign",
    "SiLU": "silu",
    "Sin": "sin",
    "Sinh": "sinh",
    "Size": "size",
    "Slice": "slice",
    "Softmax": "softmax",
    "SoftmaxCrossEntropyLoss": "smceloss",
    "Softplus": "softplus",
    "Softsign": "softsign",
    "SpaceToDepth": "spacetodepth",
    "Split": "split",
    "SplitToSequence": "splittoseq",
    "Sqrt": "sqrt",
    "Squeeze": "squeeze",
    "STFT": "stft",
    "StringConcat": "strconcat",
    "StringNormalizer": "strnorm",
    "StringSplit": "strsplit",
    "Sub": "sub",
    "Sum": "sum",
    "Tan": "tan",
    "Tanh": "tanh",
    "TfIdfVectorizer": "tfidfvec",
    "ThresholdedRelu": "threlu",
    "Tile": "tile",
    "TopK": "topk",
    "Transpose": "trans",
    "Trilu": "trilu",
    "Unique": "unique",
    "Unsqueeze": "unsquz",
    "Upsample": "upsmp",
    "Where": "where",
    "Xor": "xor",
}

class _GraphIndex:
    """Model-invariant lookup tables shared by every per-layer extraction."""

    def __init__(self, model: onnx.ModelProto):
        """Build the lookup tables from a model.

        Args:
            model: The onnx.ModelProto to index. Node ids are 1-based graph
                positions. Populates initializer names, Constant-output to
                node-id mapping, node-id to node mapping, network outputs,
                tensor value-info mapping (value_info + inputs + outputs),
                per-tensor producer/consumer node ids, and the set of node
                ids reachable from the graph inputs (node_input_dependent).
        """
        self.initializer_mapping = set(item.name for item in model.graph.initializer)
        self.constant_output_to_nodeid_mapping = {node.output[0]: node_id + 1 for node_id, node in enumerate(model.graph.node) if node.op_type == "Constant"}
        self.node_id_mapping = {node_id + 1: node for node_id, node in enumerate(model.graph.node)}
        self.network_outputs = {item.name: item for item in model.graph.output}

        self.tensor_info_mapping = {item.name: item for item in model.graph.value_info}
        for inp in model.graph.input:
            self.tensor_info_mapping[inp.name] = inp
        for out in model.graph.output:
            self.tensor_info_mapping[out.name] = out

        self.tensor_producer = {}
        self.tensor_consumers = {}
        for node_id, node in self.node_id_mapping.items():
            for a in node.input:
                self.tensor_consumers.setdefault(a, []).append(node_id)
            for a in node.output:
                self.tensor_producer[a] = node_id

        # Nodes reachable from the graph inputs (everything else is weight-only).
        self.node_input_dependent = set()
        fifo = deque()
        for v in model.graph.input:
            fifo.extend(self.tensor_consumers.get(v.name, []))
        while fifo:
            n = fifo.popleft()
            if n in self.node_input_dependent:
                continue
            self.node_input_dependent.add(n)
            for a in self.node_id_mapping[n].output:
                fifo.extend(self.tensor_consumers.get(a, []))


def extract_layer_as_subgraph(model_name, model, selected_node_ids, index: _GraphIndex = None):
    """Build a standalone ONNX model containing only the selected nodes (1-based ids).

    Referenced initializers and Constant producers are pulled in (Constants
    are converted to initializers) and dangling tensors become the subgraph's
    inputs/outputs.

    Args:
        model_name: Base name; the subgraph's graph is named
            "<model_name>_subgraph".
        model: Source onnx.ModelProto.
        selected_node_ids: Iterable of 1-based node ids (graph positions) to
            keep.
        index: Optional precomputed _GraphIndex for model; built on the fly
            when None.

    Returns:
        A new onnx.ModelProto containing the selected nodes, their referenced
        initializers (including converted Constants), matching value_info,
        and inputs/outputs for the dangling tensors (original model
        inputs/outputs are kept when they remain dangling; ir_version and
        producer fields are copied from the source model).
    """
    if index is None:
        index = _GraphIndex(model)
    selected_node_ids = set(selected_node_ids)

    reference_initializers = set()
    reference_constant_node_id = set()
    reference_constant_inp = set()
    for node_id in selected_node_ids:
        for inp in index.node_id_mapping[node_id].input:
            if inp in index.initializer_mapping:
                reference_initializers.add(inp)
            elif inp in index.constant_output_to_nodeid_mapping:
                reference_constant_node_id.add(index.constant_output_to_nodeid_mapping[inp])
                reference_constant_inp.add(inp)

    all_nodes = [node for i, node in enumerate(model.graph.node)
                 if (i + 1) in selected_node_ids or (i + 1) in reference_constant_node_id]
    all_initializers = [item for item in model.graph.initializer if item.name in reference_initializers]

    input_to_node = {}
    output_to_node = {}
    for node in all_nodes:
        if node.op_type == "Constant":
            continue

        for inp in node.input:
            if inp != "":
                input_to_node[inp] = node

        for out in node.output:
            output_to_node[out] = node

    undefined_inputs = []
    undefined_outputs = []
    for inp in input_to_node:
        if inp not in output_to_node and inp not in reference_initializers and inp not in reference_constant_inp:
            undefined_inputs.append(inp)

    for out in output_to_node:
        if out in input_to_node and out in index.network_outputs or out not in input_to_node:
            undefined_outputs.append(out)

    # Keep model inputs/outputs that stayed dangling; the rest of the dangling
    # tensors become new graph inputs/outputs below (order preserved).
    undefined_input_set = set(undefined_inputs)
    undefined_output_set = set(undefined_outputs)
    all_inputs = [item for item in model.graph.input if item.name in undefined_input_set]
    all_outputs = [item for item in model.graph.output if item.name in undefined_output_set]
    kept_names = set(item.name for item in all_inputs)
    undefined_inputs = [name for name in undefined_inputs if name not in kept_names]
    kept_names = set(item.name for item in all_outputs)
    undefined_outputs = [name for name in undefined_outputs if name not in kept_names]

    for inp in undefined_inputs:
        if inp in index.tensor_info_mapping:
            info = index.tensor_info_mapping[inp]
            all_inputs.append(onnx.ValueInfoProto(name=inp, type=info.type))
        else:
            all_inputs.append(onnx.ValueInfoProto(name=inp))

    for out in undefined_outputs:
        if out in index.tensor_info_mapping:
            info = index.tensor_info_mapping[out]
            all_outputs.append(onnx.ValueInfoProto(name=out, type=info.type))
        else:
            all_outputs.append(onnx.ValueInfoProto(name=out))

    tensors_set = set()
    for node in all_nodes:
        tensors_set.update(node.input)
        tensors_set.update(node.output)

    for init in all_initializers:
        tensors_set.add(init.name)

    all_value_info = [item for item in model.graph.value_info if item.name in tensors_set]

    # Constant nodes become initializers (appended in reverse node order, as before).
    for node in reversed(all_nodes):
        if node.op_type == "Constant":
            val = onnx.TensorProto()
            val.CopyFrom(node.attribute[0].t)
            val.name = node.output[0]
            all_initializers.append(val)
    all_nodes = [node for node in all_nodes if node.op_type != "Constant"]

    return onnx.helper.make_model(
        graph=onnx.helper.make_graph(
            name=f"{model_name}_subgraph",
            nodes=all_nodes,
            initializer=all_initializers,
            inputs=all_inputs,
            outputs=all_outputs,
            value_info=all_value_info
        ),
        ir_version=model.ir_version,
        # Keep the source opsets (and local functions): without them
        # make_model declares the installed onnx's latest opset, under which
        # attribute-style ops of older opsets (Squeeze/ReduceMean axes, Split
        # split, ...) are invalid, and custom domains lose their import.
        opset_imports=model.opset_import,
        functions=model.functions,
        producer_name=model.producer_name,
        producer_version=model.producer_version,
        domain=model.domain,
        model_version=model.model_version,
        doc_string=model.doc_string
    )

def extract_layers_as_subgraph_from_layerinfo(model_name, model_file, layer_info, automatic_complete_subgraph = True):
    """Yield (subgraph_model, layer_meta) for each engine layer in a layer-info JSON file.

    Layers are mapped back to ONNX nodes via the "[ONNX Layer: name]" tags in
    their Metadata; with automatic_complete_subgraph the node selection is
    expanded into a self-contained partition first. Layers that are not
    dicts, have empty Metadata, or match no ONNX node are skipped.

    Args:
        model_name: Base name passed to extract_layer_as_subgraph.
        model_file: Path of the .onnx model file (loaded with file-to-file
            shape inference).
        layer_info: Path of the layerinfo JSON file with a "Layers" list.
        automatic_complete_subgraph: When True (default), expand each layer's
            node selection via automatic_complete.

    Returns:
        Generator of (onnx.ModelProto subgraph, layer dict from the
        layerinfo file) tuples, one per mappable layer.
    """
    onnx_name_parser = re.compile(r"\[ONNX Layer: ([^\]]+)\]")
    # file-to-file inference: the in-memory variant triples peak memory
    model = load_model_with_inferred_shapes(model_file)

    with open(layer_info, "r") as f:
        layerinfo = json.load(f)["Layers"]

    node_name_mapping = {node.name: node_id + 1 for node_id, node in enumerate(model.graph.node)}
    # All model-wide lookups are computed once and reused for every layer.
    index = _GraphIndex(model)

    for layer in layerinfo:
        if not isinstance(layer, dict):
            continue

        Metadata = layer.get("Metadata", "")
        if Metadata == "":
            continue

        onnx_names = onnx_name_parser.findall(Metadata)
        node_ids = [node_name_mapping[onnx_name] for onnx_name in onnx_names if onnx_name in node_name_mapping]
        if len(node_ids) == 0:
            continue

        if automatic_complete_subgraph:
            node_ids = automatic_complete(model, node_ids, index)

        yield extract_layer_as_subgraph(model_name, model, node_ids, index), layer

# Node roles used by automatic_complete.
_PREDECESSOR = 1
_SUCCESSOR = 2
_CONSTANT = 4


def automatic_complete(model: onnx.ModelProto, selected_node_ids: list[int], index: _GraphIndex = None):
    """Expand a node selection into a self-contained partition.

    A node is kept when it is a predecessor of the selection and either also a
    successor (i.e. inside the dataflow between selected nodes) or weight-only.

    Args:
        model: Source onnx.ModelProto.
        selected_node_ids: List of 1-based node ids forming the seed
            selection.
        index: Optional precomputed _GraphIndex for model; built on the fly
            when None.

    Returns:
        Sorted list of 1-based node ids of the completed partition.
    """
    if index is None:
        index = _GraphIndex(model)

    nodes_inst = set(selected_node_ids)

    # Downstream closure of the selection.
    successors = set()
    fifo = deque(nodes_inst)
    while fifo:
        n = fifo.popleft()
        if n in successors:
            continue
        successors.add(n)
        for a in index.node_id_mapping[n].output:
            fifo.extend(index.tensor_consumers.get(a, []))

    # Upstream closure; traversal stops at input-dependent producers unless the
    # current node is itself downstream of the selection.
    node_st = {n: _SUCCESSOR for n in successors}
    predecessors = set()
    fifo = deque(nodes_inst)
    while fifo:
        n = fifo.popleft()
        if n in predecessors:
            continue
        predecessors.add(n)
        node_st[n] = node_st.get(n, 0) | _PREDECESSOR
        if n not in index.node_input_dependent:
            node_st[n] |= _CONSTANT

        for a in index.node_id_mapping[n].input:
            nn = index.tensor_producer.get(a)
            if nn is None:
                continue
            if not (node_st.get(n, 0) & _SUCCESSOR) and nn in index.node_input_dependent:
                continue
            if nn not in predecessors:
                fifo.append(nn)

    partition_nodes = [
        node_id for node_id in range(1, len(model.graph.node) + 1)
        if (node_st.get(node_id, 0) & _PREDECESSOR)
        and (node_st.get(node_id, 0) & (_SUCCESSOR | _CONSTANT))
    ]
    return partition_nodes

def simplify_op_type(op_type):
    """Short lowercase name for an ONNX op type, used in generated file names.

    Args:
        op_type: ONNX op type string (e.g. "Conv", "Transpose").

    Returns:
        The mapped short name from op_type_simplify_mapping (e.g. "conv",
        "trans"), or op_type.lower() when unmapped.
    """
    if op_type in op_type_simplify_mapping:
        return op_type_simplify_mapping[op_type]
    return op_type.lower()

def extract_all_subgraphs(prefix_name, onnx_file, layer_info_file, output_zip_path, automatic_complete_subgraph = True):
    """Export every engine layer's subgraph into a zip archive.

    The archive contains one .onnx per layer (named
    "<prefix>_<index>_<node count>_<op types>.onnx", op types capped at 11
    distinct short names) under a "<prefix_name>_subgraphs/" folder, plus a
    metadata.json listing each layer's meta with its FileName and NodeTypes.
    On failure the partial archive is removed.

    Args:
        prefix_name: Base name for the archive folder and subgraph names.
        onnx_file: Path of the source .onnx model file.
        layer_info_file: Path of the layerinfo JSON file; when missing the
            export is skipped.
        output_zip_path: Destination path of the (uncompressed) zip archive.
        automatic_complete_subgraph: When True (default), expand each layer's
            node selection into a self-contained partition.

    Returns:
        True on success, False when the layer-info file is missing or any
        exception occurred (the partial archive is deleted in that case).
    """
    if not os.path.exists(layer_info_file):
        print(f"Layer info file {layer_info_file} not found, Skipping...")
        return False

    try:
        prefix_folder = f"{prefix_name}_subgraphs"
        with zipfile.ZipFile(output_zip_path, 'w', compression=zipfile.ZIP_STORED) as zipf:
            inner_index = 0
            layer_metas = []
            for subgraph, layer_meta in extract_layers_as_subgraph_from_layerinfo(prefix_name, onnx_file, layer_info_file, automatic_complete_subgraph):
                subgraph.graph.name = f"{prefix_name}_{inner_index:05d}"

                node_optype_names = [simplify_op_type(node.op_type) for node in subgraph.graph.node if node.op_type != "Constant"]
                # Cap at 11 distinct op types, keeping first-appearance order so
                # generated filenames are deterministic across runs.
                node_optype_sets = set(list(dict.fromkeys(node_optype_names))[:11])

                optype_names = []
                for optype in node_optype_names:
                    if optype in node_optype_sets:
                        node_optype_sets.remove(optype)
                        optype_names.append(optype)

                optype_names = ",".join(optype_names)
                num_nodes = len(subgraph.graph.node)
                file_name = f"{subgraph.graph.name}_{num_nodes}_{optype_names}.onnx"
                layer_meta["FileName"] = file_name
                layer_meta["NodeTypes"] = node_optype_names
                layer_metas.append(layer_meta)

                bio = io.BytesIO()
                onnx.save(subgraph, bio)
                zipf.writestr(f"{prefix_folder}/{file_name}", bio.getvalue())
                inner_index += 1
        
            zipf.writestr(f"{prefix_folder}/metadata.json", json.dumps(layer_metas, indent=4))
    except Exception as e:
        traceback.print_exception(e)
        # Never leave a partial archive behind.
        if os.path.exists(output_zip_path):
            os.remove(output_zip_path)
        return False
    return True

def main():
    """CLI entry: extract all subgraphs of an ONNX model into a zip archive.

    Parses onnx/layerinfo positional arguments plus optional --prefix
    (default: the ONNX file's basename) and --output (default:
    "<onnx basename>.zip" next to the input), then runs
    extract_all_subgraphs.

    Returns:
        None.
    """
    import argparse

    parser = argparse.ArgumentParser("Generate subgraphs based on layerinfo")
    parser.add_argument("onnx", type=str, help="Input ONNX file.")
    parser.add_argument("layerinfo", type=str, help="Input layerinfo file.")
    parser.add_argument("--prefix", type=str, help="Prefix name")
    parser.add_argument("--output", type=str, help="Output path")
    args = parser.parse_args()

    if args.prefix is None:
        args.prefix = os.path.splitext(os.path.basename(args.onnx))[0]

    if args.output is None:
        args.output = os.path.join(os.path.dirname(os.path.abspath(args.onnx)), os.path.splitext(os.path.basename(args.onnx))[0] + ".zip")

    extract_all_subgraphs(args.prefix, args.onnx, args.layerinfo, args.output)
    print("Done.")

if __name__ == "__main__":
    main()