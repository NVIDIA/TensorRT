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

import onnx
import json
import os
import argparse
import subprocess
import numpy as np
import traceback

# layout.js lives at the app package root, one level above services/.
LAYOUTING_JS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "layout.js")

# Heap ceiling for the node layout process; large graphs need a lot of memory.
NODE_MAX_OLD_SPACE_SIZE_MB = int(os.getenv("PERFVIEW_LAYOUT_MAX_MEMORY_MB", "40960"))

def _decode_initializer(init: onnx.TensorProto):
    """Decode a tensor once; returns (array or None, error string or None).

    Args:
        init: Initializer TensorProto to decode.

    Returns:
        Tuple (array, error): the numpy array and None on success; (None, None)
        for externally stored data; (None, message) when decoding fails.
    """
    if init.data_location == onnx.TensorProto.DataLocation.EXTERNAL:
        return None, None
    try:
        return onnx.numpy_helper.to_array(init), None
    except Exception as e:
        traceback.print_exception(e)
        return None, str(e)


def _data_view_from_array(result, num_elements_kept: int = 128):
    """Turn a decoded array into a truncated flat list of value strings.

    Args:
        result: Decoded numpy array, or None when decoding was not possible.
        num_elements_kept: Maximum number of leading (flattened) elements kept.

    Returns:
        List of up to num_elements_kept values as strings; [] for None or
        empty arrays.
    """
    if result is not None and result.size > 0:
        flat = result.reshape(-1)[:num_elements_kept]
        try:
            return flat.astype(np.str_).tolist()
        except (TypeError, ValueError):
            # Exotic dtypes (float8_e4m3fn, bfloat16, ... from ml_dtypes)
            # reject the numpy str cast - stringify element by element.
            return [str(value) for value in flat.tolist()]
    return []


def _metrics_from_array(result):
    """Compute summary statistics of a decoded tensor array.

    Args:
        result: Decoded numpy array, or None when decoding was not possible.

    Returns:
        Dict with formatted string values for "min", "max", "mean", "var" and
        "sparsity" (percentage of zeros), or None for None/scalar arrays.
    """
    if result is None or result.size <= 1:
        return None
    try:
        arr = result.reshape(-1)
        min_val = float(arr.min())
        max_val = float(arr.max())
        mean = arr.astype(np.float64).mean().item()
        var = arr.astype(np.float64).var().item()
        sparsity = (arr == 0).sum().item() / len(arr) * 100
    except (TypeError, ValueError):
        # Non-numeric tensors (STRING) or dtypes numpy cannot reduce/format.
        return None
    return {"min": f"{min_val:.5f}", "max": f"{max_val:.5f}", "mean": f"{mean:.5f}", "var": f"{var:.5f}", "sparsity": f"{sparsity:.1f} %"}


def _initializer_entry(init: onnx.TensorProto):
    """data_view + metrics from a single decode (weights can be GBs).

    Args:
        init: Initializer TensorProto to describe.

    Returns:
        Dict with keys name, shape, dtype, data_view (truncated value strings)
        and metrics; on decode failure data_view is [] and metrics is
        {"error": message}.
    """
    array, error = _decode_initializer(init)
    if error is not None:
        return dict(
            name=init.name, shape=list(init.dims), dtype=dtype2str(init.data_type),
            data_view=[], metrics={"error": error},
        )
    return dict(
        name=init.name, shape=list(init.dims), dtype=dtype2str(init.data_type),
        data_view=_data_view_from_array(array),
        metrics=_metrics_from_array(array),
    )


def extract_initializer_data_view(init: onnx.TensorProto, num_elements_kept: int = 128):
    """Return the first num_elements_kept values of an initializer as strings ([] for external/undecodable data).

    Args:
        init: Initializer TensorProto to decode.
        num_elements_kept: Maximum number of leading (flattened) elements kept.

    Returns:
        List of up to num_elements_kept values as strings; [] when the data is
        external or cannot be decoded.
    """
    array, _ = _decode_initializer(init)
    return _data_view_from_array(array, num_elements_kept)


def attr2val(attr:onnx.AttributeProto):
    """Convert an ONNX attribute into a {value, dtype, name} dict (tensor attributes keep a truncated data view).

    Args:
        attr: AttributeProto to convert; supported types are FLOAT, STRING,
            INT, FLOATS, INTS and TENSOR.

    Returns:
        Dict with keys value, dtype and name (plus shape for tensor
        attributes); a STRING attribute that is not UTF-8 text gets the value
        "<binary, N bytes>"; unsupported types yield value "unknow" with the
        raw type number in dtype.
    """
    if attr.type == onnx.AttributeProto.FLOAT:
        return dict(value=attr.f, dtype="float", name=attr.name)
    elif attr.type == onnx.AttributeProto.STRING:
        try:
            value = attr.s.decode("utf-8")
        except UnicodeDecodeError:
            # Binary payloads (a TensorRT plugin's serialized "data", an
            # EPContext engine blob) are not text: show their size instead of
            # failing the whole graph dump.
            value = f"<binary, {len(attr.s)} bytes>"
        return dict(value=value, dtype="string", name=attr.name)
    elif attr.type == onnx.AttributeProto.INT:
        return dict(value=attr.i, dtype="int", name=attr.name)
    elif attr.type == onnx.AttributeProto.FLOATS:
        return dict(value=list(attr.floats), dtype="float_array", name=attr.name)
    elif attr.type == onnx.AttributeProto.INTS:
        return dict(value=list(attr.ints), dtype="int_array", name=attr.name)
    elif attr.type == onnx.AttributeProto.TENSOR:
        return dict(value=extract_initializer_data_view(attr.t), dtype="tensor_" + dtype2str(attr.t.data_type), shape=list(attr.t.dims), name=attr.name)
    return dict(value="unknow", dtype="unknow " + str(attr.type), name=attr.name)

def shape2list(shape):
    """Convert ONNX shape dims to a list of ints, using the dim_param string for symbolic dims.

    Args:
        shape: Iterable of TensorShapeProto.Dimension entries.

    Returns:
        List mixing ints (dim_value) and strings (dim_param for symbolic dims).
    """
    return [dim.dim_param if dim.dim_param != "" else dim.dim_value for dim in shape]

def dtype2str(dtype):
    """Map an onnx.TensorProto data type enum to a numpy-style dtype name.

    Args:
        dtype: onnx.TensorProto data type enum value.

    Returns:
        Dtype name string such as "float32" or "int8"; unmapped enums yield
        "unknow_type_<enum>".
    """
    if dtype == onnx.TensorProto.FLOAT:
        return "float32"
    elif dtype == onnx.TensorProto.FLOAT16:
        return "float16"
    elif dtype == onnx.TensorProto.BOOL:
        return "bool"
    elif dtype == onnx.TensorProto.INT8:
        return "int8"
    elif dtype == onnx.TensorProto.INT16:
        return "int16"
    elif dtype == onnx.TensorProto.INT32:
        return "int32"
    elif dtype == onnx.TensorProto.DOUBLE:
        return "float64"
    elif dtype == onnx.TensorProto.FLOAT8E4M3FN:
        return "float8e4m3fn"
    elif dtype == onnx.TensorProto.FLOAT8E4M3FNUZ:
        return "float8e4m3fnuz"
    elif dtype == onnx.TensorProto.FLOAT8E5M2:
        return "float8e5m2"
    elif dtype == onnx.TensorProto.FLOAT8E5M2FNUZ:
        return "float8e5m2fnuz"
    elif dtype == onnx.TensorProto.FLOAT8E8M0:
        return "float8e8m0"
    elif dtype == onnx.TensorProto.FLOAT4E2M1:
        return "float4e2m1"
    elif dtype == onnx.TensorProto.INT4:
        return "int4"
    elif dtype == onnx.TensorProto.UINT4:
        return "uint4"
    elif dtype == onnx.TensorProto.STRING:
        return "string"
    elif dtype == onnx.TensorProto.BFLOAT16:
        return "bfloat16"
    elif dtype == onnx.TensorProto.UINT32:
        return "uint32"
    elif dtype == onnx.TensorProto.UINT16:
        return "uint16"
    elif dtype == onnx.TensorProto.UINT8:
        return "uint8"
    elif dtype == onnx.TensorProto.UINT64:
        return "uint64"
    elif dtype == onnx.TensorProto.INT64:
        return "int64"
    return "unknow_type_" + str(dtype)

def parse_extra_functions(metadata_props):
    """Split "extra:" metadata props into PerfView function specs.

    Returns (remaining_props, functions) where functions is a list of
    {function_name, parameters} dicts parsed from the JSON prop values.

    Args:
        metadata_props: Iterable of StringStringEntryProto metadata entries.

    Returns:
        Tuple (filtered_props, functions): the entries whose keys do not start
        with "extra:", and the parsed {function_name, parameters} dicts
        (entries with unparsable JSON are logged and dropped).
    """
    functions = []
    filtered_props = []
    for item in metadata_props:
        if item.key is not None and item.key.startswith("extra:"):
            name = item.key[6:]
            try:
                functions.append(dict(function_name=name, parameters=json.loads(item.value)))
            except Exception as e:
                traceback.print_exception(e)
                print(f"Failed to parse the function: {name}, {item.value}. error: {e}")
        else:
            filtered_props.append(item)
    return filtered_props, functions

def dump_onnx(proto:onnx.ModelProto):
    """Dump an ONNX model into the graph JSON dict consumed by the frontend.

    Node/input/output entries carry 1-based "idd" ids (inputs and outputs are
    numbered after the nodes). Constant nodes are folded into the initializer
    list instead of appearing as nodes.

    Args:
        proto: ONNX model to dump.

    Returns:
        Dict with keys node, initializer, tensor_info, input, output, metadata
        and extra_functions, in the shapes consumed by the frontend.
    """
    graph_nodes = []
    addition_inits = []
    for inode, node in enumerate(proto.graph.node):
        if node.op_type == "Constant":
            if len(node.attribute) > 0 and len(node.output) > 0:
                data = node.attribute[0]
                data.t.name = node.output[0]
                addition_inits.append(data.t)
                continue

        graph_nodes.append(dict(
            name=node.name,
            idd=inode + 1,
            input=list(node.input),
            output=list(node.output),
            optype=node.op_type,
            domain=node.domain,
            attrs=[attr2val(attr) for attr in node.attribute]
        ))

    props, functions = parse_extra_functions(proto.metadata_props)
    return dict(
        node = graph_nodes,
        initializer = [
            _initializer_entry(init) for init in list(proto.graph.initializer) + addition_inits
        ],
        tensor_info = [
            dict(
                name=info.name,
                dtype=dtype2str(info.type.tensor_type.elem_type),
                shape=shape2list(info.type.tensor_type.shape.dim)
            ) for info in proto.graph.value_info
        ],
        input = [
            dict(name=inp.name, shape=shape2list(inp.type.tensor_type.shape.dim), dtype=dtype2str(inp.type.tensor_type.elem_type), idd=len(proto.graph.node) + i + 1) for i, inp in enumerate(proto.graph.input)
        ],
        output = [
            dict(name=oup.name, shape=shape2list(oup.type.tensor_type.shape.dim), dtype=dtype2str(oup.type.tensor_type.elem_type), idd=len(proto.graph.node) + len(proto.graph.input) + i + 1) for i, oup in enumerate(proto.graph.output)
        ],
        metadata = dict(
            doc_string = proto.doc_string,
            domain = proto.domain,
            metadata_props = {item.key: item.value for item in props},
            model_version = proto.model_version,
            producer_name = proto.producer_name,
            producer_version = proto.producer_version
        ),
        onnx_config = dict(
            opset_imports = [dict(domain=imp.domain, version=imp.version) for imp in proto.opset_import],
            ir_version = proto.ir_version,
            producer_name = proto.producer_name,
        ),
        extra_functions = functions
    )

def preprocess(proto:onnx.ModelProto):
    """Inline subgraphs of graph-typed attributes into the main graph, modifying proto in place.

    Args:
        proto: ONNX model whose graph-typed node attributes are inlined: their
            nodes, inputs, outputs, initializers and value_info are appended
            to the main graph and the "g" attribute fields are cleared.

    Returns:
        None.
    """
    new_nodes = []
    for node in proto.graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH and attr.HasField("g"):
                new_nodes.extend(attr.g.node)
                proto.graph.input.extend(attr.g.input)
                proto.graph.output.extend(attr.g.output)
                proto.graph.initializer.extend(attr.g.initializer)
                proto.graph.value_info.extend(attr.g.value_info)
                attr.ClearField("g")

    proto.graph.node.extend(new_nodes)

def write_graph_json(onnx_proto, graph_file, additions={}, caching_file=None):
    """Serialize the graph JSON (graph dump + additions) to graph_file.

    Returns True when a cached layout was embedded (no layout run needed).

    The model proto is preprocessed in place (subgraphs inlined) before dumping.

    Args:
        onnx_proto: ONNX model to dump.
        graph_file: Path the graph JSON is written to.
        additions: Extra key/value pairs merged into the graph dict.
        caching_file: Optional path of a cached layout JSON; when readable, it
            is embedded as graph["layout"].

    Returns:
        True when a cached layout was embedded, False when a layout run is
        still needed.
    """
    preprocess(onnx_proto)
    graph = dump_onnx(onnx_proto)
    graph.update(additions)

    layout_done = False
    if caching_file is not None:
        try:
            if os.path.exists(caching_file):
                with open(caching_file, "r") as f:
                    graph["layout"] = json.load(f)
                    layout_done = True
                    print(f"Loaded layout from caching file: {caching_file}")
        except Exception as e:
            print(f"Failed to load caching file: {caching_file}, {e}")

    # Write compact JSON: this file is served as-is to the browser on every
    # view open (a large graph is tens of MB; indent=4 inflates it several-fold
    # over the un-gzipped static mount), and matches layout.js's compact rewrite.
    with open(graph_file, "w") as f:
        json.dump(graph, f, separators=(",", ":"))

    return layout_done


def run_graph_layout(graph_file, caching_file=None):
    """Run the node layout process over an already-written graph JSON.

    Raises on failure with the tail of the layout process output.

    Args:
        graph_file: Path of the graph JSON that layout.js reads and updates.
        caching_file: Optional path layout.js writes the layout cache to.

    Returns:
        None.

    Raises:
        RuntimeError: when the node layout process exits with a non-zero code.
    """
    args = [graph_file]
    if caching_file is not None:
        args.append(caching_file)

    # Hard cap: view creation runs this inside the request threadpool (40
    # slots per worker) - a wedged node process would pin a slot forever and,
    # accumulated over days, starve every later create request. run() kills
    # the child on timeout before raising.
    result = subprocess.run(
        ["node", f"--max-old-space-size={NODE_MAX_OLD_SPACE_SIZE_MB}", LAYOUTING_JS_PATH] + args,
        capture_output=True, text=True, timeout=300)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="")
    if result.returncode != 0:
        error_tail = (result.stderr or result.stdout or "").strip().split("\n")[-5:]
        raise RuntimeError(f"layout process exited with code {result.returncode}: " + " | ".join(error_tail))

    print(f"Graph.json has saved in {graph_file}")


def onnx_layout_generate(onnx_proto, graph_file=None, additions={}, caching_file=None):
    """Serialize the graph JSON and compute the layout via node.

    Convenience wrapper over write_graph_json + run_graph_layout; prefer the
    split calls in server code so the model proto can be released before the
    (potentially long) layout run.

    Args:
        onnx_proto: ONNX model to dump and lay out.
        graph_file: Path the graph JSON is written to.
        additions: Extra key/value pairs merged into the graph dict.
        caching_file: Optional layout cache path (read if present, otherwise
            written by the layout run).

    Returns:
        True in all successful cases (whether the cache was used or the layout
        process ran).

    Raises:
        RuntimeError: from run_graph_layout when the layout process fails.
    """
    if write_graph_json(onnx_proto, graph_file, additions, caching_file):
        return True
    run_graph_layout(graph_file, caching_file)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Generate ONNX layout json.")
    parser.add_argument("file", type=str, help="Which onnx file are need to generate.")
    args = parser.parse_args()
    onnx_layout_generate(onnx.load(args.file), f"{args.file}.json")
