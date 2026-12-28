#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#

import copy
from collections import OrderedDict
from typing import List, Union, Dict, Any, Optional, Sequence

import numpy as np
import onnx
import onnx.numpy_helper
from onnx_graphsurgeon.importers.base_importer import BaseImporter
from onnx_graphsurgeon.ir.function import Function
from onnx_graphsurgeon.ir.graph import Graph
from onnx_graphsurgeon.ir.node import Node
from onnx_graphsurgeon.ir.tensor import (
    Constant,
    SparseValues,
    LazyValues,
    Tensor,
    Variable,
)
from onnx_graphsurgeon.logger import G_LOGGER, LogMode
from onnx_graphsurgeon.util import misc

# Maps values from the AttributeType enum to their string representations, e.g., {1: "FLOAT"}
ATTR_TYPE_MAPPING = {v: k for k, v in onnx.AttributeProto.AttributeType.items()}

# Maps an ONNX attribute to the corresponding Python property
ONNX_PYTHON_ATTR_MAPPING = {
    "FLOAT": "f",
    "INT": "i",
    "STRING": "s",
    "TENSOR": "t",
    "GRAPH": "g",
    "FLOATS": "floats",
    "INTS": "ints",
    "STRINGS": "strings",
}


def decode_onnx_string(raw: bytes, attr_name: str) -> str:
    try:
        return raw.decode()
    except UnicodeDecodeError:
        G_LOGGER.critical(
            f"Attribute: {attr_name} is not valid UTF-8 ({raw[:16]!r})."
        )


def get_onnx_tensor_shape(
    onnx_tensor: Union[onnx.ValueInfoProto, onnx.TensorProto, onnx.SparseTensorProto],
) -> Optional[Sequence[Union[int, str, None]]]:
    if isinstance(onnx_tensor, (onnx.TensorProto, onnx.SparseTensorProto)):
        return onnx_tensor.dims

    value_type = onnx_tensor.type
    type_field = value_type.WhichOneof("value")
    if type_field not in ("tensor_type", "sparse_tensor_type"):
        return None

    tensor_type = getattr(value_type, type_field)
    if not tensor_type.HasField("shape"):
        return None

    shape = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_param"):
            shape.append(dim.dim_param)
        elif dim.HasField("dim_value"):
            shape.append(dim.dim_value)
        else:
            shape.append(None)
    return shape


def get_dtype_name(onnx_type):
    return {val: key for key, val in onnx.TensorProto.DataType.items()}.get(
        onnx_type, f"UNKNOWN ({onnx_type})"
    )


def get_itemsize(dtype):
    np_dtype = get_numpy_type(dtype)
    if np_dtype is not None:
        return np.dtype(np_dtype).itemsize

    if dtype == onnx.TensorProto.BFLOAT16:
        return 2

    if dtype in [
        onnx.TensorProto.FLOAT8E4M3FN,
        onnx.TensorProto.FLOAT8E4M3FNUZ,
        onnx.TensorProto.FLOAT8E5M2,
        onnx.TensorProto.FLOAT8E5M2FNUZ,
    ]:
        return 1
    if dtype in [
        onnx.TensorProto.FLOAT4E2M1
    ]:
        return 0.5
    G_LOGGER.critical(f"Unsupported type: {get_dtype_name(dtype)}")


def get_numpy_type(onnx_type):
    if not isinstance(onnx_type, int):
        # Already a NumPy type
        return onnx_type

    numpy_unsupported_types = [
        onnx.TensorProto.BFLOAT16,
        onnx.TensorProto.FLOAT8E4M3FN,
        onnx.TensorProto.FLOAT8E4M3FNUZ,
        onnx.TensorProto.FLOAT8E5M2,
        onnx.TensorProto.FLOAT8E5M2FNUZ,
        onnx.TensorProto.FLOAT4E2M1
    ]

    # TENSOR_TYPE_TO_NP_TYPE maps types unsupported by NumPy to random other types.
    # This obviously breaks things, so we need to treat this as a special case.
    if (
        onnx_type not in numpy_unsupported_types
        and onnx_type in onnx.helper.get_all_tensor_dtypes()
    ):
        return onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
    return None


# ONNX types that wrap other types. GraphSurgeon cannot describe them fully with a dtype and shape,
# so the importer keeps the original type to export it again unchanged.
NESTED_ONNX_TYPES = ("sequence_type", "map_type", "optional_type")


def get_innermost_tensor_type(type_proto: onnx.TypeProto):
    """
    Walks down sequence, map and optional types to the tensor type they contain.

    Returns:
        Optional[onnx.TypeProto.Tensor]: The innermost (sparse) tensor type, or None if there is none, e.g. for opaque types.
    """
    while True:
        type_field = type_proto.WhichOneof("value")
        if type_field == "sequence_type":
            type_proto = type_proto.sequence_type.elem_type
        elif type_field == "optional_type":
            type_proto = type_proto.optional_type.elem_type
        elif type_field == "map_type":
            type_proto = type_proto.map_type.value_type
        elif type_field in ("tensor_type", "sparse_tensor_type"):
            return getattr(type_proto, type_field)
        else:
            return None


def get_onnx_tensor_dtype(
    onnx_tensor: Union[onnx.ValueInfoProto, onnx.TensorProto],
) -> Union[np.dtype, "onnx.TensorProto.DataType"]:
    if isinstance(onnx_tensor, onnx.TensorProto):
        onnx_dtype = onnx_tensor.data_type
    elif isinstance(onnx_tensor, onnx.SparseTensorProto):
        onnx_dtype = onnx_tensor.values.data_type
    else:
        if onnx_tensor.type.HasField("tensor_type"):
            onnx_dtype = onnx_tensor.type.tensor_type.elem_type
        elif onnx_tensor.type.WhichOneof("value") in NESTED_ONNX_TYPES:
            # Report the data type of the innermost tensor, e.g. FLOAT for sequence(map(int64, tensor(float))).
            elem_type = get_innermost_tensor_type(onnx_tensor.type)
            onnx_dtype = (
                elem_type.elem_type
                if elem_type is not None
                else onnx.TensorProto.UNDEFINED
            )
        elif onnx_tensor.type.HasField("sparse_tensor_type"):
            onnx_dtype = onnx_tensor.type.sparse_tensor_type.elem_type
        else:
            onnx_dtype = onnx_tensor.type.opaque_type

    dtype = get_numpy_type(onnx_dtype)
    if dtype is not None:
        return dtype

    G_LOGGER.warning(
        f"Could not convert: {get_dtype_name(onnx_dtype)} to a corresponding NumPy type. "
        f"The original ONNX type will be preserved. ",
        mode=LogMode.ONCE,
    )
    return onnx_dtype


def get_onnx_tensor_type(
    onnx_tensor: Union[onnx.ValueInfoProto, onnx.TensorProto],
) -> str:
    if isinstance(onnx_tensor, onnx.TensorProto):
        onnx_type = "tensor_type"
    else:
        if onnx_tensor.type.HasField("tensor_type"):
            onnx_type = "tensor_type"
        elif onnx_tensor.type.HasField("sequence_type"):
            onnx_type = "sequence_type"
        elif onnx_tensor.type.HasField("map_type"):
            onnx_type = "map_type"
        elif onnx_tensor.type.HasField("optional_type"):
            onnx_type = "optional_type"
        elif onnx_tensor.type.HasField("opaque_type"):
            onnx_type = "opaque_type"
        elif onnx_tensor.type.HasField("sparse_tensor_type"):
            onnx_type = "sparse_tensor_type"
        else:
            onnx_type = None

    return onnx_type


def get_onnx_tensor_type(
    onnx_tensor: Union[onnx.ValueInfoProto, onnx.TensorProto],
) -> str:
    if isinstance(onnx_tensor, onnx.TensorProto):
        onnx_type = "tensor_type"
    else:
        if onnx_tensor.type.HasField("tensor_type"):
            onnx_type = "tensor_type"
        elif onnx_tensor.type.HasField("sequence_type"):
            onnx_type = "sequence_type"
        elif onnx_tensor.type.HasField("map_type"):
            onnx_type = "map_type"
        elif onnx_tensor.type.HasField("optional_type"):
            onnx_type = "optional_type"
        elif onnx_tensor.type.HasField("opaque_type"):
            onnx_type = "opaque_type"
        elif onnx_tensor.type.HasField("sparse_tensor_type"):
            onnx_type = "sparse_tensor_type"
        else:
            onnx_type = None

    return onnx_type


class OnnxImporter(BaseImporter):
    @staticmethod
    def get_opset(model_or_func: Union[onnx.ModelProto, onnx.FunctionProto]):
        class_name = (
            "Function" if isinstance(model_or_func, onnx.FunctionProto) else "Model"
        )
        try:
            for importer in OnnxImporter.get_import_domains(model_or_func):
                if importer.domain == "" or importer.domain == "ai.onnx":
                    return importer.version
            G_LOGGER.warning(
                f"{class_name} does not contain ONNX domain opset information! Using default opset."
            )
            return None
        except:
            G_LOGGER.warning(
                f"{class_name} does not contain opset information! Using default opset."
            )
            return None

    @staticmethod
    def get_import_domains(model_or_func: Union[onnx.ModelProto, onnx.FunctionProto]):
        return model_or_func.opset_import

    @staticmethod
    def import_tensor(
        onnx_tensor: Union[
            onnx.ValueInfoProto, onnx.TensorProto, onnx.SparseTensorProto
        ],
    ) -> Tensor:
        if isinstance(onnx_tensor, onnx.SparseTensorProto):
            return Constant(
                name=onnx_tensor.values.name,
                values=SparseValues(onnx_tensor),
                data_location=onnx_tensor.values.data_location,
            )
        elif isinstance(onnx_tensor, onnx.TensorProto):
            data_location = (
                int(onnx_tensor.data_location)
                if onnx_tensor.HasField("data_location")
                else None
            )
            return Constant(
                name=onnx_tensor.name,
                values=LazyValues(onnx_tensor),
                data_location=data_location,
            )
        else:
            # A ValueInfoProto inside a subgraph might not have shape & type specified.
            tensor = Variable(onnx_tensor.name)
            if onnx_tensor.type.ByteSize() > 0:
                tensor.dtype = get_onnx_tensor_dtype(onnx_tensor)
                tensor.shape = get_onnx_tensor_shape(onnx_tensor)
                tensor.type = get_onnx_tensor_type(onnx_tensor)
                if tensor.type in NESTED_ONNX_TYPES:
                    tensor._set_onnx_type(onnx_tensor.type)
            return tensor

    @staticmethod
    def import_attributes(
        onnx_attributes: List[onnx.AttributeProto],
        tensor_map: "OrderedDict[str, Tensor]",
        subgraph_tensor_map: "OrderedDict[str, Tensor]",
        opset: int,
        import_domains: onnx.OperatorSetIdProto,
    ) -> "OrderedDict[str, Any]":
        attr_dict = OrderedDict()
        for attr in onnx_attributes:

            def process_attr(attr_str: str):
                if attr.ref_attr_name:
                    attr_type = misc.convert_from_onnx_attr_type(attr.type)
                    return Node.AttributeRef(attr.ref_attr_name, attr_type)
                processed = getattr(attr, ONNX_PYTHON_ATTR_MAPPING[attr_str])
                if attr_str == "STRING":
                    processed = decode_onnx_string(processed, attr.name)
                elif attr_str == "TENSOR":
                    processed = OnnxImporter.import_tensor(processed)
                elif attr_str == "GRAPH":
                    processed = OnnxImporter.import_graph(
                        processed,
                        misc.combine_dicts(tensor_map, subgraph_tensor_map),
                        opset=opset,
                        import_domains=import_domains,
                    )
                elif attr_str == "FLOATS" or attr_str == "INTS":
                    processed = list(processed)
                elif attr_str == "STRINGS":
                    processed = [decode_onnx_string(p, attr.name) for p in processed]
                return processed

            if attr.type in ATTR_TYPE_MAPPING:
                attr_str = ATTR_TYPE_MAPPING[attr.type]
                if attr_str in ONNX_PYTHON_ATTR_MAPPING:
                    attr_dict[attr.name] = process_attr(attr_str)
                else:
                    G_LOGGER.warning(
                        "Attribute of type {:} is currently unsupported. Skipping attribute.".format(
                            attr_str
                        )
                    )
            else:
                G_LOGGER.warning(
                    "Attribute type: {:} was not recognized. Was the graph generated with a newer IR version than the installed `onnx` package? Skipping attribute.".format(
                        attr.type
                    )
                )
        return attr_dict

    @staticmethod
    def import_node(
        onnx_node: onnx.NodeProto,
        tensor_map: "OrderedDict[str, Tensor]",
        subgraph_tensor_map: "OrderedDict[str, Tensor]",
        opset,
        import_domains: onnx.OperatorSetIdProto,
    ) -> Node:
        # Optional inputs/outputs are represented by empty tensors. All other tensors should already have been populated during shape inference.
        def get_tensor(name: str, check_outer_graph=True):
            # Prioritize the subgraph even if check_outer_graph is set
            if name in subgraph_tensor_map:
                return subgraph_tensor_map[name]

            if check_outer_graph and name in tensor_map:
                return tensor_map[name]

            if not name:
                # Empty tensors are not tracked by the graph, as these represent optional inputs/outputs that have been omitted.
                G_LOGGER.verbose("Generating empty tensor")
                return Variable.empty()

            G_LOGGER.verbose(
                "Tensor: {:} was not generated during shape inference, or shape inference was not run on this model. Creating a new Tensor.".format(
                    name
                )
            )
            subgraph_tensor_map[name] = Variable(name)
            return subgraph_tensor_map[name]

        # Retrieve Tensors for node inputs/outputs. Only empty tensors should need to be newly added.
        def retrieve_node_inputs() -> List[Tensor]:
            inputs = []  # List[Tensor]
            for input_name in onnx_node.input:
                inputs.append(get_tensor(input_name))
            return inputs

        def retrieve_node_outputs() -> List[Tensor]:
            outputs = []  # List[Tensor]
            for output_name in onnx_node.output:
                # Node outputs cannot come from the outer graph, they must be created within the inner graph.
                outputs.append(get_tensor(output_name, check_outer_graph=False))
            return outputs

        attributes = OnnxImporter.import_attributes(
            onnx_node.attribute, tensor_map, subgraph_tensor_map, opset, import_domains
        )

        return Node(
            op=onnx_node.op_type,
            name=onnx_node.name,
            attrs=attributes,
            inputs=retrieve_node_inputs(),
            outputs=retrieve_node_outputs(),
            domain=onnx_node.domain if onnx_node.HasField("domain") else None,
            overload=getattr(onnx_node, "overload", "") or None,
        )

    @staticmethod
    def import_function(
        onnx_function: onnx.FunctionProto,
        model_opset: int = None,
        model_import_domains: onnx.OperatorSetIdProto = None,
    ) -> Function:
        opset = OnnxImporter.get_opset(onnx_function) or model_opset
        import_domains = (
            OnnxImporter.get_import_domains(onnx_function) or model_import_domains
        )
        subgraph_tensor_map = OrderedDict()  # Tensors in this function

        def make_tensor(name: str) -> Tensor:
            if name not in subgraph_tensor_map:
                subgraph_tensor_map[name] = Variable(name)
            return subgraph_tensor_map[name]

        function_inputs = [make_tensor(inp) for inp in onnx_function.input]
        function_outputs = [make_tensor(out) for out in onnx_function.output]
        nodes = [
            OnnxImporter.import_node(
                onnx_node, dict(), subgraph_tensor_map, opset, import_domains
            )
            for onnx_node in onnx_function.node
        ]

        attributes = dict()
        if onnx_function.attribute:
            attributes = {attr_name: None for attr_name in onnx_function.attribute}
        if onnx_function.attribute_proto:
            attrs_with_default_value = OnnxImporter.import_attributes(
                onnx_function.attribute_proto,
                dict(),
                subgraph_tensor_map,
                opset,
                import_domains,
            )
            attributes.update(attrs_with_default_value)

        return Function(
            onnx_function.name,
            onnx_function.domain,
            nodes=nodes,
            inputs=function_inputs,
            outputs=function_outputs,
            doc_string=onnx_function.doc_string,
            opset=opset,
            import_domains=import_domains,
            attrs=attributes,
            overload=getattr(onnx_function, "overload", ""),
        )

    @staticmethod
    def import_graph(
        onnx_graph: onnx.GraphProto,
        tensor_map: "OrderedDict[str, Tensor]" = None,
        opset=None,
        import_domains: onnx.OperatorSetIdProto = None,
        producer_name: str = None,
        producer_version: str = None,
        model_doc_string: str = None,
        functions: List[Function] = None,
        ir_version: int = None,
    ) -> Graph:
        """
        Imports a Graph from an ONNX Graph.

        Args:
            onnx_graph (onnx.GraphProto): The ONNX graph to import.

            tensor_map (OrderedDict[str, Tensor]): A mapping of tensor names to Tensors. This is generally only useful for subgraph import.
            opset (int): The ONNX opset to use for this graph.
            producer_name (str): The name of the tool used to generate the model. Defaults to "".
            producer_version (str): The version of the generating tool. Defaults to "".
            model_doc_string (str): The doc_string of the model that this graph belongs to. Defaults to "".
            functions (List[Function]): The list of custom functions which are available to use in the model.
            ir_version (int): The IR version of the ONNX model.
        """
        functions = misc.default_value(functions, [])
        tensor_map = copy.copy(
            misc.default_value(tensor_map, OrderedDict())
        )  # Outer graph tensors, read-only
        subgraph_tensor_map = OrderedDict()  # Tensors in this subgraph

        # Retrieves a Tensor from subgraph_tensor_map or the outer graph (tensor_map) if present, otherwise imports the tensor
        # If overwrite=True, this function will overwrite previously imported tensors
        # if the new tensor has more information available.
        def get_tensor(
            onnx_tensor: Union[
                onnx.ValueInfoProto, onnx.TensorProto, onnx.SparseTensorProto
            ],
            overwrite=False,
            check_outer_graph=True,
        ) -> Tensor:
            if isinstance(onnx_tensor, onnx.SparseTensorProto):
                name = onnx_tensor.values.name
            else:
                name = onnx_tensor.name
            # Prioritize the subgraph even if check_outer_graph is set
            if name in subgraph_tensor_map:
                if overwrite:
                    tensor = OnnxImporter.import_tensor(onnx_tensor)
                    if isinstance(subgraph_tensor_map[name], Variable):
                        subgraph_tensor_map[name].dtype = (
                            subgraph_tensor_map[name].dtype or tensor.dtype
                        )
                        subgraph_tensor_map[name].shape = (
                            subgraph_tensor_map[name].shape or tensor.shape
                        )
                return subgraph_tensor_map[name]

            if check_outer_graph and name in tensor_map:
                return tensor_map[name]

            subgraph_tensor_map[name] = OnnxImporter.import_tensor(onnx_tensor)
            return subgraph_tensor_map[name]

        # Import initializers contents into Constants.
        G_LOGGER.verbose("Importing initializers")
        for initializer in onnx_graph.initializer:
            get_tensor(initializer)
        for initializer in onnx_graph.sparse_initializer:
            get_tensor(initializer)

        # Import all tensors whose shapes are known. Tensors may be repeated, and some of these
        # duplicates may not include shape/dtype information, so overwrite is set to True
        # so that we can capture all the information available about the tensor
        G_LOGGER.verbose("Importing tensors with known shapes")
        for tensor in onnx_graph.value_info:
            get_tensor(tensor, overwrite=True)

        # Import graph inputs and outputs. Initializers are not considered to be inputs.
        # Graph inputs and outputs can never come from the outer graph!
        initializer_names = set(
            [tensor.name for tensor in onnx_graph.initializer]
            + [tensor.values.name for tensor in onnx_graph.sparse_initializer]
        )
        G_LOGGER.verbose("Importing graph inputs")
        graph_inputs = []  # List[Tensor]
        for inp in onnx_graph.input:
            if inp.name not in initializer_names:
                tensor = get_tensor(inp, check_outer_graph=False)
                graph_inputs.append(tensor)

        G_LOGGER.verbose("Importing graph outputs")
        graph_outputs = []  # List[Tensor]
        for out in onnx_graph.output:
            tensor = get_tensor(out, check_outer_graph=False)
            graph_outputs.append(tensor)

        G_LOGGER.verbose("Importing nodes")
        nodes = []  # List[Node]
        for onnx_node in onnx_graph.node:
            node = OnnxImporter.import_node(
                onnx_node, tensor_map, subgraph_tensor_map, opset, import_domains
            )
            nodes.append(node)

        return Graph(
            nodes=nodes,
            inputs=graph_inputs,
            outputs=graph_outputs,
            name=onnx_graph.name,
            doc_string=onnx_graph.doc_string,
            model_doc_string=model_doc_string,
            producer_name=producer_name,
            producer_version=producer_version,
            opset=opset,
            import_domains=import_domains,
            functions=functions,
            ir_version=ir_version,
        )


def import_onnx(onnx_model: "onnx.ModelProto") -> Graph:
    """
    Import an onnx-graphsurgeon Graph from the provided ONNX model.

    Args:
        onnx_model (onnx.ModelProto): The ONNX model.

    Returns:
        Graph: A corresponding onnx-graphsurgeon Graph.
    """
    model_opset = OnnxImporter.get_opset(onnx_model)
    model_import_domains = OnnxImporter.get_import_domains(onnx_model)
    functions: List[Function] = [
        OnnxImporter.import_function(
            onnx_function,
            model_opset=model_opset,
            model_import_domains=model_import_domains,
        )
        for onnx_function in onnx_model.functions
    ]

    # Functions are identified by their name, domain, and overload.
    # Make sure that no two Functions share the same unique identifier.
    function_unique_ids = set()
    for func in functions:
        unique_id = func.unique_id
        if unique_id in function_unique_ids:
            msg = "Model contains duplicate function definitions with "
            msg += f'name="{func.name}", domain="{func.domain}"'
            if func.overload:
                msg += f', and overload="{func.overload}"'
            G_LOGGER.warning(msg)
        function_unique_ids.add(unique_id)

    return OnnxImporter.import_graph(
        onnx_model.graph,
        opset=model_opset,
        import_domains=model_import_domains,
        producer_name=onnx_model.producer_name,
        producer_version=onnx_model.producer_version,
        model_doc_string=onnx_model.doc_string,
        functions=functions,
        ir_version=onnx_model.ir_version,
    )
