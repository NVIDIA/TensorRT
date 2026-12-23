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

from onnx_graphsurgeon.importers.onnx_importer import OnnxImporter, import_onnx
import onnx_graphsurgeon as gs

from onnx_models import identity_model

import tempfile
import numpy as np
import onnx
import onnxruntime
import pytest
from onnx_graphsurgeon.util.exception import OnnxGraphSurgeonException


class TestApi(object):
    def setup_method(self):
        self.imported_graph = import_onnx(identity_model().load())

    def test_import(self):
        graph = gs.import_onnx(identity_model().load())
        assert graph == self.imported_graph

    def test_export(self):
        with tempfile.NamedTemporaryFile() as f:
            onnx_model = gs.export_onnx(self.imported_graph)
            assert onnx_model
            assert import_onnx(onnx_model) == self.imported_graph

    def test_model_doc_string_round_trip(self):
        onnx_model = identity_model().load()
        onnx_model.doc_string = "model doc string"
        graph = gs.import_onnx(onnx_model)
        assert graph.model_doc_string == "model doc string"

        exported_model = gs.export_onnx(graph)
        assert exported_model.doc_string == "model doc string"


@pytest.mark.parametrize(
    "make_value_info",
    [onnx.helper.make_tensor_value_info, onnx.helper.make_sparse_tensor_value_info],
    ids=["dense", "sparse"],
)
@pytest.mark.parametrize(
    "shape", [[2, 2], ["batch", None, 0], []], ids=["fixed", "partial", "scalar"]
)
@pytest.mark.parametrize("copy_graph", [False, True], ids=["direct", "copy"])
def test_graph_io_type_and_shape_round_trip(make_value_info, shape, copy_graph):
    value_info = make_value_info("x", onnx.TensorProto.FLOAT, shape)
    model = onnx.helper.make_model(
        onnx.helper.make_graph([], "passthrough", [value_info], [value_info]),
        opset_imports=[onnx.helper.make_opsetid("", 18)],
        ir_version=10,
    )

    graph = gs.import_onnx(model)
    if copy_graph:
        graph = graph.copy()
    exported = gs.export_onnx(graph)

    onnx.checker.check_model(exported, full_check=True)
    assert exported.graph.input[0].type == value_info.type
    assert exported.graph.output[0].type == value_info.type


def _tensor_type(elem_type=onnx.TensorProto.FLOAT, shape=(2, 3)):
    return onnx.helper.make_tensor_type_proto(elem_type, shape)


NESTED_TYPES = {
    "sequence": onnx.helper.make_sequence_type_proto(_tensor_type()),
    "sequence_of_sequence": onnx.helper.make_sequence_type_proto(
        onnx.helper.make_sequence_type_proto(_tensor_type())
    ),
    "sequence_of_map": onnx.helper.make_sequence_type_proto(
        onnx.helper.make_map_type_proto(onnx.TensorProto.INT64, _tensor_type(shape=[]))
    ),
    "map": onnx.helper.make_map_type_proto(onnx.TensorProto.STRING, _tensor_type()),
    "optional": onnx.helper.make_optional_type_proto(_tensor_type()),
    "optional_sequence": onnx.helper.make_optional_type_proto(
        onnx.helper.make_sequence_type_proto(_tensor_type(onnx.TensorProto.INT64))
    ),
}


def _passthrough_model(type_proto):
    value_info = onnx.helper.make_value_info("x", type_proto)
    return onnx.helper.make_model(
        onnx.helper.make_graph([], "passthrough", [value_info], [value_info]),
        opset_imports=[onnx.helper.make_opsetid("", 18)],
        ir_version=10,
    )


@pytest.mark.parametrize("type_name", NESTED_TYPES.keys())
@pytest.mark.parametrize("copy_graph", [False, True], ids=["direct", "copy"])
def test_graph_io_nested_type_round_trip(type_name, copy_graph):
    type_proto = NESTED_TYPES[type_name]
    graph = gs.import_onnx(_passthrough_model(type_proto))
    if copy_graph:
        graph = graph.copy()
    exported = gs.export_onnx(graph)

    onnx.checker.check_model(exported, full_check=True)
    assert exported.graph.input[0].type == type_proto
    assert exported.graph.output[0].type == type_proto


@pytest.mark.parametrize(
    "type_name,expected_dtype",
    [
        ("sequence", np.float32),
        ("sequence_of_map", np.float32),
        ("map", np.float32),
        ("optional", np.float32),
        ("optional_sequence", np.int64),
    ],
)
def test_nested_type_dtype_is_innermost_tensor_dtype(type_name, expected_dtype):
    graph = gs.import_onnx(_passthrough_model(NESTED_TYPES[type_name]))
    assert graph.inputs[0].dtype == expected_dtype


def test_modified_sequence_type_is_rebuilt_from_dtype():
    graph = gs.import_onnx(_passthrough_model(NESTED_TYPES["sequence"]))
    graph.inputs[0].dtype = np.float16

    exported = gs.export_onnx(graph)

    expected = onnx.helper.make_sequence_type_proto(
        onnx.helper.make_tensor_type_proto(onnx.TensorProto.FLOAT16, None)
    )
    assert exported.graph.input[0].type == expected


def test_modified_optional_type_is_rebuilt_from_dtype_and_shape():
    graph = gs.import_onnx(_passthrough_model(NESTED_TYPES["optional"]))
    graph.inputs[0].dtype = np.float16
    graph.inputs[0].shape = ["N", 3]

    exported = gs.export_onnx(graph)

    expected = onnx.helper.make_optional_type_proto(
        onnx.helper.make_tensor_type_proto(onnx.TensorProto.FLOAT16, ["N", 3])
    )
    assert exported.graph.input[0].type == expected


def test_modified_map_type_cannot_be_exported():
    graph = gs.import_onnx(_passthrough_model(NESTED_TYPES["map"]))
    graph.inputs[0].dtype = np.float16

    with pytest.raises(OnnxGraphSurgeonException, match="map_type"):
        gs.export_onnx(graph)


def test_zipmap_output_round_trip_runs_in_onnxruntime():
    # A classifier's ZipMap output is a sequence of maps (https://github.com/NVIDIA/TensorRT/issues/3986).
    output_type = onnx.helper.make_sequence_type_proto(
        onnx.helper.make_map_type_proto(onnx.TensorProto.INT64, _tensor_type(shape=[]))
    )
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [
                onnx.helper.make_node(
                    "ZipMap",
                    ["probabilities"],
                    ["output_probability"],
                    domain="ai.onnx.ml",
                    classlabels_int64s=[10, 20],
                )
            ],
            "zipmap",
            [
                onnx.helper.make_tensor_value_info(
                    "probabilities", onnx.TensorProto.FLOAT, ["N", 2]
                )
            ],
            [onnx.helper.make_value_info("output_probability", output_type)],
        ),
        opset_imports=[
            onnx.helper.make_opsetid("", 18),
            onnx.helper.make_opsetid("ai.onnx.ml", 3),
        ],
        ir_version=10,
    )

    exported = gs.export_onnx(gs.import_onnx(model))

    onnx.checker.check_model(exported, full_check=True)
    assert exported.graph.output[0].type == output_type
    sess = onnxruntime.InferenceSession(
        exported.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (result,) = sess.run(
        None, {"probabilities": np.array([[0.25, 0.75]], dtype=np.float32)}
    )
    assert result == [{10: 0.25, 20: 0.75}]
