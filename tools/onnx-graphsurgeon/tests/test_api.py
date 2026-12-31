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
import onnx
import pytest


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
