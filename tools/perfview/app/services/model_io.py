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

"""Memory-conscious ONNX model loading."""
import os
import traceback
from tempfile import NamedTemporaryFile

import onnx

from app.core.config import TEMP_DIR


def load_model_with_inferred_shapes(model_path):
    """Load a model with shapes inferred file-to-file instead of in memory.

    onnx.shape_inference.infer_shapes(proto) serializes and re-parses the whole
    model in this process, tripling peak memory and failing outright above the
    2GB protobuf limit. infer_shapes_path does the work in C++ from file to
    file, so the Python peak stays at roughly one model copy.

    Shape inference remains best-effort (matching the old behavior): when it
    fails, the model is loaded without inferred shapes.

    Args:
        model_path: Filesystem path to the .onnx model to load.

    Returns:
        onnx.ModelProto loaded with load_external_data=False, containing
        inferred value_info shapes when shape inference succeeded, or the
        unmodified model otherwise.
    """
    with NamedTemporaryFile(dir=TEMP_DIR, suffix=".onnx", delete=False) as tf:
        inferred_path = tf.name
    try:
        try:
            onnx.shape_inference.infer_shapes_path(model_path, inferred_path)
            return onnx.load(inferred_path, load_external_data=False)
        except Exception as e:
            traceback.print_exception(e)
            return onnx.load(model_path, load_external_data=False)
    finally:
        if os.path.exists(inferred_path):
            os.remove(inferred_path)
