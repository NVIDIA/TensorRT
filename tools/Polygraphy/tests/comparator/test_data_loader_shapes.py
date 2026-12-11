#
# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import numpy as np
import pytest

from polygraphy import constants
from polygraphy.common import TensorMetadata
from polygraphy.comparator import DataLoader


@pytest.mark.parametrize(
    "shape, expected",
    [
        (tuple(np.array([2, 3], dtype=np.int64)), (2, 3)),
        ((np.uint64(2), np.int32(0)), (2, 0)),
        ((np.int32(-1), np.int64(3)), (constants.DEFAULT_SHAPE_VALUE, 3)),
        (("batch", np.int64(3)), (constants.DEFAULT_SHAPE_VALUE, 3)),
        ((None, np.int64(3)), (constants.DEFAULT_SHAPE_VALUE, 3)),
    ],
)
def test_data_loader_with_numpy_integer_dimensions(shape, expected):
    metadata = TensorMetadata().add("X", dtype=np.float32, shape=shape)
    data_loader = DataLoader(input_metadata=metadata)

    assert data_loader[0]["X"].shape == expected
