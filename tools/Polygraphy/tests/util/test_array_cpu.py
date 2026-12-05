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

import torch

from polygraphy import util

def test_topk_cpu_float16_preserves_integer_indices(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    scores = torch.zeros((2, 4096), dtype=torch.float16, device="cpu")
    scores[0, 2048] = 1.0
    scores[1, 2049] = 0.5

    values, indices = util.array.topk(scores, k=1, axis=-1)

    assert indices.tolist() == [[2048], [2049]]
    assert indices.dtype == torch.int64
    assert values.dtype == scores.dtype
    assert values.tolist() == [[1.0], [0.5]]
