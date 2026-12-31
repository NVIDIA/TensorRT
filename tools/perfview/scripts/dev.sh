#!/bin/bash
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


# curl -o- https://fnm.vercel.app/install | bash
# /bin/bash -c "source ~/.bashrc && fnm install 22 && node -v"
# pip install fastapi["standard"] aiofiles onnx requests sqlalchemy pymysql graphviz
# apt update && apt install -y graphviz

# export PERFVIEW_DEBUG=1
export PERFVIEW_DATABASE=sqlite
export PERFVIEW_DATA_ROOT=./datas
export PERFVIEW_REFERENCE_DATA_ROOT=./datas/reference
export PYTHONPATH=.:depends
# Unbuffered stdout: with `... > run.log` style redirects python block-buffers
# prints, so a wedged server shows an empty log; streaming output keeps the
# log live for diagnosis.
export PYTHONUNBUFFERED=1

python -m app.serve --host 0.0.0.0 --port 18899

#> $PERFVIEW_DATA_ROOT/perfview.log 2>&1