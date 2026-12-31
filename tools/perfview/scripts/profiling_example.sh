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

###########################################
# WORKDIR /tmp/profiling_debug/{TIME_NOW}
# HOSTIP 192.168.0.100
# HOSTUSER user
# HOSTPASSWD password
# JUMPHOST 192.168.0.1
# JUMPUSER user
# JUMPPASSWD password

# LAYER_INFO_JSON outputs/layer_info.json
# PROFILE_JSON outputs/profile.json
# BUILD_LOG outputs/build.log
# CLEANUP True
# TREX_VIEW outputs/layer_info.json outputs/profile.json
# COPY dst src[{tab_name}/path/to/file]        for example: COPY inputs/baseline.onnx current/inputs/model.onnx
###########################################

export LD_LIBRARY_PATH=/TensorRT-10.10.10.1/lib:${LD_LIBRARY_PATH}

/TensorRT-10.10.10.1/bin/trtexec --onnx=inputs/model.onnx --profilingVerbosity=detailed --fp16 --int8 --separateProfileRun \
    --exportLayerInfo=outputs/layer_info.json --verbose --exportProfile=outputs/profile.json

# echo "hello world" > outputs/demo.txt