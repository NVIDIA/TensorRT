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

# Production launcher: MySQL backend, multi-worker uvicorn, logs to run.log.
#
# The database password is NEVER stored in this script. Provide it either
# via the environment:
#     PERFVIEW_DB_PASSWORD=... ./scripts/start.sh
# or by creating scripts/server.env (git-ignored), e.g.:
#     export PERFVIEW_DB_PASSWORD=...
set -e

# Run from the repository root regardless of the caller's cwd
# (PYTHONPATH below is relative).
cd "$(dirname "$0")/.."

# Optional local overrides (git-ignored).
if [ -f scripts/server.env ]; then
    source scripts/server.env
fi

export PERFVIEW_DATABASE=mysql
export PERFVIEW_DATA_ROOT=${PERFVIEW_DATA_ROOT:-/datav/onnx_views_data/product_data}
export PERFVIEW_REFERENCE_DATA_ROOT=${PERFVIEW_REFERENCE_DATA_ROOT:-/datav/files_storage}
export PERFVIEW_DB_NAME=${PERFVIEW_DB_NAME:-perf_view_prod}
export PERFVIEW_DB_USER=${PERFVIEW_DB_USER:-root}
export PERFVIEW_DB_PASSWORD=${PERFVIEW_DB_PASSWORD:?"PERFVIEW_DB_PASSWORD must be set (export it or put it in scripts/server.env)"}
export PERFVIEW_DB_HOST=${PERFVIEW_DB_HOST:-127.0.0.1}
export PERFVIEW_DB_PORT=${PERFVIEW_DB_PORT:-3306}
export PERFVIEW_DB_CHARSET=${PERFVIEW_DB_CHARSET:-utf8mb3}
export PYTHONPATH=.:depends
# Unbuffered stdout: with `... > run.log` style redirects python block-buffers
# prints, so a wedged server shows an empty log; streaming output keeps the
# log live for diagnosis.
export PYTHONUNBUFFERED=1

# NOTE: scripts/stop.sh matches this exact command line (SERVER_CMD) to find
# the exec'd server process - keep the two in sync when editing it.
exec python -m app.serve --host 0.0.0.0 --workers 8 --port 8891 > run.log 2>&1
