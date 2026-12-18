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

# Build and publish the perfview CLI package (sdist + wheel in dist/).
#
# One-time tooling: pip install build twine
# If the `build` package is missing, falls back to `setup.py sdist bdist_wheel`
# (requires setuptools + wheel, which produce the same dist/ artifacts).
# Bump the version in perfview/__init__.py before releasing.
#
# Upload uses the named ~/.pypirc repository (default: localhost), so twine
# picks up username/password. --repository-url skips .pypirc and prompts.
# Override the section with PERFVIEW_TWINE_REPOSITORY, or the URL with
# PERFVIEW_INDEX_URL. Pass --build-only to skip the twine upload.
set -euo pipefail
cd "$(dirname "$0")"

# Prefer `python`, fall back to `python3` (Debian/Ubuntu often ship only
# python3); without this guard a missing `python` binary is misreported
# below as a missing `build` package.
PYTHON_BIN="$(command -v python || command -v python3 || true)"
if [ -z "${PYTHON_BIN}" ]; then
    echo "error: no python interpreter (python/python3) found on PATH" >&2
    exit 1
fi

BUILD_ONLY=0
if [ "${1:-}" = "--build-only" ]; then
    BUILD_ONLY=1
elif [ "${1:-}" != "" ]; then
    echo "usage: $0 [--build-only]" >&2
    exit 2
fi

# Build artifacts removed before building and after uploading; extra
# arguments (e.g. dist) are removed too.
clean() {
    rm -rf build perfview.egg-info perfview/__pycache__ "$@"
}

clean dist

# `python setup.py build` only copies sources into build/lib and never
# writes dist/, so twine would have nothing to upload.
if "${PYTHON_BIN}" -c "import build" >/dev/null 2>&1; then
    "${PYTHON_BIN}" -m build
else
    echo "warning: package 'build' is not installed; falling back to setup.py sdist bdist_wheel" >&2
    echo "         (pip install build  to use the preferred path)" >&2
    "${PYTHON_BIN}" setup.py sdist bdist_wheel
fi

shopt -s nullglob
artifacts=(dist/*.tar.gz dist/*.whl)
if [ ${#artifacts[@]} -eq 0 ]; then
    echo "error: build produced no sdist/wheel under dist/" >&2
    exit 1
fi

echo "Built:"
ls -l "${artifacts[@]}"

if [ "$BUILD_ONLY" -eq 1 ]; then
    exit 0
fi

# -r <section> reads credentials from ~/.pypirc. Passing only
# --repository-url does not, which is why twine asked for a username.
if [ -n "${PERFVIEW_INDEX_URL:-}" ]; then
    "${PYTHON_BIN}" -m twine upload --repository-url "${PERFVIEW_INDEX_URL}" "${artifacts[@]}"
else
    "${PYTHON_BIN}" -m twine upload -r "${PERFVIEW_TWINE_REPOSITORY:-localhost}" "${artifacts[@]}"
fi

clean dist
