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

"""Packaging for the PerfView command-line client (pip install ./cli)."""
import os
import re

from setuptools import setup


def read_version():
    """Read __version__ from perfview/__init__.py without importing it.

    Returns:
        The version string declared in the package.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    source = open(os.path.join(here, "perfview", "__init__.py"), encoding="utf-8").read()
    return re.search(r"__version__\s*=\s*[\"\']([^\"\']+)", source).group(1)


setup(
    name="perfview",
    version=read_version(),
    description="PerfView command-line client: create, update and download views on a PerfView server",
    long_description=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md"), encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    license="Apache-2.0",
    license_files=["LICENSE"],
    author="JingWei Du",
    author_email="jingweid@nvidia.com",
    python_requires=">=3.8",
    install_requires=["requests"],
    packages=["perfview"],
    entry_points={"console_scripts": ["perfview = perfview.__main__:main"]},
)
