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

"""Optimization example database.

Examples are past optimization experiences stored as Markdown files with a
simple ``--- key: value ---`` frontmatter header. They can live in a local
folder hierarchy (``examples/<platform>/<trt-version>/``) or be served by a
shared example server (see ``functions/example_server.py``). At prompt-build
time only the name + description of each example is embedded (see
:func:`examples_to_schema`); the agent loads full content on demand with the
``LoadExampleContent`` tool.
"""

import json
import os
import re
from typing import Any

import httpx

from perf_agent.console import info_print

_FRONTMATTER_PATTERN = re.compile(r"\A---\n(.*?)\n---\n\n+(.*)\Z", re.DOTALL)
_KEY_VALUE_PATTERN = re.compile(r"^(\w+): (.*)$")


class Example:
    """One optimization example: metadata (name/description/time) + content."""

    def __init__(self, metadata: dict[str, Any]):
        self.metadata = metadata

    def __getitem__(self, key: str) -> str:
        return self.metadata[key]

    def __contains__(self, key: str) -> bool:
        return key in self.metadata

    @staticmethod
    def parse_example(name: str, example_file: str) -> "Example | None":
        """Parse an example Markdown file with frontmatter.

        Returns ``None`` when the file has no valid frontmatter block.
        """
        example_data = open(example_file, "r").read()
        match = _FRONTMATTER_PATTERN.match(example_data)
        if match is None:
            return None

        metadata_string, content = match.groups()
        metadata: dict[str, Any] = {}
        for line in metadata_string.split("\n"):
            keyvalue = _KEY_VALUE_PATTERN.findall(line)
            if len(keyvalue) == 1:
                key, value = keyvalue[0]
                if key == "metadata":
                    value = json.loads(value)
                metadata[key] = value

        metadata["name"] = name
        metadata["content"] = content
        return Example(metadata)

    def to_schema(self) -> list[str]:
        """Render the name/description summary lines embedded in prompts.

        Returns:
            The ``<example>`` block lines of this example.
        """
        return [
            "<example>",
            f"<name>{self.metadata['name']}</name>",
            f"<description>{self.metadata['description']}</description>",
            "</example>",
        ]


def examples_to_schema(examples: dict[str, Example]) -> str:
    """Render the ``<examples>`` prompt block for all known examples.

    Args:
        examples: Example name -> example.

    Returns:
        The ``<examples>`` block with one ``<example>`` per example.
    """
    output = ["<examples>"]
    for example in examples.values():
        output.extend(example.to_schema())
    output.append("</examples>")
    return "\n".join(output)


def load_examples(examples_folder: str) -> dict[str, Example]:
    """Load all ``*.md`` examples in a folder (non-recursive)."""
    examples: dict[str, Example] = {}
    if not os.path.isdir(examples_folder):
        return examples

    for file_name in os.listdir(examples_folder):
        example_file = os.path.join(examples_folder, file_name)
        if not (os.path.isfile(example_file) and example_file.endswith(".md")):
            continue

        name = os.path.splitext(file_name)[0]
        example = Example.parse_example(name, example_file)
        if example is not None:
            examples[name] = example
    return examples


def load_examples_from_server(example_server: str, platform: str, tensorrt_version: str) -> dict[str, Example] | None:
    """Fetch the examples for a platform/TRT version from the example server.

    Returns ``None`` on any failure so the caller can fall back to the local
    example folders.
    """
    try:
        response = httpx.post(
            f"http://{example_server}/get_examples",
            json={"platform": platform, "TensorRTVersion": tensorrt_version},
        )
        if response.status_code != 200:
            raise Exception(f"Failed to load examples from server: {response.status_code}, {response.content}")

        result = response.json()
        if not result.get("ok", False):
            raise Exception(f"Failed to load examples from server: {result}")

        output_examples: dict[str, Example] = {}
        for example in result["examples"]:
            output_examples[example["name"]] = Example(example)
        return output_examples
    except Exception as e:
        info_print(f"Failed to load examples from server: {e}")
        return None


def write_example_to_server(example: dict[str, Any], platform: str, tensorrt_version: str, example_server: str) -> dict | None:
    """Publish a new example to the example server.

    Returns the server-side example record (with its canonical name/time) or
    ``None`` on failure; the caller then keeps the locally generated name.
    """
    try:
        response = httpx.post(
            f"http://{example_server}/add_example",
            json={
                "name": example["name"],
                "description": example["description"],
                "content": example["content"],
                "platform": platform,
                "TensorRTVersion": tensorrt_version,
            },
        )
        if response.status_code == 200:
            result = response.json()
            if result.get("ok", False):
                info_print(
                    f"Successfully wrote example {example['name']} to server, "
                    f"platform: {platform}, TensorRTVersion: {tensorrt_version}"
                )
                return result["example"]
            info_print(
                f"Failed to write example {example['name']} to server, platform: {platform}, "
                f"TensorRTVersion: {tensorrt_version}, error: {result}"
            )
        else:
            info_print(
                f"Failed to write example {example['name']} to server, platform: {platform}, "
                f"TensorRTVersion: {tensorrt_version}, error: {response.status_code}, {response.content}"
            )
    except Exception as e:
        info_print(
            f"Failed to write example {example['name']} to server, platform: {platform}, "
            f"TensorRTVersion: {tensorrt_version}, error: {e}"
        )
    return None
