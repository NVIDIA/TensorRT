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

"""Platform-scoped example database shared by all frontends.

An :class:`ExampleStore` owns the example mapping for one profiling platform
and TensorRT version: it loads the local folder hierarchy (with an optional
example-server override) and writes new examples both locally and, when
configured, to the example server. The mapping instance is shared by
reference with :class:`perf_agent.definitions.AgentDefinitionManager` so
newly written examples appear in subsequently rendered prompts.
"""

import os
import re
from datetime import datetime

from perf_agent.examples import Example, load_examples, load_examples_from_server, write_example_to_server

#: Characters allowed in an example name; everything else is collapsed to "-"
#: so names can neither escape the example folders (``/``, ``..``) nor inject
#: into the frontmatter (newlines).
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


class ExampleStore:
    """Loads and writes optimization examples for one platform/TRT version."""

    def __init__(
        self,
        examples_folder: str,
        profiling_platform: str,
        tensorrt_version: str,
        example_server: str | None = None,
    ):
        """Bind the store to a platform scope.

        Args:
            examples_folder: Root of the local example database.
            profiling_platform: Platform name with spaces replaced by ``_``
                (e.g. ``NVIDIA_ThorU_Linux``), used as the folder name.
            tensorrt_version: TensorRT version folder for version-specific
                examples (e.g. ``10.16.1.11``).
            example_server: Optional ``host:port`` of an example server that
                overrides local loading and mirrors written examples.
        """
        self.examples_folder = examples_folder
        self.profiling_platform = profiling_platform
        self.tensorrt_version = tensorrt_version
        self.example_server = example_server
        #: Where the current mapping came from (for startup summaries).
        self.source = "local folder " + examples_folder
        #: Whether :meth:`load` actually used the configured example server.
        self.loaded_from_server = False
        #: The live example mapping; shared by reference with prompt managers.
        self.mapping: dict[str, Example] = {}

    def load(self) -> dict[str, Example]:
        """Populate and return the example mapping.

        Prefers the example server when configured and reachable; otherwise
        merges the local folders, more specific first so ``common`` examples
        override platform/TRT-specific ones on name clash.

        Returns:
            The (shared) name -> :class:`Example` mapping.
        """
        common_folder = os.path.join(self.examples_folder, "common")
        platform_common_folder = os.path.join(self.examples_folder, self.profiling_platform, "common")
        trt_specific_folder = os.path.join(self.examples_folder, self.profiling_platform, self.tensorrt_version)
        for folder in (trt_specific_folder, common_folder, platform_common_folder):
            os.makedirs(folder, exist_ok=True)

        if self.example_server is not None:
            server_mapping = load_examples_from_server(
                self.example_server, self.profiling_platform, self.tensorrt_version
            )
            if server_mapping is not None:
                self.source = f"example server http://{self.example_server}"
                self.loaded_from_server = True
                self.mapping.clear()
                self.mapping.update(server_mapping)
                return self.mapping

        self.source = "local folder " + self.examples_folder
        self.loaded_from_server = False
        self.mapping.clear()
        self.mapping.update(load_examples(trt_specific_folder))
        self.mapping.update(load_examples(platform_common_folder))
        self.mapping.update(load_examples(common_folder))
        return self.mapping

    def write(self, is_trt_specific: bool, name: str, short_description: str, content: str) -> str:
        """Store a new example (server first when configured, local always).

        Args:
            is_trt_specific: Whether the example only holds for the current
                TensorRT version (stored under the version folder) or is
                platform-common.
            name: Short kebab-case example name (timestamp is prepended;
                unsafe characters are collapsed to ``-``).
            short_description: One-line trigger description; newlines are
                flattened.
            content: Full example body (markdown).

        Returns:
            The full (timestamped) example name it was stored under.
        """
        now_time = datetime.now()
        # The name becomes a file name and a frontmatter value; it may come
        # from an external harness, so it must never carry path separators,
        # ".." segments or newlines.
        name = _UNSAFE_NAME_CHARS.sub("-", name).strip("-.") or "example"
        short_description = short_description.replace("\n", " ")
        full_name = f"{now_time.strftime('%Y_%m_%d_%H_%M_%S')}_{name}"
        now_time_str = now_time.strftime("%Y-%m-%d %H:%M:%S")

        trt_version = self.tensorrt_version if is_trt_specific else "common"
        remote_example = None
        if self.example_server is not None:
            metadata = {
                "name": name,
                "time": now_time_str,
                "description": short_description,
                "content": content,
            }
            remote_example = write_example_to_server(
                metadata, self.profiling_platform, trt_version, self.example_server
            )

        if remote_example is not None:
            # Adopt the server-side canonical name/time.
            full_name = remote_example["name"]
            now_time_str = remote_example["time"]

        example_file = os.path.join(self.examples_folder, self.profiling_platform, trt_version, f"{full_name}.md")
        with open(example_file, "w", encoding="utf-8") as f:
            f.write(f"---\nname: {full_name}\ntime: {now_time_str}\ndescription: {short_description}\n---\n\n{content}")

        self.mapping[full_name] = Example(
            {
                "name": full_name,
                "time": now_time_str,
                "description": short_description,
                "content": content,
            }
        )
        return full_name

    def get_content(self, name: str) -> str | None:
        """Return an example's full content, or None when unknown.

        Args:
            name: Full (timestamped) example name.

        Returns:
            The markdown content, or ``None`` if the name is not in the
            mapping.
        """
        example = self.mapping.get(name)
        return None if example is None else example.metadata["content"]
