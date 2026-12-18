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

"""Render a TensorRT engine plan (trex) into an SVG graph via graphviz."""
import datetime
import json
import os
import re
import subprocess
import tempfile
import traceback

from depends.trex import EnginePlan
from depends.trex.graphing import layer_colormap, layer_type_formatter, to_dot

# Sanitizer bounds: dot rejects the huge node labels some engines produce
# (a single layer's Metadata can list hundreds of fused ONNX layers).
METADATA_MAX_ENTRIES = 15  # keep the first 12 and the last 3 entries
METADATA_MAX_CHARS = 800   # hard cap for non-entry-formatted metadata


def dprint(msg):
    """Print msg prefixed with a timestamp, flushing immediately.

    Args:
        msg: Message to print after a "%d-%m-%Y_%H:%M:%S" timestamp.

    Returns:
        None.
    """
    timestamp = datetime.datetime.now().strftime("%d-%m-%Y_%H:%M:%S")
    print(f"{timestamp}: {msg}", flush=True)


# Extra colors for layer categories PerfView adds on top of the trex defaults.
layer_colormap.update({
    "correlation": "#4682B4",
    "kgen": "#34a853",
    "fusion": "#4285f4"
})


def _shorten_metadata(metadata):
    """Shorten a layer's Metadata for rendering: keep the first 12 and last 3 entries.

    Engine metadata concatenates "[ONNX Layer: ...]" entries; hundreds of
    them blow past dot's label limits. When the string is entry-formatted,
    the middle entries collapse into a "[... N more ...]" marker; otherwise
    the string is hard-capped at METADATA_MAX_CHARS.

    Args:
        metadata: The layer's Metadata value (any type; non-strings pass through).

    Returns:
        The shortened metadata string (or the original value).
    """
    if not isinstance(metadata, str):
        return metadata
    entries = re.findall(r"\[[^\[\]]*\]", metadata)
    if len(entries) > METADATA_MAX_ENTRIES:
        entries = entries[:12] + [f"[... {len(entries) - METADATA_MAX_ENTRIES} more ...]"] + entries[-3:]
    if len(entries) >= 2:
        # One entry per rendered line: trex's HTML label stacks the layer
        # name into table rows by splitting on '+'.
        return "+".join(entries)
    if len(metadata) > METADATA_MAX_CHARS:
        return metadata[:METADATA_MAX_CHARS] + "..."
    return metadata


def sanitize_engine_layers(graph_file, output_file):
    """Write a render-safe copy of an engine layers JSON.

    Two defects in real engine dumps break graphviz/trex:
    - Metadata strings of many kilobytes (dot rejects the labels): shortened
      via _shorten_metadata.
    - layers with an empty LayerType and/or Name (trex formatting and dot
      node ids fail): defaulted to "Unknown" / "unnamed_layer_<index>".

    Args:
        graph_file: Path of the original layers JSON.
        output_file: Path the sanitized JSON is written to.

    Returns:
        None. Unparsable inputs are copied through verbatim (trex reports
        its own error then).
    """
    try:
        with open(graph_file) as f:
            data = json.load(f)
    except Exception:
        with open(graph_file, "rb") as src, open(output_file, "wb") as dst:
            dst.write(src.read())
        return

    layers = data.get("Layers") if isinstance(data, dict) else data
    if isinstance(layers, list):
        for index, layer in enumerate(layers):
            if not isinstance(layer, dict):
                continue
            if "Metadata" in layer:
                layer["Metadata"] = _shorten_metadata(layer["Metadata"])
            if not layer.get("LayerType"):
                layer["LayerType"] = "Unknown"
            if not layer.get("Name"):
                layer["Name"] = f"unnamed_layer_{index}"
    with open(output_file, "w") as f:
        json.dump(data, f)


def get_engine_dag(graph_file, profile_file=None):
    """Build the graphviz dot source (as a string) for an engine graph/profile pair.

    Args:
        graph_file: Path to the engine layer/graph JSON consumed by trex EnginePlan.
        profile_file: Optional path to the matching profiling JSON; None to
            render the graph without timing data.

    Returns:
        The complete dot source of the engine graph as a single string.
    """
    sanitized_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fp:
            sanitized_path = fp.name
        sanitize_engine_layers(graph_file, sanitized_path)
        plan = EnginePlan(sanitized_path, profile_file)
        graph = to_dot(plan, layer_type_formatter,
                       display_regions=True,
                       expand_layer_details=False)
        return "".join(graph)
    finally:
        if sanitized_path is not None and os.path.exists(sanitized_path):
            os.remove(sanitized_path)


def generate_graph_svg(layers, profiles, output):
    """Write the SVG rendering of the engine plan to `output`; returns success.

    Renders the dot source with the `dot -Tsvg` command via a temporary file.

    Args:
        layers: Path to the engine layer/graph JSON.
        profiles: Optional path to the profiling JSON (may be None).
        output: Path the SVG file is written to.

    Returns:
        True on success; False when building the dot source or running dot
        failed (the traceback is printed instead of raised).
    """
    temp_dot_path = None
    try:
        dprint(f"Make dot svg {layers} to {output}")
        dag = get_engine_dag(layers, profiles)
        with tempfile.NamedTemporaryFile("w", delete=False) as fp:
            temp_dot_path = fp.name
            fp.write(dag)

        dprint(f"dot -Tsvg -o \"{output}\" {temp_dot_path}")
        code = subprocess.call(["dot", "-Tsvg", temp_dot_path, "-o", output])
        if code != 0:
            raise RuntimeError(f"Failed to call: dot -Tsvg -o {output} {temp_dot_path}")
        dprint("===== Make dot svg done.")
    except Exception:
        dprint(traceback.format_exc())
        return False
    finally:
        if temp_dot_path is not None and os.path.exists(temp_dot_path):
            os.remove(temp_dot_path)
    return True
