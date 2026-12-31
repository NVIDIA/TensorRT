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

"""Render a TensorRT engine graph (layer info + profile) as SVG with trex.

Optional feature: it needs TensorRT's ``trex`` package (TensorRT Engine
Explorer, ``tools/experimental/trt-engine-explorer`` in the TensorRT
repository) and graphviz's ``dot``. :func:`load_renderer` returns None when
either is missing, and the profiling page then hides the graph.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading

from perf_agent.console import info_print

#: Entry-formatted layer metadata keeps its first 12 and last 3 entries.
METADATA_MAX_ENTRIES = 15
#: Hard cap for metadata that is not entry-formatted.
METADATA_MAX_CHARS = 800

#: The renderer: None = not tried yet, False = unavailable.
_renderer = None
_renderer_lock = threading.Lock()


def _shorten_metadata(metadata):
    """Shorten a layer's Metadata so graphviz accepts its label.

    Engine metadata concatenates ``[ONNX Layer: ...]`` entries; hundreds of
    them exceed dot's label limits. Entry-formatted strings keep the first
    12 and last 3 entries around a ``[... N more ...]`` marker, one entry per
    rendered line; other strings are cut at :data:`METADATA_MAX_CHARS`.

    Args:
        metadata: The layer's Metadata value (non-strings pass through).

    Returns:
        The shortened metadata (or the original value).
    """
    if not isinstance(metadata, str):
        return metadata
    entries = re.findall(r"\[[^\[\]]*\]", metadata)
    if len(entries) > METADATA_MAX_ENTRIES:
        entries = entries[:12] + [f"[... {len(entries) - METADATA_MAX_ENTRIES} more ...]"] + entries[-3:]
    if len(entries) >= 2:
        # trex stacks the label into table rows by splitting on '+'.
        return "+".join(entries)
    if len(metadata) > METADATA_MAX_CHARS:
        return metadata[:METADATA_MAX_CHARS] + "..."
    return metadata


def _sanitize_layers(layer_info_path: str, output_path: str) -> None:
    """Write a render-safe copy of an engine layer-info JSON.

    Real engine dumps carry multi-kilobyte Metadata strings (dot rejects the
    labels) and layers with an empty LayerType or Name (trex formatting and
    dot node ids fail); both are fixed in the copy.

    Args:
        layer_info_path: The original layer-info JSON.
        output_path: Where the sanitized copy is written.
    """
    with open(layer_info_path, "r", encoding="utf-8") as f:
        data = json.load(f)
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
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_renderer():
    """Import trex and find graphviz once; return the SVG renderer.

    Returns:
        :func:`render_svg`, or None when the ``trex`` package or the ``dot``
        executable is not available (the reason is logged once).
    """
    global _renderer
    with _renderer_lock:
        if _renderer is None:
            try:
                if shutil.which("dot") is None:
                    raise RuntimeError("graphviz 'dot' is not on PATH")
                from trex import graphing  # heavy import: pandas, plotly, graphviz

                graphing.layer_colormap.update({"correlation": "#4682B4", "kgen": "#34a853", "fusion": "#4285f4"})
                _renderer = render_svg
            except Exception as e:
                info_print(f"TREx engine graphs are unavailable: {type(e).__name__}: {e}")
                _renderer = False
        return _renderer or None


def render_svg(layer_info_path: str, profile_path: str | None) -> str:
    """Render an engine graph as SVG text.

    Args:
        layer_info_path: The engine layer-info JSON (``--exportLayerInfo``).
        profile_path: The matching profile JSON (``--exportProfile``), or None
            to render without timings.

    Returns:
        The SVG document.

    Raises:
        RuntimeError: When trex or dot fails (the message says which).
    """
    from trex import EnginePlan
    from trex.graphing import layer_type_formatter, to_dot

    with tempfile.TemporaryDirectory() as scratch:
        sanitized = os.path.join(scratch, "layer_info.json")
        _sanitize_layers(layer_info_path, sanitized)
        plan = EnginePlan(sanitized, profile_path)
        dot_source = "".join(to_dot(plan, layer_type_formatter, display_regions=True, expand_layer_details=False))
        dot_path = os.path.join(scratch, "engine.dot")
        with open(dot_path, "w", encoding="utf-8") as f:
            f.write(dot_source)
        result = subprocess.run(["dot", "-Tsvg", dot_path], capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"graphviz dot failed: {result.stderr.strip()[:500]}")
        return result.stdout
