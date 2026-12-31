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

import re
import json


def _extract_onnx_path(data):
    """Find the ONNX model path recorded in the trtexec Model Options section.

    Args:
        data: Full text of the trtexec log file.

    Returns:
        The ONNX model path exactly as recorded in the log (it may not exist
        on this server; the caller checks), or None when the log has no
        Model Options entry.
    """
    onnx_path = None
    p = data.find(" === Model Options ===")
    if p != -1:
        q = data.find(" Model: ", p + len(" === Model Options ==="))
        if q != -1:
            e = data.find("\n", q + len(" Model: "))
            if e != -1:
                onnx_path = data[q + len(" Model: "):e].strip()

    return onnx_path


def _value_between(text, start_marker, end_marker):
    """Extract the stripped substring located between two markers.

    Args:
        text: Text to search in.
        start_marker: Marker string; extraction starts right after its first
            occurrence.
        end_marker: Marker string; extraction ends at its first occurrence
            after start_marker.

    Returns:
        The stripped text between the markers, or None when either marker is
        not found.
    """
    start = text.find(start_marker)
    if start == -1:
        return None
    start += len(start_marker)
    end = text.find(end_marker, start)
    if end == -1:
        return None
    return text[start:end].strip()


def _extract_list_field(text, field_name):
    """Extract a bracketed field without backtracking over nested shape lists.

    Args:
        text: One engine-dump layer line ("Name: ..., Inputs: [...], ...").
        field_name: Field label to look for (e.g. "Inputs"), matched at the
            start of the text or after a comma.

    Returns:
        The content between the field's outermost square brackets (nested
        brackets balanced), or None when the field is absent or unbalanced.
    """
    match = re.search(rf"(?:^|,\s*){re.escape(field_name)}:\s*\[", text)
    if match is None:
        return None

    open_bracket = match.end() - 1
    depth = 0
    for index in range(open_bracket, len(text)):
        if text[index] == "[":
            depth += 1
        elif text[index] == "]":
            depth -= 1
            if depth == 0:
                return text[open_bracket + 1:index]
    return None


def _split_braced_objects(text):
    """Split text into the bodies of its top-level brace-delimited objects.

    Args:
        text: Text containing zero or more `{...}` objects, possibly nested.

    Returns:
        List of strings, one per top-level object, each holding the content
        between its outermost braces (braces excluded).
    """
    objects = []
    depth = 0
    start = None
    for index, char in enumerate(text):
        if char == "{":
            if depth == 0:
                start = index + 1
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                objects.append(text[start:index])
                start = None
    return objects


def _split_top_level_fields(text):
    """Split "key: value" pairs on commas that are not inside brackets.

    Args:
        text: One tensor description, e.g. "Name: x, Dimensions: [1,2], ...".
            Commas nested in `[]`, `()` or `{}` do not split fields.

    Returns:
        Dict mapping stripped field names to their stripped string values;
        parts without a ":" are ignored.
    """
    fields = {}
    depth = 0
    start = 0
    parts = []
    for index, char in enumerate(text):
        if char in "[({":
            depth += 1
        elif char in "])}" and depth > 0:
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])

    for part in parts:
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        fields[key.strip()] = value.strip()
    return fields


def _parse_dimensions(value):
    """Parse a comma-separated dimension list such as "[1,3,224,224]".

    Args:
        value: Raw dimensions text, with or without surrounding brackets, or
            None.

    Returns:
        List of dimensions where non-negative numeric items become ints and
        dynamic/symbolic items stay strings; [] for None or empty input.
    """
    if value is None:
        return []
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    if not value.strip():
        return []
    dimensions = []
    for item in value.split(","):
        item = item.strip()
        # Keep the legacy parser's representation: non-negative numeric
        # dimensions are ints, while dynamic/symbolic values remain strings.
        dimensions.append(int(item) if item.isdigit() else item)
    return dimensions


def _parse_tensor_list(layer_text, field_name):
    """Parse a tensor list field (Inputs/Outputs/Constants) of a layer line.

    Args:
        layer_text: One engine-dump layer line.
        field_name: Name of the bracketed tensor-list field to parse.

    Returns:
        List of tensor dicts with "Name", "Dimensions" (via _parse_dimensions)
        and "Format/Datatype" (falling back to Datatype then Format for TRT
        11.2+ logs), plus optional "Strides", "StrideOrder", "Datatype" and
        "Format" keys when present. Tensors lacking Name or Dimensions are
        skipped; [] when the field is absent.
    """
    section = _extract_list_field(layer_text, field_name)
    if section is None:
        return []

    tensors = []
    for tensor_text in _split_braced_objects(section):
        fields = _split_top_level_fields(tensor_text)
        name = fields.get("Name")
        dimensions = fields.get("Dimensions")
        if name is None or dimensions is None:
            continue

        # Preserve the historical output schema.  TRT 11.2 split the old
        # Format/Datatype field into Datatype and Format, so Datatype is the
        # closest backward-compatible value for existing TREX consumers.
        format_or_datatype = fields.get("Format/Datatype")
        if format_or_datatype is None:
            format_or_datatype = fields.get("Datatype", fields.get("Format", ""))

        tensor = {
            "Name": name,
            "Dimensions": _parse_dimensions(dimensions),
            "Format/Datatype": format_or_datatype,
        }
        for optional_field in ("Strides", "StrideOrder"):
            if optional_field in fields:
                tensor[optional_field] = _parse_dimensions(fields[optional_field])
        for optional_field in ("Datatype", "Format"):
            if optional_field in fields:
                tensor[optional_field] = fields[optional_field]
        tensors.append(tensor)
    return tensors


def parse_layer_info(input_str):
    """Parse one "Name: ..., LayerType: ..." engine-dump line into a layer dict.

    Args:
        input_str: One layer line from a TensorRT engine dump.

    Returns:
        Dict with Name, LayerType, Inputs, Outputs, TacticName, StreamId
        and Metadata (plus Constants when the TRT 11.1+ field is present);
        missing fields keep their defaults ("" for strings, [] for tensor
        lists, -1 for StreamId). Inputs/Outputs/Constants are lists of tensor
        dicts as produced by _parse_tensor_list.
    """
    # Default result schema kept stable for downstream consumers.
    result = {
        "Metadata": "",
        "Name": "",
        "LayerType": "",
        "Inputs": [],
        "Outputs": [],
        "TacticName": "",
        "StreamId": -1,
    }
    
    # Name
    name = _value_between(input_str, "Name: ", ", LayerType:")
    if name is not None:
        result['Name'] = name
    
    # LayerType
    layer_type = _value_between(input_str, "LayerType: ", ", Inputs:")
    if layer_type is not None:
        result['LayerType'] = layer_type
    
    # Inputs
    result['Inputs'] = _parse_tensor_list(input_str, "Inputs")

    # Constants became a separate, optional tensor role in TRT 11.1.  Keep
    # legacy output unchanged when the field is absent, but preserve it for
    # newer logs instead of folding weights into Inputs or dropping them.
    if re.search(r"(?:^|,\s*)Constants:\s*\[", input_str):
        result['Constants'] = _parse_tensor_list(input_str, "Constants")
    
    # Outputs
    result['Outputs'] = _parse_tensor_list(input_str, "Outputs")
    
    # TacticName
    tactic_name = _value_between(input_str, "TacticName: ", ", StreamId:")
    if tactic_name is not None:
        result['TacticName'] = tactic_name
    
    # StreamId
    stream_match = re.search(r'StreamId: (\d+)', input_str)
    if stream_match:
        result['StreamId'] = int(stream_match.group(1))
    
    # Metadata
    metadata_match = re.search(r'Metadata: (.*?)$', input_str)
    if metadata_match:
        result['Metadata'] = metadata_match.group(1)
    return result


def _parse_bindings_section(section):
    """Return tensor names from legacy Bindings or TRT I/O Tensors sections.

    Args:
        section: Body text of a "Bindings:" or "I/O Tensors:" log section,
            one tensor per line.

    Returns:
        List of tensor names: for "Name: <name>, ..." lines the parsed name,
        otherwise the stripped line itself; blank lines and repeated section
        headers are skipped.
    """
    bindings = []
    for raw_line in section.strip().split("\n"):
        line = raw_line.strip()
        if not line or line in ("Bindings:", "I/O Tensors:"):
            continue
        name_match = re.match(r"Name:\s*([^,]+),", line)
        bindings.append(name_match.group(1).strip() if name_match else line)
    return bindings

def parse_layer_info_and_performance_and_modelpath_legacy_safety(file):
    """Parse a legacy safety trtexec log that embeds a "Layer Info & Profile JSON" section.

    Args:
        file: Path of the trtexec log file to parse.

    Returns:
        (graph, performance, onnx_path): graph is {"Layers": [...], "Bindings": []};
        performance starts with {"count": N} followed by per-layer profiles in
        milliseconds, or is empty when no profile data exists; onnx_path is the
        ONNX model path recorded in the log (possibly non-existent) or None.

    Raises:
        ValueError: when the log does not contain exactly one
            "=== Layer Info & Profile JSON ===" section.
    """
    with open(file, "r") as f:
        data = f.read()

    onnx_path = _extract_onnx_path(data)

    # === Layer Info & Profile JSON ===
    layers = re.findall(r"(=== Layer Info & Profile JSON ===\n\[\n)([\s\S]*?)(\n\]\n)", data)
    if len(layers) != 1:
        raise ValueError("Invalid log file, can not parse it using legacy safety parser.")

    layers_info_list = json.loads("[" + layers[0][1] + "]")
    bindings = []
    performance_list = []
    for layer in layers_info_list:
        layer_name = layer["Name"]
        layer_name = layer_name.split(" ")[0]

        layer["Metadata"] = f"[ONNX Layer: {layer_name}]"
        performance_list.append({
            "name": layer_name,
            "timeMs": float(layer["Profile Time(ms)"]),
            "averageMs": float(layer["Profile Time(ms)"]),
            "medianMs": float(layer["Profile Time(ms)"]),
            "percentage": float(layer["Profile Time(%)"])
        })
    
    if len(performance_list) > 0:
        performance_list = [{"count": len(performance_list)}] + performance_list

    return dict(Layers=layers_info_list, Bindings=bindings), performance_list, onnx_path

def parse_layer_info_and_performance_and_model(file):
    """Parse a TensorRT build/profiling log into graph, performance and model path.

    Handles engine dumps with Layers plus Bindings/"I/O Tensors" sections,
    multi-profile dumps ("[profile N]" annotations) and two runtime profile
    formats; falls back to the legacy safety parser when no such sections exist.

    Args:
        file: Path of the TensorRT build/profiling log file to parse.

    Returns:
        (graph, performance, onnx_path): graph is {"Layers": [...], "Bindings": [...]};
        performance starts with {"count": iterations} followed by per-layer
        profiles in milliseconds, or None when the log has no profile section;
        onnx_path is the ONNX model path recorded in the log (possibly
        non-existent) or None.
    """
    with open(file, "r") as f:
        data = f.read()

    onnx_path = _extract_onnx_path(data)

    # Match exact section headers.  This avoids treating config fields such as
    # "numKVLayers: 24" as layer dumps and keeps duplicate Layers sections from
    # being mistaken for Bindings.  New TensorRT logs use "I/O Tensors:".
    section_header_re = re.compile(
        r"^(?:\[[^\]\n]+\]\s*)*(Layers:|Bindings:|I/O Tensors:)[ \t]*\r?\n"
        r"([\s\S]*?)(?=\r?\n\r?\n|\r?\n\[|\Z)",
        flags=re.MULTILINE,
    )
    sections = section_header_re.findall(data)
    layer_sections = [body for header, body in sections if header == "Layers:"]
    binding_sections = [
        body for header, body in sections if header in ("Bindings:", "I/O Tensors:")
    ]
    if not layer_sections or not binding_sections:
        return parse_layer_info_and_performance_and_modelpath_legacy_safety(file)

    layers_info = layer_sections[0]
    bindings = _parse_bindings_section(binding_sections[0])
    layer_lines = layers_info.strip().split("\n")

    # Mixed multi-profile dumps list profile 0 first, then annotate later
    # profiles with "[profile N]".  Safety decode dumps are different: almost
    # every line belongs to the selected later profile and carries the tag.
    # Keep all lines for the latter case, otherwise initially select profile 0.
    profile_n_re = re.compile(r"\[profile \d+\]")
    annotated_count = sum(1 for line in layer_lines if profile_n_re.search(line))
    profile_n_dominant = annotated_count > len(layer_lines) / 2

    def _build_layers_info(lines, want_profile_n, perf_name_set=None):
        """Select and parse one profile from a possibly multi-profile dump.

        Args:
            lines: Raw layer lines from the Layers section.
            want_profile_n: None to parse every line; False to keep only the
                lines before the first "[profile N]" annotation (profile 0);
                True to keep the annotated lines (annotation stripped).
            perf_name_set: Optional set of layer names from the performance
                profile; when want_profile_n is True, unannotated lines whose
                name is in this set are also included.

        Returns:
            List of layer dicts as produced by parse_layer_info.
        """
        name_re = re.compile(r"^Name: (.*?), LayerType:")
        result = []
        for line in lines:
            has_annotation = bool(profile_n_re.search(line))
            if want_profile_n is None:
                result.append(parse_layer_info(line))
            elif want_profile_n:
                if has_annotation:
                    result.append(parse_layer_info(profile_n_re.sub("", line)))
                elif perf_name_set is not None:
                    # Some Myelin-internal layers have no annotated I/O tensor.
                    # Include them only when the performance profile names them.
                    name_match = name_re.match(line)
                    if name_match and name_match.group(1) in perf_name_set:
                        result.append(parse_layer_info(line))
            else:
                if has_annotation:
                    break
                result.append(parse_layer_info(line))
        return result

    layers_info_list = _build_layers_info(
        layer_lines,
        want_profile_n=None if profile_n_dominant else False,
    )

    performance_list = None

    # Format 1: safety / Myelin runtime profile.
    perfs = re.findall(r"\[\d{2}/\d{2}/\d{4}-\d{2}:\d{2}:\d{2}\] \[I\] === Profile \(\s*\d+ iterations\s*\) ===[\s\S]*?(?=\[\d{2}/\d{2}/\d{4}-\d{2}:\d{2}:\d{2}\] \[I\] \n)", data)
    if len(perfs) == 1:
        performance_array = re.findall(r"\[\d{2}/\d{2}/\d{4}-\d{2}:\d{2}:\d{2}\] \[I\]\s+(\d+\.\d+)\s+([\d\.]+)\s+([\d\.]+)\s+([\d\.]+)\s+(.*)", perfs[0])
        if len(performance_array) > 0 and performance_array[-1][4] == "Total":
            performance_array.pop()
        
        if len(performance_array) > 0:
            iter_count_match = re.search(r"=== Profile \(\s*(\d+) iterations\s*\) ===", perfs[0])
            iter_count = int(iter_count_match.group(1)) if iter_count_match else len(performance_array)
            performance_list = [{"count": iter_count}] + [{
                "name": item[4],
                "timeMs": float(item[0]),
                "averageMs": float(item[1]),
                "medianMs": float(item[2]),
                "percentage": float(item[3])
            } for item in performance_array]

    # Format 2: edge-llm standard runtime profile.
    if performance_list is None:
        std_perf_match = re.search(
            r"=== \S+ Layer Performance Profile \((\d+) iterations\) ==="
            r"([\s\S]*?)(?=\n\[|\Z)",
            data,
        )
        if std_perf_match:
            count = int(std_perf_match.group(1))
            perf_block = std_perf_match.group(2)
            perf_block = re.sub(
                r"^\[.*?\] \[.*?\] \[.*?\] ?", "", perf_block, flags=re.MULTILINE
            )
            performance_array = [
                (item[0], item[1], item[2], item[3], item[4].strip())
                for item in re.findall(
                    r"^\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(.+)$",
                    perf_block,
                    re.MULTILINE,
                )
            ]
            performance_array = [
                item
                for item in performance_array
                if item[4] not in ("Avg.(ms)", "Total", "Stage Total")
            ]
            if performance_array:
                performance_list = [{"count": count}] + [{
                    "name": item[4],
                    "timeMs": float(item[0]),
                    "averageMs": float(item[1]),
                    "medianMs": float(item[2]),
                    "percentage": float(item[3]),
                } for item in performance_array]

    # A later-profile performance block names layers with "[profile N]".  In
    # that case rebuild layer info from the annotated part of the engine dump
    # and normalize both sides so names can be matched by PerfView.
    if performance_list is not None and not profile_n_dominant:
        perf_has_profile_n = any(
            profile_n_re.search(entry.get("name", ""))
            for entry in performance_list[1:]
        )
        if perf_has_profile_n:
            for entry in performance_list[1:]:
                entry["name"] = profile_n_re.sub("", entry["name"]).strip()
            perf_name_set = {entry["name"] for entry in performance_list[1:]}
            layers_info_list = _build_layers_info(
                layer_lines,
                want_profile_n=True,
                perf_name_set=perf_name_set,
            )

    return dict(Layers=layers_info_list, Bindings=bindings), performance_list, onnx_path
