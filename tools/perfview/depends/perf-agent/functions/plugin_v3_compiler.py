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

import os
import re
import argparse
from dataclasses import dataclass
from tempfile import NamedTemporaryFile

@dataclass
class CodePart:
    name: str
    language: str
    code: str


CODE_PART_HEADER_RE = re.compile(
    r"^---\s*(?P<name>[^\[]+?)\s*\[(?P<language>[^\]]+?)\s*\]\s*---$",
    re.MULTILINE
)

DTYPE_TO_PLUGIN_FIELD_TYPE = {
    "int32_t": "kINT32",
    "float32_t": "kFLOAT32",
    "int8_t": "kINT8",
    "uint8_t": "kUINT8",
    "int16_t": "kINT16",
    "uint16_t": "kUINT16",
    "int64_t": "kINT64",
    "uint64_t": "kUINT64",
    "float64_t": "kFLOAT64",
    "bool": "kBOOL",
}

def parse_code_parts(template: str) -> dict[str, CodePart]:
    """Parse template sections marked as: /* part_name [language code] */."""
    matches = list(CODE_PART_HEADER_RE.finditer(template))
    parts = {}

    for index, match in enumerate(matches):
        next_start = matches[index + 1].start() if index + 1 < len(matches) else len(template)
        name = match.group("name").strip()
        language = match.group("language").strip()
        code = template[match.end():next_start].strip()
        parts[name] = CodePart(name=name, language=language, code=code)

    return parts

def pad_code_lines(code: str, num_spaces: int) -> str:
    code_lines = code.split("\n")
    spaces = " " * num_spaces
    return "\n".join([f"{spaces}{item}" for item in code_lines])

def generate_plugin_attributes_declaration(attributes: list[dict]) -> str:
    code_lines = []
    for attribute in attributes:
        dtype = attribute["type"]
        name = attribute["name"]
        is_vector = attribute["is_vector"]
        if is_vector:
            code_lines.append(f"std::vector<{dtype}> {name};")
        else:
            code_lines.append(f"{dtype} {name};")
    return "\n".join(code_lines)

def generate_plugin_attributes_validation(attributes: list[dict]) -> str:
    code_lines = []
    if len(attributes) > 0:
        attr_names = [f"\"{attribute['name']}\"" for attribute in attributes]
        code_lines = [
            f"std::unordered_set<std::string> necessary_attribute_names_set = {{ {', '.join(attr_names)} }};",
            "",
            "for (size_t i = 0; i < fc->nbFields; ++i) {",
            "    necessary_attribute_names_set.erase(fc->fields[i].name);"
        ]
        for i, attribute in enumerate(attributes):
            dtype = attribute["type"]
            name = attribute["name"]
            is_vector = attribute["is_vector"]
            condition_name = "if" if i == 0 else "else if"
            code_lines.append(f"    {condition_name} (strcmp(fc->fields[i].name, \"{name}\") == 0) {{")
            code_lines.append(f"        PLUGIN_ASSERT_FMT(fc->fields[i].type == nvinfer1::PluginFieldType::{DTYPE_TO_PLUGIN_FIELD_TYPE[dtype]}, \"Attribute {name} has incorrect type, expected {DTYPE_TO_PLUGIN_FIELD_TYPE[dtype]} but got %d\", fc->fields[i].type);",)
            if is_vector:
                code_lines.append(f"        {dtype} const* local_pointer = static_cast<{dtype} const*>(fc->fields[i].data);")
                code_lines.append(f"        attributes.{name}.insert(attributes.{name}.end(), local_pointer, local_pointer + fc->fields[i].length);")
            else:
                code_lines.append(f"        attributes.{name} = *static_cast<{dtype} const*>(fc->fields[i].data);")
            code_lines.append(f"    }}")
        
        code_lines.append("    else {")
        code_lines.append("        PLUGIN_ASSERT(false, \"Unknown attribute name: \" + std::string(fc->fields[i].name));")
        code_lines.append("    }")
        code_lines.append("}")
        code_lines.append("")
        code_lines.append("for (const auto& name : necessary_attribute_names_set) {")
        code_lines.append("    PLUGIN_ASSERT(false, \"Missing attribute: \" + name);")
        code_lines.append("}")
    return "\n".join(code_lines)

def generate_plugin_attributes_initialization(attributes: list[dict], phase: str) -> str:
    code_lines = ["plugin_attributes_.clear();"]
    for attribute in attributes:
        dtype = attribute["type"]
        name = attribute["name"]
        is_vector = attribute["is_vector"]
        plugin_field_type = DTYPE_TO_PLUGIN_FIELD_TYPE[dtype]
        if phase == "plugin":
            if is_vector:
                code_lines.append(f"plugin_attributes_.push_back(nvinfer1::PluginField(\"{name}\", attributes_.{name}.data(), nvinfer1::PluginFieldType::{plugin_field_type}, attributes_.{name}.size()));")
            else:
                code_lines.append(f"plugin_attributes_.push_back(nvinfer1::PluginField(\"{name}\", &attributes_.{name}, nvinfer1::PluginFieldType::{plugin_field_type}, sizeof({dtype})));")
        elif phase == "creator":
            if is_vector:
                code_lines.append(f"plugin_attributes_.push_back(nvinfer1::PluginField(\"{name}\"));")
            else:
                code_lines.append(f"plugin_attributes_.push_back(nvinfer1::PluginField(\"{name}\"));")
    return "\n".join(code_lines)

def render_template(plugin_instance: str, code_template: str) -> str:
    code_parts = parse_code_parts(plugin_instance)
    plugin_definition = {}
    for part_name, part in code_parts.items():
        if part.language.lower() == "python code":
            global_variables = {}
            exec(part.code, global_variables, global_variables)
            plugin_definition["attributes"] = global_variables["attributes"]
            plugin_definition["num_outputs"] = global_variables["num_outputs"]
            plugin_definition["plugin_name"] = global_variables["plugin_name"]
        elif part.language.lower() == "c++ code":
            if part_name in ["include headers", "global definitions"]:
                # part.code = pad_code_lines(part.code)
                pass
            elif part_name == "plugin member variables":
                part.code = pad_code_lines(part.code, 4)
            else:
                part.code = pad_code_lines(part.code, 4)

    code_template = code_template.replace("{{class_name}}", plugin_definition["plugin_name"])
    code_template = code_template.replace("{{value::num_outputs}}", str(plugin_definition["num_outputs"]))
    code_template = code_template.replace("{{definition::attribute_declarations}}", pad_code_lines(generate_plugin_attributes_declaration(plugin_definition["attributes"]), 4))

    code_lines_creator = generate_plugin_attributes_initialization(plugin_definition["attributes"], "creator")
    code_lines_plugin = generate_plugin_attributes_initialization(plugin_definition["attributes"], "plugin")
    code_template = code_template.replace("{{definition::initialize_plugin_attributes_creator}}", pad_code_lines(code_lines_creator, 8))
    code_template = code_template.replace("{{definition::initialize_plugin_attributes_plugin}}", pad_code_lines(code_lines_plugin, 8))
    code_template = code_template.replace("{{definition::attribute_validation}}", pad_code_lines(generate_plugin_attributes_validation(plugin_definition["attributes"]), 8))
    for part_name, part in code_parts.items():
        if part.language.lower() == "c++ code":
            code_template = code_template.replace(f"{{{{{part_name}}}}}", part.code)
        elif part.language.lower() == "cuda code":
            code_template = code_template.replace(f"{{{{enqueue CUDA kernels}}}}", part.code)
        elif part.language.lower() == "plain text":
            code_template = code_template.replace(f"{{{{{part_name}}}}}", part.code)
    return code_template

if __name__ == "__main__":
    # Render-only debug helper: compilation is handled by
    # perf_agent/plugin_compiler.py according to the plugin_compiler config.
    code = render_template(
        open("functions/temp.pluginv3", "r").read(),
        open("functions/plugin_v3_template.cu", "r").read(),
    )
    with open("functions/example.v3.cu", "w", encoding="utf-8") as f:
        f.write(code)
    print("rendered functions/example.v3.cu")
