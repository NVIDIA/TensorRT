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

"""Build the hierarchical node tree used for UI navigation from ONNX node names."""
import re


def _sort_children(children):
    """Alphabetical order, with branches listed before leaves.

    Args:
        children: List of {"label", "children", "nodes"} entry dicts.

    Returns:
        New list sorted so entries with non-empty children come first,
        alphabetically by label within each of the two groups.
    """
    children = sorted(children, key=lambda x: x["label"])
    return sorted(children, key=lambda x: len(x["children"]) != 0, reverse=True)


def convert_children(parent, key):
    """Recursively convert the children dict of parent[key] into a sorted list of labeled entries.

    Args:
        parent: Mapping that contains key.
        key: Key of the entry whose "children" dict is converted in place.

    Returns:
        None. parent[key]["children"] is replaced by a sorted list of
        {"label": "<segment> - N nodes", "children", "nodes"} dicts.
    """
    groups = parent[key]["children"]
    list_children = []
    for subkey in list(groups.keys()):
        convert_children(groups, subkey)
        num_nodes = len(groups[subkey]["nodes"])
        list_children.append({"label": subkey + " - " + str(num_nodes) + " nodes", "children": groups[subkey]["children"], "nodes": groups[subkey]["nodes"]})

    parent[key]["children"] = _sort_children(list_children)


def build_nodes_tree(model):
    """Group nodes by the `.`/`/`-separated segments of their names.

    Node ids are 1-based, matching the `idd` convention of dump_onnx.

    Args:
        model: onnx.ModelProto whose graph nodes are grouped; Constant nodes
            are skipped.

    Returns:
        Sorted list of tree entries {"label", "children", "nodes"} where each
        "nodes" list holds the 1-based ids of the nodes under that prefix.
    """
    nodes_tree = {'': {"children": {}, "nodes": []}}
    for inode, node in enumerate(model.graph.node):
        if node.op_type == "Constant":
            continue

        groups = nodes_tree['']
        segments = [seg for seg in re.split(r"\.|/", node.name)]
        while segments and segments[0] == "":
            segments.pop(0)
        while segments and segments[-1] == "":
            segments.pop()

        for prefix in segments:
            if prefix not in groups["children"]:
                groups["children"][prefix] = {"children": {}, "nodes": []}
            groups = groups["children"][prefix]
            groups["nodes"].append(inode + 1)

    convert_children(nodes_tree, '')
    return _sort_children(nodes_tree[""]["children"])
