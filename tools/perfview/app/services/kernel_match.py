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

import copy
from collections import OrderedDict

class KernelCompareReport:
    """Matches kernels between two engine profiles through their shared source ONNX layers."""

    CRITICAL_ONNX = {
        "AveragePool",
        "BatchNormalization",
        "Conv",
        "DeConv",
        "ConvTranspose",
        "DeformConv",
        "Gemm",
        "GlobalAveragePool",
        "GlobalLpPool",
        "GlobalMaxPool",
        "GroupNormalization",
        "InstanceNormalization",
        "LayerNormalization",
        "ReduceMean",
        "LpNormalization",
        "LpPool",
        "MatMul",
        "MaxPool",
        "MeanVarianceNormalization",
        "Resize",
        "Softmax",
        "Upsample",
    }

    CRITICAL_KERNEL = {
        "correlation",
        "CaskGemmConvolution",
        "conv_act_pool",
        "deconv",
        "CaskConvActPool",
        "gemm",
        "fusion",
        "CaskConvolution",
        "maxpool",
        "avgpool",
        "CaskPooling",
        "CaskSoftMaxV2",
    }

    def __init__(self):
        """Initialize the report with an empty match_results OrderedDict."""
        self.match_results = OrderedDict()

    def create_match_report(
        self,
        layer_name_type_mapping,
        name_a,
        graph_a,
        profile_a,
        name_b,
        graph_b,
        profile_b,
    ):
        """Preprocess both sides and match them; returns the group dict from match().

        Args:
            layer_name_type_mapping: Dict mapping ONNX layer names to op types
                (used to flag critical source layers).
            name_a: Display name of side A (column key in the result).
            graph_a: Engine graph dict of side A with a "Layers" kernel list.
            profile_a: Dict mapping kernel names of side A to profile dicts.
            name_b: Display name of side B (column key in the result).
            graph_b: Engine graph dict of side B with a "Layers" kernel list.
            profile_b: Dict mapping kernel names of side B to profile dicts.

        Returns:
            OrderedDict mapping group index to {name_a: [kernels],
            name_b: [kernels]}, as produced by match().
        """
        kernelinfo_a = self.preprocess_kernelinfo(layer_name_type_mapping, graph_a, profile_a)
        kernelinfo_b = self.preprocess_kernelinfo(layer_name_type_mapping, graph_b, profile_b)
        match_result = self.match(name_a, kernelinfo_a, name_b, kernelinfo_b)
        return match_result

    @staticmethod
    def match(name_a, kernelinfo_a, name_b, kernelinfo_b):
        """Group kernels of both sides that share source ONNX layers via union-find.

        Critical kernels anchor the groups: non-critical kernels only merge
        into groups without a critical connection yet.

        Args:
            name_a: Display name of side A (column key in the result).
            kernelinfo_a: Preprocessed kernel dicts of side A (from
                preprocess_kernelinfo); each gets a "group_idx" field and its
                source_onnx/source_critical_onnx sets converted to lists.
            name_b: Display name of side B (column key in the result).
            kernelinfo_b: Preprocessed kernel dicts of side B, mutated the
                same way.

        Returns:
            OrderedDict mapping group index to {name_a: [kernels], name_b: [kernels]}.
        """
        # the following implements a regular "union find set" algorithm
        union_idx = [*range(len(kernelinfo_a) + len(kernelinfo_b))]
        union_has_critical_kernel = [
            l["is_critical_kernel"] for l in kernelinfo_a + kernelinfo_b
        ]

        def find_root(a):
            """Find the union-find root of index a with path compression.

            Args:
                a: Flat kernel index into the combined a+b index space.

            Returns:
                The root index of a's group.
            """
            # iterative two-pass path compression: no recursion limit on big graphs
            root = a
            while union_idx[root] != root:
                root = union_idx[root]
            while union_idx[a] != root:
                union_idx[a], a = root, union_idx[a]
            return root

        def ufs_merge(a, b):
            """Merge the groups of indices a and b under the smaller root.

            The merged root's critical flag becomes the OR of both groups'
            flags.

            Args:
                a: Flat kernel index into the combined a+b index space.
                b: Flat kernel index into the combined a+b index space.

            Returns:
                None.
            """
            root_a = find_root(a)
            root_b = find_root(b)
            common_root = min(root_a, root_b)
            union_idx[root_a] = common_root
            union_idx[root_b] = common_root
            union_has_critical_kernel[common_root] = (
                union_has_critical_kernel[root_b] or union_has_critical_kernel[root_a]
            )

        def build_name_index(kernels, key):
            """onnx name -> sorted kernel indices; avoids the all-pairs scans.

            Args:
                kernels: List of preprocessed kernel dicts.
                key: Name-set field to index ("source_onnx" or
                    "source_critical_onnx").

            Returns:
                Dict mapping each ONNX name to the list of local kernel
                indices containing it (increasing order).
            """
            index = {}
            for i, kernel in enumerate(kernels):
                for name in kernel[key]:
                    index.setdefault(name, []).append(i)
            return index

        def candidates(names, index):
            """Collect the kernel indices whose name sets intersect names.

            Args:
                names: Iterable of ONNX layer names to look up.
                index: Name index built by build_name_index.

            Returns:
                Sorted list of the matching local kernel indices.
            """
            found = set()
            for name in names:
                found.update(index.get(name, ()))
            return sorted(found)

        # Pairs whose name sets do not intersect are no-ops in the original
        # all-pairs loops, so iterating only the intersecting candidates (in the
        # same increasing index order) produces identical groups.
        index_a = build_name_index(kernelinfo_a, "source_onnx")
        index_b = build_name_index(kernelinfo_b, "source_onnx")
        index_b_critical = build_name_index(kernelinfo_b, "source_critical_onnx")

        for kernels, idx_offset, index in (kernelinfo_a, 0, index_a), (kernelinfo_b, len(kernelinfo_a), index_b):
            for critical_kernel_idx, critical_kernel in enumerate(kernels):
                if not critical_kernel["is_critical_kernel"]:
                    continue
                names = critical_kernel["source_critical_onnx"]
                critical_kernel_idx = critical_kernel_idx + idx_offset
                for kernel_idx in candidates(names, index):
                    kernel = kernels[kernel_idx]
                    kernel_idx = kernel_idx + idx_offset
                    if critical_kernel_idx == kernel_idx:
                        continue
                    has_critical_connection = union_has_critical_kernel[
                        find_root(kernel_idx)
                    ]
                    is_critical = kernel["is_critical_kernel"]
                    if has_critical_connection:
                        if is_critical:
                            ufs_merge(critical_kernel_idx, kernel_idx)
                    else:
                        ufs_merge(critical_kernel_idx, kernel_idx)

        for a_idx, kernel_a in enumerate(kernelinfo_a):
            if not kernel_a["is_critical_kernel"]:
                continue
            for b_idx in candidates(kernel_a["source_critical_onnx"], index_b_critical):
                kernel_b = kernelinfo_b[b_idx]
                if kernel_b["is_critical_kernel"]:
                    ufs_merge(a_idx, b_idx + len(kernelinfo_a))

        for a_idx, kernel_a in enumerate(kernelinfo_a):
            for b_idx in candidates(kernel_a["source_onnx"], index_b):
                kernel_b = kernelinfo_b[b_idx]
                b_idx = b_idx + len(kernelinfo_a)
                if kernel_a["is_critical_kernel"] and kernel_b["is_critical_kernel"]:
                    continue
                a_has_critical_connection = union_has_critical_kernel[find_root(a_idx)]
                b_has_critical_connection = union_has_critical_kernel[find_root(b_idx)]
                if a_has_critical_connection and b_has_critical_connection:
                    continue
                ufs_merge(a_idx, b_idx)

        groups = OrderedDict()
        for a_idx, kernel_a in enumerate(kernelinfo_a):
            kernel_a["group_idx"] = find_root(a_idx)
            if kernel_a["group_idx"] not in groups:
                groups[kernel_a["group_idx"]] = OrderedDict(
                    [(name_a, []), (name_b, [])]
                )
            groups[kernel_a["group_idx"]][name_a].append(kernel_a)
        for b_idx, kernel_b in enumerate(kernelinfo_b):
            kernel_b["group_idx"] = find_root(len(kernelinfo_a) + b_idx)
            if kernel_b["group_idx"] not in groups:
                groups[kernel_b["group_idx"]] = OrderedDict(
                    [(name_a, []), (name_b, [])]
                )
            groups[kernel_b["group_idx"]][name_b].append(kernel_b)

        for key in groups:
            for column in groups[key]:
                items = groups[key][column]
                for row in items:
                    row["source_onnx"] = list(row["source_onnx"])
                    row["source_critical_onnx"] = list(row["source_critical_onnx"])

        return groups

    @classmethod
    def is_critical_onnx(cls, op_type):
        """Whether the ONNX op type counts as a compute-heavy anchor for matching.

        Args:
            op_type: ONNX operator type string (e.g. "Conv").

        Returns:
            True when op_type is in CRITICAL_ONNX, False otherwise.
        """
        return op_type in cls.CRITICAL_ONNX

    @classmethod
    def is_critical_kernel(cls, kernel):
        """Whether a kernel dict counts as critical, by LayerType or known kgen tactic patterns.

        Args:
            kernel: Kernel dict with a "LayerType" key and an optional
                "TacticName" key (checked for _mha/MaxSubExp/Mea/Iot patterns
                when LayerType is "kgen").

        Returns:
            True when the kernel is considered critical, False otherwise.
        """
        if kernel["LayerType"] in cls.CRITICAL_KERNEL:
            return True
        if kernel["LayerType"] == "kgen":
            tactic = kernel.get("TacticName", "")
            if "_mha" in tactic:
                return True
            if "MaxSubExp" in tactic:
                return True
            if "Mea" in tactic:
                return True
            if "Iot" in tactic:
                return True
        return False

    @classmethod
    def preprocess_kernelinfo(cls, layer_name_type_mapping, graph, profile):
        """Copy graph["Layers"] and annotate each kernel with source_onnx,
        source_critical_onnx, profile and is_critical_kernel fields.

        Args:
            layer_name_type_mapping: Dict mapping ONNX layer names to op types;
                unknown names default to "Identity" (non-critical).
            graph: Engine graph dict with a "Layers" list of kernel dicts.
            profile: Dict mapping kernel names to profile dicts; used when a
                kernel has no "profile" field yet.

        Returns:
            List of shallow-copied kernel dicts with source_onnx and
            source_critical_onnx as sets, plus profile and is_critical_kernel.
        """
        kernelinfo = []
        for kernel in graph["Layers"]:
            new_kernel = copy.copy(kernel)
            source_onnx = new_kernel.get("ONNXNames", [])
            new_kernel["source_onnx"] = set(source_onnx)
            critical_onnx = [
                l for l in source_onnx if cls.is_critical_onnx(layer_name_type_mapping.get(l, "Identity"))
            ]
            new_kernel["source_critical_onnx"] = set(critical_onnx)
            if "profile" not in new_kernel:
                new_kernel["profile"] = profile.get(kernel["Name"], {})
            new_kernel["is_critical_kernel"] = cls.is_critical_kernel(new_kernel)
            kernelinfo.append(new_kernel)
        return kernelinfo

def generate_kernel_match_report(layer_name_type_mapping, name_a, layers_a, profile_a, name_b, layers_b, profile_b, saved_json):
    """Build the kernel match report and store it under saved_json["kernel_match"].

    Raises on failure so callers can report the actual cause.

    Args:
        layer_name_type_mapping: Dict mapping ONNX layer names to op types.
        name_a: Display name of side A (column key in the report).
        layers_a: Engine graph dict of side A with a "Layers" kernel list.
        profile_a: Dict mapping kernel names of side A to profile dicts.
        name_b: Display name of side B (column key in the report).
        layers_b: Engine graph dict of side B with a "Layers" kernel list.
        profile_b: Dict mapping kernel names of side B to profile dicts.
        saved_json: Dict that receives the report under "kernel_match".

    Returns:
        True on success.
    """
    kcr = KernelCompareReport()
    report = kcr.create_match_report(
        layer_name_type_mapping=layer_name_type_mapping,
        name_a=name_a,
        graph_a=layers_a,
        profile_a=profile_a,
        name_b=name_b,
        graph_b=layers_b,
        profile_b=profile_b,
    )
    saved_json["kernel_match"] = report
    return True
