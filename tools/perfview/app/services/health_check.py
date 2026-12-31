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

import onnx
import numpy as np
import os
import argparse
import fnmatch
import enum

class SeverityLevel(enum.Enum):
    """Issue severity, ordered LOW < MEDIUM < HIGH < CRITICAL."""
    LOW = 0
    MEDIUM = 1
    HIGH = 2
    CRITICAL = 3

class HealthChecker:
    """Static analyzer that scans an ONNX model for accuracy and performance issues.

    Issues are accumulated via log() keyed by issue type; node locations use
    1-based node ids matching the graph JSON "idd" convention.
    """

    ISSUE_FUNCTION_FLOAT_TENSOR_UNKNOWN_VALUE = "Function.FloatTensor.UnknownValue"
    ISSUE_FUNCTION_QDQ_UNKNOWN_VALUE = "Function.QDQ.UnknownValue"
    ISSUE_ACCURACY_FLOATTENSOR_OVERFLOW = "Accuracy.FloatTensor.Overflow"
    ISSUE_ACCURACY_QDQ_SCALE_OVERFLOW = "Accuracy.QDQ.ScaleOverflow"
    ISSUE_ACCURACY_QDQ_SCALE_UNDERFLOW = "Accuracy.QDQ.ScaleUnderflow"
    ISSUE_ACCURACY_QDQ_SCALE_ZERO = "Accuracy.QDQ.ScaleZero"
    ISSUE_ACCURACY_UNFUSED_BN = "Accuracy.UnfusedBN"
    ISSUE_PERFORMANCE_PREBN_CANNOT_BE_FUSED = "Performance.PreBN.CannotBeFused"
    ISSUE_PERFORMANCE_DANGLING_BN = "Performance.DanglingBN"
    ISSUE_PERFORMANCE_USE_GROUP_CONV = "Performance.UseGroupConv"
    ISSUE_ACCURACY_BN_RUNNING_VARS_OVERFLOW = "Accuracy.BN.RunningVarsOverflow"
    ISSUE_PERFORMANCE_QDQ_SCALE_MISMATCH = "Performance.QDQ.ScaleMismatch"
    ISSUE_PERFORMANCE_QDQ_GRIDSAMPLE_INPUT_SHOULD_BE_HWC8 = "Performance.QDQ.GridSampleInputShouldBeHWC8"
    ISSUE_PERFORMANCE_QDQ_GRIDSAMPLE_INPUT_SHOULD_BE_CONV = "Performance.QDQ.GridSampleInputShouldBeConv"
    ISSUE_PERFORMANCE_QDQ_DANGLING_QDQ = "Performance.QDQ.DanglingQDQ"
    ISSUE_PERFORMANCE_REFORMAT_COPY = "Performance.ReformatCopy"
    ISSUE_PERFORMANCE_REFORMAT = "Performance.Reformat"
    all_issue_types = [
        ISSUE_FUNCTION_FLOAT_TENSOR_UNKNOWN_VALUE,
        ISSUE_FUNCTION_QDQ_UNKNOWN_VALUE,
        ISSUE_ACCURACY_FLOATTENSOR_OVERFLOW,
        ISSUE_ACCURACY_QDQ_SCALE_OVERFLOW,
        ISSUE_ACCURACY_QDQ_SCALE_UNDERFLOW,
        ISSUE_ACCURACY_QDQ_SCALE_ZERO,
        ISSUE_ACCURACY_UNFUSED_BN,
        ISSUE_PERFORMANCE_PREBN_CANNOT_BE_FUSED,
        ISSUE_PERFORMANCE_DANGLING_BN,
        ISSUE_PERFORMANCE_USE_GROUP_CONV,
        ISSUE_ACCURACY_BN_RUNNING_VARS_OVERFLOW,
        ISSUE_PERFORMANCE_QDQ_SCALE_MISMATCH,
        ISSUE_PERFORMANCE_QDQ_GRIDSAMPLE_INPUT_SHOULD_BE_HWC8,
        ISSUE_PERFORMANCE_QDQ_GRIDSAMPLE_INPUT_SHOULD_BE_CONV,
        ISSUE_PERFORMANCE_QDQ_DANGLING_QDQ,
        ISSUE_PERFORMANCE_REFORMAT_COPY,
        ISSUE_PERFORMANCE_REFORMAT,
    ]

    allow_penetrate_nodes = set(["QuantizeLinear", "DequantizeLinear", "Concat", "Split", "Slice", "Squeeze", "Unsqueeze", "Reshape", "Transpose", "Resize", "Gather", "Scatter", "Max", "ReduceMax", "TopK", "Flatten", "Pad", "Cast", "Identity"])

    def __init__(self, model, layers=None, profile=None, float_limit=10000, qscale_limit=1000, qscale_underflow_limit=1e-5, title=""):
        """Index the model's tensor producers/consumers and constant protos.

        Args:
            model: onnx.ModelProto to analyze.
            layers: Optional engine layers info (stored; not used by the checks).
            profile: Optional profiling info (stored; not used by the checks).
            float_limit: Threshold above which float tensor values are flagged
                as overflow.
            qscale_limit: Threshold above which quantization scales are flagged
                as overflow.
            qscale_underflow_limit: Threshold below which quantization scales
                are flagged as underflow.
            title: Label used in printed reports.
        """
        self.float_limit = float_limit
        self.qscale_limit = qscale_limit
        self.qscale_underflow_limit = qscale_underflow_limit
        self.model = model
        self.layers = layers
        self.profile = profile
        self.title = title
        self.issues = {}
        self.consumers = {}
        self.producers = {}
        # Weights are decoded lazily in get_tensor_value: decoding every
        # initializer up front doubles peak memory and crashes on models with
        # external data (the server loads protos with load_external_data=False).
        self.initializer_protos = {init.name: init for init in model.graph.initializer}
        self._decoded_tensors = {}
        for i, node in enumerate(model.graph.node):
            if node.op_type == "Constant":
                self.initializer_protos[node.output[0]] = node.attribute[0].t
                continue

            for input in node.input:
                if input not in self.consumers:
                    self.consumers[input] = []
                self.consumers[input].append([i + 1, node])

            for output in node.output:
                if output not in self.producers:
                    self.producers[output] = []
                self.producers[output].append([i + 1, node])

    def is_penetration_node(self, node):
        """Whether a node lets quantization scales pass through unchanged (e.g. reshapes, nearest Resize, float Cast).

        Args:
            node: NodeProto to classify; Resize only qualifies in "nearest"
                mode and Cast only when targeting FLOAT/FLOAT16.

        Returns:
            True when the node's op type is in allow_penetrate_nodes (and any
            mode restrictions pass), False otherwise.
        """
        if node.op_type == "Resize":
            for attr in node.attribute:
                if attr.name == "mode":
                    if attr.s != b"nearest":
                        return False
        elif node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to":
                    if attr.i not in [onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16]:
                        return False

        return node.op_type in self.allow_penetrate_nodes

    def same_scales_partition_iterative(self, tensor, subgraph, qdq_set, iter_tensor_map, model_io_set):
        """Flood-fill from tensor through penetration nodes, collecting the same-scale partition.

        Appends visited tensors to subgraph, adds Q/DQ node ids (1-based) to
        qdq_set and encountered model IO tensors to model_io_set; iter_tensor_map
        tracks tensors already visited across calls.

        Args:
            tensor: Tensor name to start the flood fill from.
            subgraph: List that visited tensor names are appended to.
            qdq_set: Set receiving 1-based ids of Q/DQ nodes in the partition.
            iter_tensor_map: Set of tensor names already visited (shared
                across calls; updated in place).
            model_io_set: Set receiving names of model IO tensors reached.

        Returns:
            None. All results are accumulated in the mutable arguments.
        """
        # Explicit stack: the recursive version overflowed on long Q/DQ chains.
        stack = [tensor]
        while stack:
            tensor = stack.pop()
            if tensor in iter_tensor_map or tensor is None or tensor == "":
                continue

            if self.is_constant(tensor):
                continue

            if self.is_model_io(tensor):
                model_io_set.add(tensor)

            iter_tensor_map.add(tensor)
            subgraph.append(tensor)
            neighbor_tensors = []
            for i, node in self.consumer(tensor, None) + self.producer(tensor, None):
                if not self.is_penetration_node(node):
                    continue

                if node.op_type in ["QuantizeLinear", "DequantizeLinear"]:
                    qdq_set.add(i)

                neighbor_tensors.extend(node.input)
                neighbor_tensors.extend(node.output)

            # Reverse push keeps the original depth-first visit order.
            stack.extend(reversed(neighbor_tensors))

    def find_QDQ_penetration_subgraphs(self):
        """Find same-scale partitions whose scalar Q/DQ scales disagree.

        Returns a list of [tensor_names, scales, qdq_node_ids] triples with
        1-based node ids; partitions touching model IO tensors are skipped.

        Unknown scales are logged as issues; per-channel (non-scalar) scales
        are excluded from the comparison.

        Returns:
            List of [tensor_names, scales, qdq_node_ids] triples, one per
            partition whose scalar Q/DQ scales are not all equal.
        """
        iter_tensor_map = set(self.initializer_protos.keys())
        subgraphs = []
        for i, node in enumerate(self.model.graph.node):   
            if node.op_type in ["QuantizeLinear", "DequantizeLinear"]:
                subgraph = []
                model_io_set = set()
                qdq_set = set([i + 1])
                for input in node.input:
                    self.same_scales_partition_iterative(input, subgraph, qdq_set, iter_tensor_map, model_io_set)

                for output in node.output:
                    self.same_scales_partition_iterative(output, subgraph, qdq_set, iter_tensor_map, model_io_set)

                if len(model_io_set) > 0:
                    # print(f"A QDQ penetration subgraph is found, but it contains model IO tensors: {model_io_set}")
                    continue

                major_scale = None
                has_mismatch_scale = False
                scales = []
                qdq_node_ids = []
                for node_id in qdq_set:
                    local_node = self.model.graph.node[node_id - 1]
                    if local_node.op_type in ["QuantizeLinear", "DequantizeLinear"] and len(local_node.attribute) == 0:
                        scale = self.get_tensor_value(local_node.input[1])
                        if scale is None:
                            self.log(type=HealthChecker.ISSUE_FUNCTION_QDQ_UNKNOWN_VALUE, severity=SeverityLevel.CRITICAL, location=local_node.input[1], location_type="tensor", message=f"scale for {local_node.input[1]} is not found")
                            continue

                        if scale.size != 1:
                            # Per-channel scales cannot participate in the
                            # same-scalar-scale comparison (and used to crash here).
                            continue

                        qdq_node_ids.append(node_id)
                        scale = scale.item()
                        scales.append(scale)
                        if major_scale is None:
                            major_scale = scale
                        elif major_scale != scale:
                            has_mismatch_scale = True
                if has_mismatch_scale:
                    subgraphs.append([subgraph, scales, qdq_node_ids])
        return subgraphs

    def is_model_io(self, tensor_name):
        """Whether the tensor is a model input or output (non-constant with no producer or no consumer).

        Args:
            tensor_name: Name of the tensor to classify.

        Returns:
            True when the tensor is not a constant and has no producer or no
            consumer, False otherwise.
        """
        return not self.is_constant(tensor_name) and (len(self.consumer(tensor_name, None)) == 0 or len(self.producer(tensor_name, None)) == 0)

    def is_constant(self, tensor_name):
        """Whether the tensor is an initializer or the output of a Constant node.

        Args:
            tensor_name: Name of the tensor to classify.

        Returns:
            True when the tensor has a constant proto recorded, False otherwise.
        """
        return tensor_name in self.initializer_protos

    def producer(self, name, i=0):
        """The i-th producer node of tensor name (None if absent); with i=None, the full [node_id, node] list.

        Args:
            name: Tensor name to look up.
            i: Producer index, or None to get all producers.

        Returns:
            The i-th producer NodeProto (None when there are fewer producers),
            or the full list of [1-based node_id, NodeProto] pairs when i is None.
        """
        ps = self.producers.get(name, [])
        return (ps[i][1] if i < len(ps) else None) if i is not None else ps

    def consumer(self, name, i=0):
        """The i-th consumer node of tensor name (None if absent); with i=None, the full [node_id, node] list.

        Args:
            name: Tensor name to look up.
            i: Consumer index, or None to get all consumers.

        Returns:
            The i-th consumer NodeProto (None when there are fewer consumers),
            or the full list of [1-based node_id, NodeProto] pairs when i is None.
        """
        cs = self.consumers.get(name, [])
        return (cs[i][1] if i < len(cs) else None) if i is not None else cs

    def get_tensor_value(self, name):
        """Decode (and cache) the constant value of tensor name; None if unknown or stored externally.

        Args:
            name: Tensor name whose constant value is requested.

        Returns:
            The decoded numpy array, or None when the tensor is not a known
            constant or its data is stored externally.
        """
        if name in self._decoded_tensors:
            return self._decoded_tensors[name]

        proto = self.initializer_protos.get(name)
        value = None
        if proto is not None and proto.data_location != onnx.TensorProto.DataLocation.EXTERNAL:
            value = onnx.numpy_helper.to_array(proto)
        self._decoded_tensors[name] = value
        return value

    def log(self, **options):
        """Record an issue, normalizing location to a list and severity to its name string.

        Expects type, severity (SeverityLevel), location, location_type and
        message keyword arguments; issues are grouped by type in self.issues.

        Args:
            **options: Issue fields: type (issue type string), severity
                (SeverityLevel, stored as its name), location (node id(s) or
                tensor name, normalized to a list), location_type and message.

        Returns:
            None.
        """
        type = options["type"]
        location = options["location"]
        if not isinstance(location, list):
            location = [location]

        options["severity"] = options["severity"].name
        options["location"] = location
        if type not in self.issues:
            self.issues[type] = []
        self.issues[type].append(options)

    @staticmethod
    def get_filtered_types(filter=[])->set:
        """Expand fnmatch patterns into the matching issue types (all types when filter is empty).

        Args:
            filter: List of fnmatch patterns (e.g. "Accuracy.*"); empty selects
                every known issue type.

        Returns:
            Set of matching issue type strings.
        """
        if len(filter) == 0:
            return set(HealthChecker.all_issue_types)

        filtered_types = set()
        for type in HealthChecker.all_issue_types:
            for f in filter:
                if fnmatch.fnmatch(type, f):
                    filtered_types.add(type)
                    break
        return filtered_types

    def print_issues(self, filtered_types, summary_only=False):
        """Print a report of the collected issues restricted to filtered_types (details unless summary_only).

        Args:
            filtered_types: Set of issue type strings to include.
            summary_only: When True, print only the per-type counts and skip
                the detailed issue listing.

        Returns:
            None.
        """
        filtered_issues = {}
        for type, issues in self.issues.items():
            if type in filtered_types:
                filtered_issues[type] = issues

        total_issues = sum([len(issues) for issues in filtered_issues.values()])
        print(f">=================================== [{self.title}] Analysis Report: {total_issues} Issues Detected =====================================<")
        print(f"  [{self.title}] Total Issues Identified: {total_issues}")
        for type, issues in filtered_issues.items():
            print(f"     {type}: {len(issues)} issues")
        print(f">==============================================================================================================<")

        if summary_only:
            return

        for type, issues in filtered_issues.items():
            print(f"============================== [{self.title}] {type} - {len(issues)} Issues ===================================")
            for i, issue in enumerate(issues):
                print(f"--> {i+1}. {issue}")
            print("==========================================================================================================")

    def check_float_tensor(self, name, node_id, severity):
        """Log an overflow issue when the float tensor exceeds float_limit; returns False on overflow.

        Args:
            name: Tensor name whose constant value is checked.
            node_id: 1-based node id (or list of ids) used as the issue location.
            severity: SeverityLevel assigned to a logged issue.

        Returns:
            False when an overflow is found, True when the check passes, and
            None when the tensor has no known value (an unknown-value issue is
            logged instead).
        """
        tensor = self.get_tensor_value(name)
        if tensor is None:
            self.log(type=HealthChecker.ISSUE_FUNCTION_FLOAT_TENSOR_UNKNOWN_VALUE, severity=severity, location=node_id, location_type="tensor_locate_to_node", message=f"Tensor {name} has no value assigned")
            return

        if tensor.dtype in [np.float32, np.float64, np.float16]:
            mask = tensor > self.float_limit
            if mask.any():
                selected_values = -np.sort(-tensor[mask])[:5]
                shape = 'x'.join(map(str, tensor.shape))
                self.log(type=HealthChecker.ISSUE_ACCURACY_FLOATTENSOR_OVERFLOW, severity=severity, location=node_id, location_type="tensor_locate_to_node", message=f"Float Tensor [shape={shape}] contains values {selected_values} exceeding the float limit of {self.float_limit}: {name}")
                return False
        return True
    
    def check_qscale(self, name, node_id):
        """Log overflow/underflow/zero issues for a quantization scale tensor; returns False on any issue.

        Args:
            name: Scale tensor name whose constant value is checked.
            node_id: 1-based node id used as the issue location.

        Returns:
            False when an overflow/underflow/zero issue is found, True when
            the check passes, and None when the tensor has no known value (an
            unknown-value issue is logged instead).
        """
        tensor = self.get_tensor_value(name)
        if tensor is None:
            self.log(type=HealthChecker.ISSUE_FUNCTION_QDQ_UNKNOWN_VALUE, severity=SeverityLevel.CRITICAL, location=node_id, location_type="tensor_locate_to_node", message=f"Tensor {name} has no value assigned")
            return

        if tensor.dtype in [np.float32, np.float64, np.float16]:
            mask = tensor > self.qscale_limit
            if mask.any():
                masked_value = tensor[mask]
                num_masked_values = len(masked_value)
                selected_values = -np.sort(-masked_value)[:5]
                self.log(type=HealthChecker.ISSUE_ACCURACY_QDQ_SCALE_OVERFLOW, severity=SeverityLevel.CRITICAL, location=node_id, location_type="tensor_locate_to_node", message=f"Quantization scale contains {num_masked_values} values [{selected_values}] exceeding the scale limit of {self.qscale_limit}: {name}")
                return False
            
            mask = tensor < self.qscale_underflow_limit
            if mask.any():
                masked_value = tensor[mask]
                num_masked_values = len(masked_value)
                selected_values = np.sort(masked_value)[:5]
                self.log(type=HealthChecker.ISSUE_ACCURACY_QDQ_SCALE_UNDERFLOW, severity=SeverityLevel.LOW, location=node_id, location_type="tensor_locate_to_node", message=f"Quantization scale contains {num_masked_values} values [{selected_values}] below the underflow limit of {self.qscale_underflow_limit}: {name}")
                return False
            
            mask = tensor == 0
            if mask.any():
                self.log(type=HealthChecker.ISSUE_ACCURACY_QDQ_SCALE_ZERO, severity=SeverityLevel.CRITICAL, location=node_id, location_type="tensor_locate_to_node", message=f"Quantization scale contains {int(mask.sum())} zero values: {name}")
                return False
        return True
    
    def check_bn(self, node, node_id):
        """Log fusion and running-variance issues for a BatchNormalization node.

        Non-BatchNormalization nodes are ignored.

        Args:
            node: NodeProto to check.
            node_id: 1-based node id used as the issue location.

        Returns:
            None.
        """
        if node.op_type == "BatchNormalization":
            # self.log(type=HealthChecker.ISSUE_ACCURACY_UNFUSED_BN, location=node_id, location_type="node", message=f"Unfused BatchNormalization may lead to accuracy degradation: {node.name}")

            producer = self.producer(node.input[0])
            if producer is not None and producer.op_type not in ["Conv", "ConvTranspose", "Gemm"]:
                consumer = self.consumer(node.output[0])
                if consumer is not None:
                    if consumer.op_type in ["Conv", "ConvTranspose"]:
                        for attr in consumer.attribute:
                            if attr.name == "pads" and (attr.ints[-1] != 0 or attr.ints[-2] != 0):
                                self.log(type=HealthChecker.ISSUE_PERFORMANCE_PREBN_CANNOT_BE_FUSED, severity=SeverityLevel.LOW, location=node_id, location_type="node", message=f"Pre-BN can only be fused with {consumer.op_type} when using zero padding. Current padding: {attr.ints}: {node.name}")
                                break
                    else:
                        self.log(type=HealthChecker.ISSUE_PERFORMANCE_DANGLING_BN, severity=SeverityLevel.MEDIUM, location=node_id, location_type="node", message=f"Dangling BatchNormalization may impact performance: {node.name}")

            if len(node.input) > 4:
                running_vars = self.get_tensor_value(node.input[4])
                if running_vars is not None:
                    mask = running_vars > self.float_limit
                    if mask.any():
                        selected_values = -np.sort(-running_vars[mask])[:5]
                        self.log(type=HealthChecker.ISSUE_ACCURACY_BN_RUNNING_VARS_OVERFLOW, severity=SeverityLevel.CRITICAL, location=node_id, location_type="node", message=f"BatchNormalization running_vars contains values {selected_values} exceeding the float limit of {self.float_limit}: {node.name}")
    
    def check_gridsample(self, node, node_id):
        """Log layout/producer issues for a GridSample node.

        Non-GridSample nodes are ignored.

        Args:
            node: NodeProto to check.
            node_id: 1-based node id used as the issue location.

        Returns:
            None.
        """
        if node.op_type == "GridSample":
            producer = self.producer(node.input[0])
            if producer is None:
                self.log(type=HealthChecker.ISSUE_PERFORMANCE_QDQ_GRIDSAMPLE_INPUT_SHOULD_BE_HWC8, severity=SeverityLevel.MEDIUM, location=node_id, location_type="node", message=f"GridSample input should be a fp16:HWC8 tensor: {node.name}")
                return

            if producer.op_type not in ["Conv", "ConvTranspose"]:
                self.log(type=HealthChecker.ISSUE_PERFORMANCE_QDQ_GRIDSAMPLE_INPUT_SHOULD_BE_CONV, severity=SeverityLevel.MEDIUM, location=node_id, location_type="node", message=f"GridSample input should be produced by Conv or ConvTranspose operation: {node.name}")
                return
            
    def check_group_conv(self, node, node_id):
        """Log a performance issue for grouped Conv/ConvTranspose nodes.

        Nodes of other op types are ignored.

        Args:
            node: NodeProto to check; flagged when its "group" attribute is > 1.
            node_id: 1-based node id used as the issue location.

        Returns:
            None.
        """
        if node.op_type in ["Conv", "ConvTranspose"]:
            for attr in node.attribute:
                if attr.name == "group":
                    if attr.i > 1:
                        self.log(type=HealthChecker.ISSUE_PERFORMANCE_USE_GROUP_CONV, severity=SeverityLevel.MEDIUM, location=node_id, location_type="node", message=f"Convolution with group size {attr.i} may impact performance: {node.name}")

    def check_all(self):
        """Run every check over the model.

        Checks Constant outputs and initializers for float overflow, Q/DQ
        scales, BatchNormalization, GridSample and grouped convolutions, plus
        Q/DQ penetration subgraphs with mismatched scales.

        Returns:
            A flat list of issue dicts (type, severity, location,
            location_type, message) sorted by decreasing severity.
        """
        for i, node in enumerate(self.model.graph.node):
            node_id = i + 1
            if node.op_type == "Constant":
                self.check_float_tensor(node.output[0], node_id, SeverityLevel.CRITICAL)

        for init in self.model.graph.initializer:
            self.check_float_tensor(init.name, [node_id for node_id, node in self.consumers.get(init.name, [])], SeverityLevel.CRITICAL)

        for i, node in enumerate(self.model.graph.node):
            node_id = i + 1
            if node.op_type in ["QuantizeLinear", "DequantizeLinear"]:
                self.check_qscale(node.input[1], node_id)

            self.check_bn(node, node_id)
            self.check_gridsample(node, node_id)
            self.check_group_conv(node, node_id)

        subgraphs = self.find_QDQ_penetration_subgraphs()
        if len(subgraphs) > 0:
            for subgraph, scales, qdq_node_ids in subgraphs:
                # node_names = [self.model.graph.node[i - 1].name for i in qdq_node_ids]
                message = f"Found a QDQ penetration subgraph with different scales: {len(qdq_node_ids)} nodes, Scales[min={min(scales)}, max={max(scales)}]: {scales}"
                self.log(type=HealthChecker.ISSUE_PERFORMANCE_QDQ_SCALE_MISMATCH, severity=SeverityLevel.HIGH, location=qdq_node_ids, location_type="subgraph", message=message)
        
        seq_issues = []
        for type, issues in self.issues.items():
            for issue in issues:
                seq_issues.append({
                    "type": type,
                    "severity": issue["severity"],
                    "location": issue["location"],
                    "location_type": issue["location_type"],
                    "message": issue["message"],
                })

        seq_issues = sorted(seq_issues, key=lambda x: SeverityLevel[x["severity"]].value, reverse=True)
        return seq_issues

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=str)
    parser.add_argument("--layers", type=str)
    parser.add_argument("--profile", type=str)
    parser.add_argument("--float-limit", type=float, default=10000)
    parser.add_argument("--qscale-limit", type=float, default=1000)
    parser.add_argument("--qscale-underflow-limit", type=float, default=1e-5)
    parser.add_argument("--summary", action="store_true", help="Display summary only, without detailed information")
    parser.add_argument("--filter", nargs='+', default=[], help=f"Filter issue types, e.g. --filter Accuracy.FloatTensor.Overflow. Available types: {HealthChecker.all_issue_types}")
    args = parser.parse_args()

    filtered_types = HealthChecker.get_filtered_types(args.filter)
    model_name = os.path.splitext(os.path.basename(args.model))[0]
    print(f"Analyzing ONNX model '{model_name}' with {len(filtered_types)} issue types: {filtered_types}")
    model = onnx.load(args.model)
    checker = HealthChecker(model, args.layers, args.profile, args.float_limit, args.qscale_limit, args.qscale_underflow_limit, model_name)
    checker.check_all()
    checker.print_issues(filtered_types, args.summary)
