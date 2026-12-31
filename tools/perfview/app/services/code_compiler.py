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

import ast
import contextlib
import sys
import threading
import traceback
from io import StringIO

import ml_dtypes
import numpy as np
import onnx  # 1.17.0  old
import onnx.helper as helper
import onnx.numpy_helper as np_helper
import onnx.shape_inference
import gc

# ---------------------------------------------------------------------------
# Dtype mappings
# ---------------------------------------------------------------------------

NUMPY_DTYPE_CONVERTERS = {
    "float16": lambda x: x.astype(np.float16),
    "float32": lambda x: x.astype(np.float32),
    "float64": lambda x: x.astype(np.float64),
    "bfloat16": lambda x: x.astype(ml_dtypes.bfloat16),
    "int8": lambda x: x.astype(np.int8),
    "uint8": lambda x: x.astype(np.uint8),
    "int32": lambda x: x.astype(np.int32),
    "int64": lambda x: x.astype(np.int64),
    "bool": lambda x: x.astype(np.bool_),
    "float8e4m3fn": lambda x: (
        x.astype(ml_dtypes.float8_e4m3fn)
    ),
    "float8e4m3fnuz": lambda x: x.astype(ml_dtypes.float8_e4m3fnuz),
    "float8e5m2": lambda x: x.astype(ml_dtypes.float8_e5m2),
    "float8e5m2fnuz": lambda x: x.astype(ml_dtypes.float8_e5m2fnuz),
    "float8e8m0": lambda x: x.astype(ml_dtypes.float8_e8m0fnu),
    "float4e2m1": lambda x: x.astype(ml_dtypes.float4_e2m1fn),
    "int4": lambda x: x.astype(ml_dtypes.int4),
    "uint4": lambda x: x.astype(ml_dtypes.uint4),
}

ONNX_DTYPE_MAP = {
    "float16": onnx.TensorProto.FLOAT16,
    "float32": onnx.TensorProto.FLOAT,
    "float64": onnx.TensorProto.DOUBLE,
    "bfloat16": onnx.TensorProto.BFLOAT16,
    "int8": onnx.TensorProto.INT8,
    "uint8": onnx.TensorProto.UINT8,
    "int32": onnx.TensorProto.INT32,
    "int64": onnx.TensorProto.INT64,
    "float8e4m3fn": onnx.TensorProto.FLOAT8E4M3FN,
    "float8e4m3fnuz": onnx.TensorProto.FLOAT8E4M3FNUZ,
    "float8e5m2": onnx.TensorProto.FLOAT8E5M2,
    "float8e5m2fnuz": onnx.TensorProto.FLOAT8E5M2FNUZ,
    "float8e8m0": onnx.TensorProto.FLOAT8E8M0,
    "float4e2m1": onnx.TensorProto.FLOAT4E2M1,
    "int4": onnx.TensorProto.INT4,
    "uint4": onnx.TensorProto.UINT4,
    "bool": onnx.TensorProto.BOOL,
}

# ---------------------------------------------------------------------------
# Per-thread console capture
# ---------------------------------------------------------------------------

# Capture targets of the current thread, one stack per stream name. A stack
# (not a single slot) keeps nested captures on one thread correct.
_capture_targets = threading.local()
_capture_install_lock = threading.Lock()


class _ThreadRoutedStream:
    """Process-wide sys.stdout/sys.stderr stand-in that routes per thread.

    contextlib.redirect_stdout swaps the process-global sys.stdout and
    restores whatever it saw on entry, so two compiles overlapping on
    different server threads restore each other's buffers and leave the
    worker's console pointing at a dead StringIO. This stream is installed
    once and never swapped back: a thread that is capturing writes into its
    own buffer, every other thread writes through to the original stream.
    """

    def __init__(self, name, fallback):
        """Wrap the original stream.

        Args:
            name: "stdout" or "stderr"; selects the capture stack.
            fallback: The stream that was installed before this one; it
                receives every write of a thread that is not capturing.
        """
        self._name = name
        self._fallback = fallback

    def _target(self):
        """Pick the stream the calling thread writes to.

        Returns:
            The innermost capture buffer of the calling thread, or the
            fallback stream when the thread is not capturing.
        """
        stack = getattr(_capture_targets, self._name, None)
        return stack[-1] if stack else self._fallback

    def write(self, text):
        """Write text to the calling thread's target stream.

        Args:
            text: The string to write.

        Returns:
            The value returned by the target stream's write (characters
            written).
        """
        return self._target().write(text)

    def writelines(self, lines):
        """Write an iterable of strings to the calling thread's target stream.

        Args:
            lines: Iterable of strings.

        Returns:
            None.
        """
        self._target().writelines(lines)

    def flush(self):
        """Flush the calling thread's target stream.

        Returns:
            None.
        """
        self._target().flush()

    def __getattr__(self, attr):
        """Delegate everything else (encoding, isatty, fileno, ...) to the original stream.

        Args:
            attr: Attribute name not defined on this class.

        Returns:
            The attribute of the fallback stream.
        """
        return getattr(self._fallback, attr)


@contextlib.contextmanager
def _capture_thread_output(buffer):
    """Capture the calling thread's stdout/stderr into buffer.

    Only the calling thread is redirected; output of concurrent threads keeps
    flowing to the server console, and leaving the block never touches
    sys.stdout/sys.stderr, so overlapping captures cannot leak buffers into
    the process-wide streams.

    Args:
        buffer: Writable text stream (e.g. StringIO) receiving the output.

    Returns:
        A context manager; the block runs with the capture active.
    """
    with _capture_install_lock:
        for name in ("stdout", "stderr"):
            current = getattr(sys, name)
            # Install over whatever stream is current (uvicorn's, pytest's,
            # ...) unless our router for this name already sits there.
            if not (isinstance(current, _ThreadRoutedStream) and current._name == name):
                setattr(sys, name, _ThreadRoutedStream(name, current))
    stacks = []
    for name in ("stdout", "stderr"):
        stack = getattr(_capture_targets, name, None)
        if stack is None:
            stack = []
            setattr(_capture_targets, name, stack)
        stack.append(buffer)
        stacks.append(stack)
    try:
        yield
    finally:
        for stack in stacks:
            stack.pop()


# ---------------------------------------------------------------------------
# Collect all known ONNX operator names
# ---------------------------------------------------------------------------

def _collect_onnx_keywords():
    """Collect every default-domain ONNX op name plus PerfView's DSL aliases/pseudo-ops.

    Returns:
        Set of op-name strings usable as layer builders in the DSL (all
        default-domain ONNX schema names plus aliases like BN, QDQ, Conv1d).
    """
    keywords = set()
    for schema in onnx.defs.get_all_schemas_with_history():
        if schema.domain == "":
            keywords.add(schema.name)
    keywords |= {
        "Atan2", "AvgPool", "BN", "BatchNorm", "DQ", "Deconv", "Dense",
        "GRUCell", "GlobalAveragePooling", "GlobalAvgPool", "LSTMCell",
        "LayerNorm", "Linear", "Matmul", "Q", "QDQ", "SiLU", "WQDQ", "Conv1d", "TRT_FP8QuantizeLinear", "TRT_FP8DequantizeLinear",
    }
    return keywords

ONNX_KEYWORDS = _collect_onnx_keywords()


# ===========================================================================
# AST rewriters – inject source-location debug info into user DSL code
# ===========================================================================

class DebugRewriter(ast.NodeTransformer):
    """Base class providing helpers to build AST Dict nodes carrying source location."""

    @staticmethod
    def _make_location_dict(node):
        """Create an AST Dict with lineno / col_offset / end_lineno / end_col_offset.

        Args:
            node: AST node whose source location is captured (must carry
                lineno/col_offset/end_lineno/end_col_offset).

        Returns:
            ast.Dict literal mapping those four keys to the node's 1-based
            line numbers and 0-based column offsets.
        """
        loc = dict(lineno=node.lineno, col_offset=node.col_offset)
        return ast.Dict(
            keys=[
                ast.Constant("lineno", **loc),
                ast.Constant("col_offset", **loc),
                ast.Constant("end_lineno", **loc),
                ast.Constant("end_col_offset", **loc),
            ],
            values=[
                ast.Constant(node.lineno, **loc),
                ast.Constant(node.col_offset, **loc),
                ast.Constant(node.end_lineno, **loc),
                ast.Constant(node.end_col_offset, **loc),
            ],
            **loc,
        )

    @classmethod
    def _make_call_debuginfo(cls, node):
        """Build a {targets, op, args} debug dict for a Call node.

        Args:
            node: ast.Call node being instrumented.

        Returns:
            ast.Dict literal with "targets" (a one-element list holding the
            call's own location), "op" (the callee's location) and "args"
            (locations of each positional argument up to the first *starred
            argument).
        """
        loc = dict(lineno=node.lineno, col_offset=node.col_offset)
        arg_locations = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                break
            arg_locations.append(cls._make_location_dict(arg))
        return ast.Dict(
            keys=[
                ast.Constant("targets", **loc),
                ast.Constant("op", **loc),
                ast.Constant("args", **loc),
            ],
            values=[
                ast.List(
                    elts=[cls._make_location_dict(node)],
                    ctx=ast.Load(), **loc,
                ),
                cls._make_location_dict(node.func),
                ast.List(elts=arg_locations, ctx=ast.Load(), **loc),
            ],
            **loc,
        )

    @classmethod
    def _make_assign_debuginfo(cls, node):
        """Build a {targets} debug dict for an Assign node.

        Args:
            node: ast.Assign node whose targets are Name nodes or
                tuples/lists of them.

        Returns:
            ast.Dict literal with a "targets" list of location dicts (nested
            lists for tuple/list unpacking targets).
        """
        loc = dict(lineno=node.lineno, col_offset=node.col_offset)
        target_locations = []
        for target in node.targets:
            if isinstance(target, ast.Name):
                target_locations.append(cls._make_location_dict(target))
            elif isinstance(target, (ast.Tuple, ast.List)):
                elts = [cls._make_location_dict(e) for e in target.elts]
                target_locations.append(
                    ast.List(
                        elts=elts, ctx=ast.Load(),
                        lineno=target.lineno, col_offset=target.col_offset,
                    )
                )
        return ast.Dict(
            keys=[ast.Constant("targets", **loc)],
            values=[ast.List(elts=target_locations, ctx=ast.Load(), **loc)],
            **loc,
        )

    @staticmethod
    def _merge_debuginfo(base, override):
        """Merge *override* into *base*, with override keys taking precedence.

        Args:
            base: ast.Dict debuginfo literal providing the fallback entries.
            override: ast.Dict debuginfo literal whose entries win on key
                collisions.

        Returns:
            New ast.Dict containing the override entries followed by the
            base entries whose keys were not overridden.
        """
        existing = {k.value for k in override.keys}
        keys = list(override.keys)
        values = list(override.values)
        for key, value in zip(base.keys, base.values):
            if key.value not in existing:
                keys.append(key)
                values.append(value)
        return ast.Dict(
            keys=keys, values=values,
            lineno=base.lineno, col_offset=base.col_offset,
        )


class CallRewriter(DebugRewriter):
    """Wrap ``f(...)`` into ``_trace_call(debuginfo, f, ...)``."""

    def visit_Call(self, node):
        """Rewrite direct name calls into _trace_call(debuginfo, callee, ...).

        Calls whose func is not a plain name, or already _trace_call, are
        left untouched.

        Args:
            node: ast.Call node being visited.

        Returns:
            The (possibly rewritten) node, after visiting its children.
        """
        if isinstance(node.func, ast.Name) and node.func.id != "_trace_call":
            debuginfo = self._make_call_debuginfo(node)
            node.args.insert(0, debuginfo)
            node.args.insert(1, node.func)
            node.func = ast.Name(
                id="_trace_call", lineno=node.lineno,
                col_offset=node.col_offset, ctx=ast.Load(),
            )
        return self.generic_visit(node)


class AssignRewriter(DebugRewriter):
    """For ``x = _trace_call(...)``, merge assignment target info into debuginfo."""

    def visit_Assign(self, node):
        """Attach assignment target locations to the debuginfo of a wrapped call.

        Only assignments whose value is a _trace_call(...) call (produced by
        CallRewriter) are modified.

        Args:
            node: ast.Assign node being visited.

        Returns:
            The (possibly modified) node, after visiting its children.
        """
        if (isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "_trace_call"):
            assign_info = self._make_assign_debuginfo(node)
            node.value.args[0] = self._merge_debuginfo(
                node.value.args[0], override=assign_info,
            )
        return self.generic_visit(node)


# ===========================================================================
# ONNX code generator
# ===========================================================================

class OnnxCodeGenerator:
    """Translate a Python DSL script into an ``onnx.ModelProto``."""

    OP_TYPE_ALIASES = {
        "BN": "BatchNormalization",
        "BatchNorm": "BatchNormalization",
        "ReLU": "Relu",
    }

    #: Attributes that MOVED to inputs at a given opset: op -> (min_opset,
    #: ordered attr names). Only integer-valued migrations are auto-adapted -
    #: they are dtype-safe (int64 tensors) regardless of the graph's dtype.
    ATTR_TO_INPUT_MIGRATIONS = {
        "Slice": (10, ["starts", "ends", "axes"]),
        "TopK": (10, ["k"]),
        "Squeeze": (13, ["axes"]),
        "Unsqueeze": (13, ["axes"]),
        "Split": (13, ["split"]),
        "ReduceSum": (13, ["axes"]),
        "ReduceMax": (18, ["axes"]),
        "ReduceMin": (18, ["axes"]),
        "ReduceMean": (18, ["axes"]),
        "ReduceProd": (18, ["axes"]),
        "ReduceL1": (18, ["axes"]),
        "ReduceL2": (18, ["axes"]),
        "ReduceLogSum": (18, ["axes"]),
        "ReduceLogSumExp": (18, ["axes"]),
        "ReduceSumSquare": (18, ["axes"]),
    }

    def __init__(self, reference_model=None):
        """Initialize an empty generator state.

        Args:
            reference_model: Optional onnx.ModelProto whose initializers (and
                Constant node outputs, converted to named tensors) become
                available as fill sources for Tensor() and reserve their
                tensor names.
        """
        self._ref_initializers = {}
        if reference_model is not None:
            self._ref_initializers = {
                init.name: init for init in reference_model.graph.initializer
            }
            for node in reference_model.graph.node:
                if node.op_type == "Constant":
                    tensor = node.attribute[0].t
                    tensor.name = node.output[0]
                    self._ref_initializers[node.output[0]] = tensor

        self._inputs = []
        self._outputs = []
        self._initializers = []
        self._nodes = []

        self._tensor_names = set(self._ref_initializers.keys())
        self._initializer_counter = 0
        self._variable_counter = 0
        self._layer_name_set = set()
        self._op_type_counters = {}

        self._current_debuginfo = {}
        self._var_codeline_map = {}
        self._node_codeline_map = {}
        self._codeline_to_objects = {}
        self._var_code_map = {}
        self._node_code_map = {}
        self._code_object_pairs = []

        self._qdq_default_types = ("float32", "int8")
        self._onnx_config = {
            "producer_name": "pytorch 2.0.1",
            "opset_imports": [17],
            "doc_string": None,
            "ir_version": 10,
        }

    # ---- Name generation helpers -----------------------------------------

    def _next_unique_name(self, prefix, counter_attr):
        """Generate the next unused tensor name "<prefix><n>".

        Args:
            prefix: Name prefix, e.g. "t" or "x".
            counter_attr: Attribute name of the instance counter to advance
                (e.g. "_initializer_counter").

        Returns:
            A name not yet in self._tensor_names; the name is registered and
            the counter attribute is updated.
        """
        counter = getattr(self, counter_attr)
        while True:
            counter += 1
            name = f"{prefix}{counter}"
            if name not in self._tensor_names:
                self._tensor_names.add(name)
                break
        setattr(self, counter_attr, counter)
        return name

    def _next_initializer_name(self):
        """Allocate the next initializer name ("t<n>") and record its source line.

        Returns:
            The new initializer name, also registered as an "initializer"
            object on the current debuginfo's 0-based op line.
        """
        name = self._next_unique_name("t", "_initializer_counter")
        self._var_codeline_map[name] = self._current_debuginfo["op"]["lineno"] - 1
        self._register_codeline_object({"name": name, "type": "initializer"})
        return name

    def _next_variable_name(self):
        """Allocate the next variable name ("x<n>") and record its source line.

        Returns:
            The new variable name, also registered as a "variable" object on
            the current debuginfo's 0-based op line.
        """
        name = self._next_unique_name("x", "_variable_counter")
        self._var_codeline_map[name] = self._current_debuginfo["op"]["lineno"] - 1
        self._register_codeline_object({"name": name, "type": "variable"})
        return name

    def _next_layer_name(self, op_type):
        """Generate the next unused layer (node) name "<op_type><n>".

        Args:
            op_type: ONNX op type used as the name prefix; each op type has
                its own 1-based counter.

        Returns:
            A layer name not yet in self._layer_name_set; the name is
            registered before being returned.
        """
        if op_type not in self._op_type_counters:
            self._op_type_counters[op_type] = 0
        while True:
            self._op_type_counters[op_type] += 1
            name = f"{op_type}{self._op_type_counters[op_type]}"
            if name not in self._layer_name_set:
                self._layer_name_set.add(name)
                return name

    # ---- Source-location bookkeeping -------------------------------------

    @staticmethod
    def _get_code_range(pos):
        """Convert a debuginfo location dict into a code-range list.

        Args:
            pos: Location dict with 1-based lineno/end_lineno and 0-based
                col_offset/end_col_offset keys.

        Returns:
            List [start_line, start_col, end_line, end_col] with 0-based
            line numbers.
        """
        return [
            pos["lineno"] - 1, pos["col_offset"],
            pos["end_lineno"] - 1, pos["end_col_offset"],
        ]

    def _register_codeline_object(self, obj):
        """Append an object descriptor to the current source line's object list.

        Args:
            obj: Descriptor dict such as {"name": ..., "type": "variable" |
                "initializer"} or {"node_idd": ..., "type": "node"}; recorded
                under the current debuginfo op's 0-based line number.
        """
        line = self._current_debuginfo["op"]["lineno"] - 1
        self._codeline_to_objects.setdefault(line, []).append(obj)

    def _register_code_op(self, op):
        """Record the current op's source code range for a node object.

        Args:
            op: Node descriptor dict with a "node_idd" key (1-based node id);
                its range is stored in _node_code_map and _code_object_pairs.
        """
        code_range = self._get_code_range(self._current_debuginfo["op"])
        self._node_code_map[op["node_idd"]] = code_range
        self._code_object_pairs.append((code_range, op))

    def _register_code_target(self, target, idx):
        """Record the assignment-target code range(s) for an output variable.

        Args:
            target: Variable descriptor dict with a "name" key.
            idx: 0-based output index used to pick the element of unpacking
                (list) targets; clamped to the last element.
        """
        self._var_code_map.setdefault(target["name"], [])
        for tgt in self._current_debuginfo["targets"]:
            if isinstance(tgt, list):
                tgt = tgt[min(idx, len(tgt) - 1)]
            code_range = self._get_code_range(tgt)
            self._var_code_map[target["name"]].append(code_range)
            self._code_object_pairs.append((code_range, target))

    def _register_code_arg(self, arg, idx):
        """Record the call-argument code range for an input variable.

        Args:
            arg: Variable descriptor dict with a "name" key.
            idx: 0-based positional-argument index into the current
                debuginfo's "args" locations; out-of-range indices are
                ignored.
        """
        self._var_code_map.setdefault(arg["name"], [])
        if idx < len(self._current_debuginfo["args"]):
            code_range = self._get_code_range(self._current_debuginfo["args"][idx])
            self._var_code_map[arg["name"]].append(code_range)
            self._code_object_pairs.append((code_range, arg))

    # ---- Tensor utilities ------------------------------------------------

    def _resolve_input_name(self, value):
        """Convert a Python value into a named initializer, or return an existing name.

        Args:
            value: A tensor name (str, returned as-is) or a constant: float
                (stored as float32 scalar), int (int64 scalar), tuple/list
                (float64 arrays downcast to float32) or np.ndarray. Any other
                type triggers an assertion failure.

        Returns:
            The tensor name (the input string, or a fresh "t<n>" initializer
            name whose TensorProto was appended to the graph initializers).
        """
        if isinstance(value, str):
            return value

        name = self._next_initializer_name()
        if isinstance(value, float):
            array = np.array(value, dtype=np.float32)
        elif isinstance(value, int):
            array = np.array(value, dtype=np.int64)
        elif isinstance(value, (tuple, list)):
            array = np.array(value)
            if array.dtype == np.float64:
                array = array.astype(np.float32)
        else:
            assert isinstance(value, np.ndarray), (
                f"Must be a ndarray object, but got {type(value)}: {value}"
            )
            array = value

        self._initializers.append(np_helper.from_array(array, name))
        return name

    def _rename_tensor(self, old_name, new_name, *, keep_backup=True):
        """Rename a tensor throughout the graph, optionally backing up collisions.

        Updates every node input/output, the variable-to-codeline map and the
        codeline object descriptors.

        Args:
            old_name: Current tensor name to replace.
            new_name: Desired tensor name.
            keep_backup: When True and new_name already exists, occurrences
                of the pre-existing new_name are renamed to a generated
                "renamed_<new>_to_x<n>" backup name instead of colliding.
        """
        backup_name = None
        if keep_backup and new_name in self._tensor_names:
            backup_name = f"renamed_{new_name}_to_" + self._next_variable_name()
            self._tensor_names.add(backup_name)

        for node in self._nodes:
            for i in range(len(node.input)):
                if node.input[i] == old_name:
                    node.input[i] = new_name
                elif backup_name and node.input[i] == new_name:
                    node.input[i] = backup_name
            for i in range(len(node.output)):
                if node.output[i] == old_name:
                    node.output[i] = new_name
                elif backup_name and node.output[i] == new_name:
                    node.output[i] = backup_name

        if old_name in self._var_codeline_map:
            self._var_codeline_map[new_name] = self._var_codeline_map.pop(old_name)

        for objs in self._codeline_to_objects.values():
            for obj in objs:
                if obj["type"] == "variable" and obj["name"] == old_name:
                    obj["name"] = new_name
                elif (backup_name
                      and obj["type"] == "variable"
                      and obj["name"] == new_name):
                    obj["name"] = backup_name

    # ---- DSL functions exposed to user code ------------------------------

    def _trace_call(self, debuginfo, callee, *args, **kwargs):
        """Record the call's source-location debuginfo, then invoke the callee.

        Injected by CallRewriter around every direct name call in user code.

        Args:
            debuginfo: Dict with "targets"/"op"/"args" location entries built
                by the AST rewriters; stored as the current debuginfo.
            callee: The original callable being invoked.
            *args: Positional arguments forwarded to callee.
            **kwargs: Keyword arguments forwarded to callee.

        Returns:
            Whatever callee(*args, **kwargs) returns.
        """
        self._current_debuginfo = debuginfo
        return callee(*args, **kwargs)

    def _config_onnx(self, opset=[17], producer_name="pytorch 2.0.1",
                     doc_string=None, ir_version=10):
        """DSL config_onnx(): set opset imports, producer name, doc string and IR version of the output model.

        Args:
            opset: Opset version int or list of versions for the default
                domain (default [17]).
            producer_name: producer_name of the generated model.
            doc_string: Optional graph doc string.
            ir_version: ONNX IR version of the generated model.
        """
        if isinstance(opset, int):
            opset = [opset]
        self._onnx_config.update(
            opset_imports=opset,
            producer_name=producer_name,
            doc_string=doc_string,
            ir_version=ir_version,
        )

    def _config_qdq_type(self, scale, zero_point):
        """DSL config_qdq_type(): set the default scale / zero-point dtypes for QDQ pseudo-ops.

        Args:
            scale: Numpy-style dtype name for auto-generated scale tensors
                (e.g. "float32").
            zero_point: Numpy-style dtype name for auto-generated zero-point
                tensors (e.g. "int8").
        """
        self._qdq_default_types = (scale, zero_point)

    def _create_tensor(self, dtype, shape=[1], fill=None):
        """DSL Tensor(): build a numpy constant; a string fill copies the values of a reference-model initializer.

        Args:
            dtype: Dtype name key of NUMPY_DTYPE_CONVERTERS (e.g. "float32",
                "int8", "bfloat16").
            shape: Target shape of the constant (default [1]).
            fill: Fill specification: a number (broadcast to shape), a
                reference-model initializer name (values copied and reshaped
                when the element count matches), or None. Invalid or missing
                fills fall back to zeros for int8/uint8 and ones otherwise.

        Returns:
            np.ndarray of the requested shape converted to dtype.
        """
        if isinstance(fill, str):
            if fill in self._ref_initializers:
                self._var_codeline_map[fill] = (
                    self._current_debuginfo["op"]["lineno"] - 1
                )
                var_obj = {"name": fill, "type": "variable"}
                self._register_codeline_object(var_obj)
                self._register_code_target(var_obj, 0)
                raw = None
                try:
                    raw = np_helper.to_array(self._ref_initializers[fill])
                except Exception as e:
                    print(f"Warning: the fill value {fill} is not a valid numpy array, using default fill.")
                    raw = None

                if raw is None or np.prod(raw.shape) != np.prod(shape):
                    raw = (np.zeros(shape) if dtype in ("int8", "uint8")
                        else np.ones(shape))
                else:
                    raw = raw.reshape(shape)
                return NUMPY_DTYPE_CONVERTERS[dtype](raw)
            else:
                print(f"Warning: the fill value {fill} not found in reference model, using default fill.")
                fill = None
        elif fill is not None and not isinstance(fill, (int, float)):
            print(f"Warning: the fill value {fill} is not a number, using default fill.")
            fill = None
        elif isinstance(fill, (int, float)):
            fill = np.full(shape, fill)

        if fill is None:
            fill = np.zeros(shape) if dtype in ("int8", "uint8") else np.ones(shape)

        return NUMPY_DTYPE_CONVERTERS[dtype](fill)

    def _create_input(self, dtype, shape=[], name=None):
        """DSL Input(): declare a graph input and return its tensor name.

        Args:
            dtype: Dtype name key of ONNX_DTYPE_MAP (e.g. "float32").
            shape: Tensor shape of the input (default []).
            name: Explicit tensor name; a fresh "x<n>" name is generated
                when None.

        Returns:
            The input's tensor name (str).
        """
        if name is None:
            name = self._next_variable_name()
        else:
            self._tensor_names.add(name)

        self._inputs.append(
            helper.make_tensor_value_info(name, ONNX_DTYPE_MAP[dtype], shape)
        )
        self._var_codeline_map[name] = (
            self._current_debuginfo["op"]["lineno"] - 1
        )
        var_obj = {"name": name, "type": "variable"}
        self._register_codeline_object(var_obj)
        self._register_code_target(var_obj, 0)
        return name

    def _create_output(self, tensor, dtype="float32", shape=[], name=None):
        """DSL Output(): declare tensor as a graph output, optionally renaming it.

        Args:
            tensor: Name of the tensor to expose as a graph output.
            dtype: Dtype name key of ONNX_DTYPE_MAP (default "float32").
            shape: Declared output shape (default []).
            name: Optional new name; when given, the tensor is renamed
                throughout the graph before being declared.

        Returns:
            None.
        """
        if name is not None:
            self._rename_tensor(tensor, name)
            tensor = name

        self._outputs.append(
            helper.make_tensor_value_info(tensor, ONNX_DTYPE_MAP[dtype], shape)
        )
        self._var_codeline_map[tensor] = (
            self._current_debuginfo["op"]["lineno"] - 1
        )
        var_obj = {"name": tensor, "type": "variable"}
        self._register_codeline_object(var_obj)
        self._register_code_arg(var_obj, 0)
        return None

    # ---- Layer (node) construction ---------------------------------------

    @staticmethod
    def _expand_value(val, n):
        """Broadcast a scalar attribute value to a list of length n.

        Args:
            val: Scalar (int/float) or an already-listlike value.
            n: Desired list length for scalar expansion.

        Returns:
            [val] * n when val is a scalar, otherwise val unchanged.
        """
        if isinstance(val, (int, float)):
            return [val] * n
        return val

    @staticmethod
    def _full(val, shape, dtype):
        """Create a constant numpy array of a given shape and dtype.

        Args:
            val: Fill value.
            shape: Target shape, or None to create a 0-d scalar array.
            dtype: Numpy dtype (or dtype name) of the result.

        Returns:
            np.ndarray filled with val.
        """
        if shape is None:
            return np.array(val, dtype=dtype)
        return np.full(shape, val, dtype=dtype)

    def _handle_qdq(self, op_type, inputs, attrs):
        """Handle QDQ / Q / DQ / WQDQ pseudo-ops.

        Q maps to a single QuantizeLinear, DQ to a single DequantizeLinear,
        QDQ to a Quantize+Dequantize pair, and WQDQ to a per-axis weight
        Quantize+Dequantize pair (its second argument is the channel count).
        Missing scale/zero-point inputs are filled with defaults (scale 1,
        zero point 0) using the configured QDQ dtypes.

        Args:
            op_type: One of "QDQ", "Q", "DQ", "WQDQ".
            inputs: Positional inputs list (data tensor, then for WQDQ the
                dims int, then optional scale and zero_point); mutated in
                place.
            attrs: Node attributes dict; "name" is consumed (for WQDQ it
                seeds "<name>_Q"/"<name>_DQ" node names) and WQDQ defaults
                "axis" to 0.

        Returns:
            The output tensor name (str) of the final node, or a list of
            names when that node has multiple outputs.
        """
        scale_dtype, zp_dtype = self._qdq_default_types

        if op_type == "WQDQ":
            assert len(inputs) >= 2, (
                "Missing dims argument for WQDQ node. "
                "WQDQ(w, dims, scale, zero_point, axis=0)"
            )
            dims = inputs[1]
            assert isinstance(dims, int), "Invalid argument type for argument #2."
            inputs[:] = [inputs[0]] + inputs[2:]
            if len(inputs) == 1:
                inputs.append(self._full(1, dims, scale_dtype))
                inputs.append(self._full(0, dims, zp_dtype))
            elif len(inputs) == 2:
                inputs.append(self._full(0, dims, zp_dtype))
            attrs.setdefault("axis", 0)
            assert len(inputs) == 3, "Missing inputs for WQDQ node."

            q_fn = self._make_layer_fn("QuantizeLinear")
            saved_targets = self._current_debuginfo["targets"]
            self._current_debuginfo["targets"] = [self._current_debuginfo["op"]]

            node_name = attrs.pop("name", None)
            qnode_name = None
            dqnode_name = None
            if node_name is not None:
                qnode_name = f"{node_name}_Q"
                dqnode_name = f"{node_name}_DQ"

            q_out = q_fn(*inputs, name=qnode_name, **attrs)
            dq_fn = self._make_layer_fn("DequantizeLinear")
            self._current_debuginfo["targets"] = saved_targets
            self._current_debuginfo["args"] = []
            return dq_fn(q_out, *inputs[1:], name=dqnode_name, **attrs)

        # QDQ / Q / DQ
        if len(inputs) == 1:
            inputs.append(self._full(1, None, scale_dtype))
            inputs.append(self._full(0, None, zp_dtype))
        elif len(inputs) == 2:
            inputs.append(self._full(0, None, zp_dtype))
        assert len(inputs) == 3, "Missing inputs for QDQ node."

        if op_type == "QDQ":
            attrs.pop("name", None)
            q_fn = self._make_layer_fn("QuantizeLinear")
            saved_targets = self._current_debuginfo["targets"]
            self._current_debuginfo["targets"] = [self._current_debuginfo["op"]]
            q_out = q_fn(*inputs, **attrs)
            dq_fn = self._make_layer_fn("DequantizeLinear")
            self._current_debuginfo["targets"] = saved_targets
            self._current_debuginfo["args"] = []
            return dq_fn(q_out, *inputs[1:], **attrs)
        elif op_type == "Q":
            return self._make_layer_fn("QuantizeLinear")(*inputs, **attrs)
        else:
            return self._make_layer_fn("DequantizeLinear")(*inputs, **attrs)

    def _apply_conv_defaults(self, attrs, *, is_1d=False):
        """Fill in default Conv / ConvTranspose / Conv1d attributes.

        Scalar kernel_shape/strides/dilations/pads values are expanded to
        lists of the proper rank, then missing dilations/pads/strides/group
        attributes get their defaults.

        Args:
            attrs: Node attributes dict, mutated in place.
            is_1d: When True use 1-D conventions (pads of length 2, strides/
                dilations of length 1); otherwise 2-D (pads of length 4).
        """
        if is_1d:
            for name in list(attrs):
                if isinstance(attrs[name], (list, tuple)):
                    continue
                if (name in ("kernel_shape", "strides", "dilations")
                        and isinstance(attrs[name], int)):
                    attrs[name] = [attrs[name]]
                elif name == "pads":
                    attrs[name] = self._expand_value(attrs[name], 2)
            attrs.setdefault("dilations", [1])
            attrs.setdefault("pads", [0, 0])
            attrs.setdefault("strides", [1])
        else:
            for name in list(attrs):
                if isinstance(attrs[name], (list, tuple)):
                    continue
                if name == "kernel_shape":
                    attrs[name] = self._expand_value(attrs[name], 2)
                elif name == "pads":
                    attrs[name] = self._expand_value(attrs[name], 4)
                elif name in ("strides", "dilations"):
                    attrs[name] = self._expand_value(attrs[name], 2)
            attrs.setdefault("dilations", [1, 1])
            attrs.setdefault("pads", [0, 0, 0, 0])
            attrs.setdefault("strides", [1, 1])
        attrs.setdefault("group", 1)

    def _adapt_attrs_to_inputs(self, op_type, inputs, attrs):
        """Adapt attribute-form ops to the configured opset's input form.

        Old-opset models carry e.g. Squeeze's axes as an ATTRIBUTE; since
        opset 13 it is an INPUT. Code generated from such models (or written
        by hand) would otherwise fail with "Unrecognized attribute" under a
        newer configured opset - and one failed node used to strip shapes
        from everything after it. Integer-valued attrs (axes/split/starts/
        ends/k) are moved into int64 initializer inputs in schema order.

        Args:
            op_type: Resolved ONNX op type of the node being built.
            inputs: Positional inputs list, extended in place.
            attrs: Node attributes dict; migrated keys are popped.
        """
        migration = self.ATTR_TO_INPUT_MIGRATIONS.get(op_type)
        if migration is None:
            return
        min_opset, attr_names = migration
        opset = max(self._onnx_config["opset_imports"] or [17])
        if opset < min_opset:
            return
        if not any(name in attrs for name in attr_names):
            return
        for name in attr_names:
            if name not in attrs:
                # Optional trailing inputs may be omitted, but a GAP in the
                # positional inputs cannot be expressed - stop at the first
                # missing attr (the remaining ones stay attributes and fail
                # visibly if truly required).
                break
            value = attrs.pop(name)
            if isinstance(value, (int, float)):
                value = [int(value)]
            inputs.append(np.array(list(value), dtype=np.int64))
            adapted = getattr(self, "_adapted_attr_notes", set())
            self._adapted_attr_notes = adapted
            note = (op_type, name)
            if note not in adapted:
                adapted.add(note)
                print(f"[opset adapt] {op_type}: attribute '{name}' moved to an input (opset {opset} input form).")

    def _resolve_layer_name(self, attrs, actual_op_type):
        """Extract and resolve the layer name from attrs.

        Args:
            attrs: Node attributes dict; the "name" key is popped when
                present.
            actual_op_type: Op type used to auto-generate a name when none
                is given.

        Returns:
            The layer name to use for the new node. When an explicit name
            collides with an existing layer, the existing node is renamed to
            a generated fallback and the explicit name is kept for the new
            node.
        """
        layer_name = attrs.pop("name", None)
        if layer_name is not None:
            if layer_name in self._layer_name_set:
                fallback = self._next_layer_name(actual_op_type)
                self._layer_name_set.add(fallback)
                for node in self._nodes:
                    if node.name == layer_name:
                        node.name = fallback
            else:
                self._layer_name_set.add(layer_name)
        else:
            layer_name = self._next_layer_name(actual_op_type)
        return layer_name

    def _resolve_output_names(self, attrs, num_outputs, explicit_num_outputs):
        """Extract and validate explicit output names from attrs.

        Args:
            attrs: Node attributes dict; the "onames" key (str, tuple or
                list of str) is popped when present.
            num_outputs: Requested number of outputs.
            explicit_num_outputs: Whether the caller passed outputs=N
                explicitly; when True the onames length must match
                num_outputs, otherwise num_outputs is set to the onames
                length.

        Returns:
            Tuple (output_names, num_outputs): output_names is a list of
            names or None when no "onames" was given.
        """
        output_names = attrs.pop("onames", None)
        if output_names is None:
            return None, num_outputs

        if isinstance(output_names, str):
            output_names = [output_names]
        elif isinstance(output_names, tuple):
            output_names = list(output_names)

        assert isinstance(output_names, list), (
            f"Unknown output_names type: {type(output_names)}, "
            f"expected List[str] or str"
        )
        if explicit_num_outputs:
            assert len(output_names) == num_outputs, (
                f"The length of output_names [{output_names}] "
                f"doesn't equal to outputs [{num_outputs}]"
            )
        else:
            assert len(output_names) >= 1, (
                "The number of outputs has been set to less than 1"
            )
            num_outputs = len(output_names)
        return output_names, num_outputs

    def _apply_constant_of_shape_value(self, attrs):
        """Normalize the 'value' attribute for ConstantOfShape nodes.

        Args:
            attrs: Node attributes dict, mutated in place; a numeric or
                list "value" is converted to a TensorProto (float64 arrays
                downcast to float32). No-op when "value" is absent.
        """
        if "value" not in attrs:
            return
        value = attrs["value"]
        if isinstance(value, (int, float)):
            value = [value]
        if isinstance(value, (list, tuple)):
            value = np.array(value)
        if value.dtype == np.float64:
            value = value.astype(np.float32)
        attrs["value"] = onnx.numpy_helper.from_array(value)

    def _make_layer_fn(self, op_type):
        """Return a callable that creates an ONNX node of *op_type* when invoked.

        Args:
            op_type: DSL op name; OP_TYPE_ALIASES (BN, BatchNorm, ReLU) are
                resolved first, QDQ-family pseudo-ops are dispatched to
                _handle_qdq and Conv1d is lowered to Conv.

        Returns:
            The _layer_impl closure implementing the layer builder.
        """
        op_type = self.OP_TYPE_ALIASES.get(op_type, op_type)

        def _layer_impl(*inputs, **attrs):
            """Create one ONNX node from DSL arguments and register its metadata.

            Args:
                *inputs: Input tensors — existing tensor names (str) or
                    Python constants converted to initializers.
                **attrs: ONNX node attributes, plus the special keys
                    "outputs" (number of outputs, default 1), "name"
                    (explicit layer name) and "onames" (explicit output
                    tensor names).

            Returns:
                The single output tensor name (str), or a list of names when
                the node has multiple outputs.
            """
            inputs = list(inputs)

            if op_type in ("QDQ", "Q", "DQ", "WQDQ"):
                return self._handle_qdq(op_type, inputs, attrs)

            explicit_num_outputs = "outputs" in attrs
            num_outputs = attrs.pop("outputs", 1)

            actual_op_type = op_type
            layer_name = self._resolve_layer_name(attrs, actual_op_type)
            output_names, num_outputs = self._resolve_output_names(
                attrs, num_outputs, explicit_num_outputs,
            )

            self._adapt_attrs_to_inputs(actual_op_type, inputs, attrs)

            if op_type in ("Conv", "ConvTranspose"):
                self._apply_conv_defaults(attrs)
            elif op_type == "Conv1d":
                self._apply_conv_defaults(attrs, is_1d=True)
                actual_op_type = "Conv"
            elif op_type == "ConstantOfShape":
                self._apply_constant_of_shape_value(attrs)

            input_names = [self._resolve_input_name(inp) for inp in inputs]

            if output_names is None:
                output_names = [
                    self._next_variable_name() for _ in range(num_outputs)
                ]
            else:
                for i, out_name in enumerate(output_names):
                    if out_name == "":
                        # An omitted optional output: ONNX marks it with an
                        # empty name, which may repeat and is never a tensor.
                        continue
                    if out_name in self._tensor_names:
                        new_name = self._next_variable_name()
                        out_name = f"unique{new_name}__{out_name}"
                        output_names[i] = out_name
                    self._tensor_names.add(out_name)

            self._nodes.append(
                helper.make_node(
                    actual_op_type, input_names, output_names,
                    layer_name, **attrs,
                )
            )

            node_idd = len(self._nodes)
            self._node_codeline_map[node_idd] = (
                self._current_debuginfo["op"]["lineno"] - 1
            )
            node_obj = {"node_idd": node_idd, "type": "node"}
            self._register_codeline_object(node_obj)
            self._register_code_op(node_obj)
            for idx, out_name in enumerate(output_names):
                self._register_code_target(
                    {"name": out_name, "type": "variable"}, idx,
                )
            for idx, in_name in enumerate(input_names):
                self._register_code_arg(
                    {"name": in_name, "type": "variable"}, idx,
                )

            if len(output_names) == 1:
                return output_names[0]
            return output_names

        return _layer_impl

    # ---- Build the execution environment ---------------------------------

    def _build_exec_globals(self):
        """Build the globals dict exposed to user DSL code (layer builders, dtypes, helpers).

        Returns:
            Dict mapping DSL names to callables/values: _trace_call, layer,
            Input/Output/Tensor, dtype name shorthands (fp32, i8, ...),
            full, config_qdq_type, config_onnx, np, a disabled exit, and one
            layer-builder function per name in ONNX_KEYWORDS.
        """
        full = self._full
        gvars = {
            "_trace_call": self._trace_call,
            "layer": lambda op, *a, **kw: self._make_layer_fn(op)(*a, **kw),
            "Input": self._create_input,
            "Output": self._create_output,
            "Tensor": self._create_tensor,
            "bool": "bool",
            "fp64": "float64",
            "fp32": "float32",
            "fp16": "float16",
            "bf16": "bfloat16",
            "i8": "int8",
            "u8": "uint8",
            "i32": "int32",
            "i64": "int64",
            "fp8": "float8e4m3fn",
            "fp8e5m2": "float8e5m2",
            "fp8e8m0": "float8e8m0",
            "fp4": "float4e2m1",
            "nvfp4": "float4e2m1",
            "i4": "int4",
            "u4": "uint4",
            "full": full,
            "config_qdq_type": self._config_qdq_type,
            "config_onnx": self._config_onnx,
            "np": np,
            "exit": lambda *a, **kw: print("exit function is not allowed."),
        }
        for keyword in ONNX_KEYWORDS:
            gvars[keyword] = self._make_layer_fn(keyword)
        return gvars

    # ---- Main entry point ------------------------------------------------

    def generate(self, code):
        """Parse and execute *code*, returning a result dict.

        The code is AST-rewritten (CallRewriter + AssignRewriter) for source
        tracing, executed with the DSL globals while stdout/stderr are
        captured, then assembled into a model with best-effort shape
        inference.

        Args:
            code: Python DSL source text.

        Returns:
            On success {"status": "success", "model": onnx.ModelProto,
            "console_output": str, "code_metas": {...}} where code_metas
            holds vars_codeline_mapping, nodes_codeline_mapping,
            codeline_to_objs, vars_code_mapping, nodes_code_mapping and
            code_obj_pairs (0-based source lines/ranges). On failure
            {"status": "error", "message", "traceback", "console_output"}.
        """
        console = StringIO()
        try:
            tree = ast.parse(code)
            tree = CallRewriter().visit(tree)
            tree = AssignRewriter().visit(tree)
            compiled = compile(tree, "<string>", "exec")
            # Per-thread capture: contextlib.redirect_* swap the process-wide
            # streams and lose the server console when compiles overlap.
            with _capture_thread_output(console):
                globals_vars = self._build_exec_globals()
                exec(compiled, globals_vars, globals_vars)
                del globals_vars
        except Exception as e:
            return {
                "status": "error",
                "message": str(e),
                "traceback": traceback.format_exc(),
                "console_output": console.getvalue(),
            }

        model = helper.make_model(
            helper.make_graph(
                self._nodes, "main_graph",
                self._inputs, self._outputs, self._initializers,
                doc_string=self._onnx_config["doc_string"],
            ),
            opset_imports=[
                helper.make_operatorsetid("", v)
                for v in self._onnx_config["opset_imports"]
            ],
            producer_name=self._onnx_config["producer_name"],
            ir_version=self._onnx_config["ir_version"],
        )

        model_shaped, inference_notes = _best_effort_shape_inference(model)
        if inference_notes:
            console.write(inference_notes + "\n")

        gc.collect()

        return {
            "status": "success",
            "model": model_shaped,
            "console_output": console.getvalue(),
            "code_metas": {
                "vars_codeline_mapping": self._var_codeline_map,
                "nodes_codeline_mapping": self._node_codeline_map,
                "codeline_to_objs": self._codeline_to_objects,
                "vars_code_mapping": self._var_code_map,
                "nodes_code_mapping": self._node_code_map,
                "code_obj_pairs": self._code_object_pairs,
            },
        }


def _type_proto_from_value_info(value_info):
    """Extract the TypeProto of a ValueInfoProto when it carries a shape.

    Args:
        value_info: ValueInfoProto to read.

    Returns:
        The TypeProto, or None when it has no tensor type information.
    """
    if value_info.type.WhichOneof("value") is None:
        return None
    return value_info.type


def _best_effort_shape_inference(model):
    """Infer shapes without letting one bad node poison the whole graph.

    onnx's whole-model inference stops at the FIRST node it cannot handle
    (custom/plugin ops, opset mismatches, attribute errors), leaving every
    node after it - including clean parallel branches - without shapes. This
    runs the fast C++ pass first, then walks the remaining nodes in graph
    order and infers each one individually with infer_node_outputs, skipping
    only the genuinely un-inferable nodes.

    Args:
        model: The assembled onnx.ModelProto.

    Returns:
        Tuple (model, notes): the model with as much value_info as could be
        derived, and a human-readable note string ("" when everything was
        inferred) listing the skipped nodes.
    """
    try:
        model = onnx.shape_inference.infer_shapes(model, False, False, True)
    except Exception:
        traceback.print_exc()

    known_types = {}
    for value_info in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        type_proto = _type_proto_from_value_info(value_info)
        if type_proto is None:
            continue
        # A declared-but-shapeless type (the DSL's Output() default) must NOT
        # count as known, or its tensor would never be re-inferred.
        if (type_proto.WhichOneof("value") == "tensor_type"
                and len(type_proto.tensor_type.shape.dim) == 0):
            continue
        known_types[value_info.name] = type_proto
    initializer_data = {}
    for initializer in model.graph.initializer:
        type_proto = onnx.helper.make_tensor_type_proto(initializer.data_type, list(initializer.dims))
        known_types[initializer.name] = type_proto
        # Small integer initializers drive shape computations (Reshape,
        # Slice, ...) - hand their values to the per-node inference.
        if initializer.data_type in (onnx.TensorProto.INT64, onnx.TensorProto.INT32) and len(initializer.dims) <= 1:
            initializer_data[initializer.name] = initializer

    opset_imports = list(model.opset_import)
    skipped = []
    inferred_names = set(known_types.keys())
    for node in model.graph.node:
        missing = [name for name in node.output if name != "" and name not in known_types]
        if not missing:
            continue
        try:
            schema = onnx.defs.get_schema(node.op_type, max_inclusive_version=max(
                (imp.version for imp in opset_imports if imp.domain in ("", "ai.onnx")), default=17),
                domain=node.domain or "")
        except Exception:
            skipped.append(f"{node.name or node.op_type} ({node.op_type}: no schema)")
            continue
        input_types = {name: known_types[name] for name in node.input if name in known_types}
        input_data = {name: initializer_data[name] for name in node.input if name in initializer_data}
        try:
            output_types = onnx.shape_inference.infer_node_outputs(
                schema, node, input_types, input_data, None, opset_imports)
        except Exception as e:
            skipped.append(f"{node.name or node.op_type} ({node.op_type}: {e})")
            continue
        for name, type_proto in output_types.items():
            if name == "" or name in known_types:
                continue
            known_types[name] = type_proto

    # Merge newly derived types into value_info (graph inputs and existing
    # entries stay untouched).
    io_names = {v.name for v in model.graph.input} | {v.name for v in model.graph.output}
    existing = {v.name for v in model.graph.value_info}
    for name, type_proto in known_types.items():
        if name in inferred_names or name in io_names or name in existing:
            continue
        value_info = model.graph.value_info.add()
        value_info.name = name
        value_info.type.CopyFrom(type_proto)

    # Graph outputs declared without a shape (the DSL's Output() default)
    # pick up the inferred type - otherwise every output tensor renders
    # shapeless even when its producer inferred cleanly.
    for output in model.graph.output:
        has_shape = (output.type.WhichOneof("value") == "tensor_type"
                     and len(output.type.tensor_type.shape.dim) > 0)
        if not has_shape and output.name in known_types:
            output.type.CopyFrom(known_types[output.name])

    notes = ""
    if skipped:
        notes = ("[shape inference] " + str(len(skipped)) +
                 " node(s) could not be inferred (their outputs have no shape): " +
                 "; ".join(skipped[:8]) + ("; ..." if len(skipped) > 8 else ""))
    return model, notes


# ---------------------------------------------------------------------------
# Public API (preserves the original function signature)
# ---------------------------------------------------------------------------

def generate_onnx_from_code(code: str, reference_model: onnx.ModelProto = None):
    """Compile a Python DSL script into an ONNX model.

    Args:
        code: Python DSL source text using the layer-builder globals.
        reference_model: Optional onnx.ModelProto whose initializers can be
            referenced by name as Tensor() fill sources.

    Returns:
        On success {"status": "success", "model", "console_output", "code_metas"}
        (code_metas maps variables/nodes to 0-based source lines and ranges);
        on failure {"status": "error", "message", "traceback", "console_output"}.
    """
    return OnnxCodeGenerator(reference_model).generate(code)
