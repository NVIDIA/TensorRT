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

"""Python execution environments for the agent.

An :class:`AgentEnvironment` is a named, persistent Python namespace the LLM
drives by executing code (via the ``ExecutePythonCodeInEnv`` tool): variables
created by one execution are visible to the next. No model is preloaded;
code loads models on demand with the built-in ``load_onnx_from_path``.

Memory optimization (on by default, see :data:`EXEC_MEMORY_CLEANUP_ENABLED`):
after every execution, every ONNX object (ModelProto, NodeProto,
TensorProto, ...) and every numpy array or bytes/bytearray object larger than
:data:`EXEC_CLEANUP_SIZE_LIMIT_BYTES` is removed from the variables the code
created - the variable itself when it is such an object, otherwise only the
offending members inside it - so models and big tensors never accumulate in
long-lived environments. Models are kept as files instead.
"""

import collections
import gc
import os
import sys
import traceback
import types
from collections import Counter
from copy import Error as CopyError, deepcopy
from datetime import datetime
from io import BytesIO
import threading
from threading import Lock
from typing import Any, Dict, Tuple

import httpx
import numpy as np
import onnx
import onnx.numpy_helper as numpy_helper

import functions.perfview_cli as perfview_cli
from perf_agent import compaction, profiling, runtime_state
from perf_agent.ids import alloc_new_env_id

# Serializes PerfView view creation (the CLI is not concurrency-safe).
_create_perfview_lock = Lock()

#: Maximum characters of python-execution output returned to the LLM.
EXECUTION_OUTPUT_CHAR_LIMIT = 3000

#: Memory optimization switch: drop ONNX objects and large arrays/bytes from
#: an environment after every execution. Environment variable
#: ``PERF_AGENT_EXEC_MEMORY_CLEANUP`` (``0``/``false``/``off``/``no``
#: disables it; enabled by default).
EXEC_MEMORY_CLEANUP_ENABLED = os.environ.get("PERF_AGENT_EXEC_MEMORY_CLEANUP", "1").strip().lower() not in (
    "0", "false", "off", "no",
)

#: Numpy arrays and bytes/bytearray/memoryview objects larger than this
#: (in bytes) are removed by the cleanup. Environment variable
#: ``PERF_AGENT_EXEC_CLEANUP_SIZE_MB`` (default 20 MB).
EXEC_CLEANUP_SIZE_LIMIT_BYTES = int(float(os.environ.get("PERF_AGENT_EXEC_CLEANUP_SIZE_MB", "20")) * 1024 * 1024)

#: Leaf types the cleanup scan does not traverse.
#: Bytes-like values are checked for size separately and never traversed.
_SCAN_LEAF_TYPES = (str, int, float, complex, bool, type(None), np.generic)
_BYTES_TYPES = (bytes, bytearray, memoryview)


def _is_onnx_instance(value: Any) -> bool:
    """Tell whether a value is an instance of a class from the ``onnx`` package.

    Args:
        value: Any object.

    Returns:
        True for ModelProto, GraphProto, NodeProto, TensorProto and every
        other instance whose class (or a base class) is defined in the
        ``onnx`` package. Modules and classes themselves are not instances.
    """
    if isinstance(value, (types.ModuleType, type)):
        return False
    return any(str(cls.__module__).split(".")[0] == "onnx" for cls in type(value).__mro__)


def _array_footprint_bytes(array: np.ndarray) -> int:
    """Return the bytes an array keeps alive (its base buffer for views).

    Args:
        array: A numpy array, possibly a view.

    Returns:
        ``nbytes`` of the outermost ndarray in the ``.base`` chain, so a small
        view of a huge array counts as the huge array it pins in memory.
    """
    while isinstance(array.base, np.ndarray):
        array = array.base
    return array.nbytes


def preprocess_onnx_model(model: onnx.ModelProto) -> None:
    """Normalize a freshly loaded model in place; existing names never change.

    Top-level ``Constant`` nodes become initializers named after their output
    tensor (one feeding a graph output, or holding a sparse/string value,
    stays a node), unnamed nodes get a deterministic ``<op_type><n>`` name
    that skips names already taken, and float64 initializers are downcast to
    float32 (TensorRT does not run fp64).

    Args:
        model: The model to normalize.

    Returns:
        None.
    """
    graph_outputs = {output.name for output in model.graph.output}
    for index in reversed(range(len(model.graph.node))):
        node = model.graph.node[index]
        if node.op_type != "Constant" or node.domain not in ("", "ai.onnx") or node.output[0] in graph_outputs:
            continue
        attribute = node.attribute[0]
        if attribute.name == "value":
            tensor = onnx.TensorProto()
            tensor.CopyFrom(attribute.t)
        elif attribute.name in ("value_float", "value_floats"):
            value = attribute.f if attribute.name == "value_float" else list(attribute.floats)
            tensor = onnx.numpy_helper.from_array(np.array(value, dtype=np.float32))
        elif attribute.name in ("value_int", "value_ints"):
            value = attribute.i if attribute.name == "value_int" else list(attribute.ints)
            tensor = onnx.numpy_helper.from_array(np.array(value, dtype=np.int64))
        else:
            continue
        tensor.name = node.output[0]
        model.graph.initializer.append(tensor)
        del model.graph.node[index]

    taken = {node.name for node in model.graph.node if node.name}
    counters = {}
    for node in model.graph.node:
        if node.name:
            continue
        while True:
            counters[node.op_type] = counters.get(node.op_type, 0) + 1
            name = f"{node.op_type}{counters[node.op_type]}"
            if name not in taken:
                break
        node.name = name
        taken.add(name)

    for initializer in model.graph.initializer:
        if initializer.data_type == onnx.TensorProto.DOUBLE:
            array = onnx.numpy_helper.to_array(initializer).astype(np.float32)
            initializer.CopyFrom(onnx.numpy_helper.from_array(array, initializer.name))


def linked_external_data_files(onnx_model_path: str) -> list[str]:
    """List a model's external weight files that are symbolic or hard links.

    onnx (>= 1.21) refuses to read such files; this names them so the error
    can tell the user which files to copy.

    Args:
        onnx_model_path: Path of the ``.onnx`` file.

    Returns:
        The sorted paths of the external-data files next to the model that
        are symlinks or have more than one hard link (empty when there are
        none or the model cannot be parsed).
    """
    from onnx.external_data_helper import ExternalDataInfo, _get_all_tensors, uses_external_data

    try:
        model = onnx.load(onnx_model_path, load_external_data=False)
    except Exception:
        return []
    base_dir = os.path.dirname(os.path.abspath(onnx_model_path))
    locations = {ExternalDataInfo(tensor).location for tensor in _get_all_tensors(model) if uses_external_data(tensor)}
    linked = []
    for location in locations:
        path = os.path.join(base_dir, location)
        if os.path.islink(path) or (os.path.isfile(path) and os.stat(path).st_nlink > 1):
            linked.append(path)
    return sorted(linked)


class AgentEnvironment:
    """A named, persistent Python namespace for LLM-generated code."""

    #: All environments in this process, keyed by name (e.g. ``env_001``).
    environments: Dict[str, "AgentEnvironment"] = {}

    # Lines printed via the redirected `print` during code execution.
    # Thread-local because a read-only /ask fork may execute concurrently
    # with the main agent; each thread captures its own output. Class-level
    # (not per-environment) because generated code may print through helper
    # closures captured from other environments.
    _print_capture = threading.local()

    @classmethod
    def _printed_messages(cls) -> list:
        """Return this thread's captured-print buffer (created on demand)."""
        if not hasattr(cls._print_capture, "messages"):
            cls._print_capture.messages = []
        return cls._print_capture.messages

    def __init__(self, description: str, parent_env: str = None):
        """Create and register an environment.

        Args:
            description: Why the environment exists (shown to agents).
            parent_env: Name of the environment this one was cloned from.

        Returns:
            None.
        """
        self.name = alloc_new_env_id()
        self.description = description
        self.parent_env = parent_env
        #: The persistent namespace executed code runs in.
        self.global_variables = self._build_initial_globals()
        #: The built-in entries, kept to tell them apart from variables the
        #: executed code created (the cleanup never touches built-ins).
        self.builtin_variables = dict(self.global_variables)
        #: Serializes executions in this namespace: running code and the
        #: post-execution memory cleanup form one step, and clones copy the
        #: namespace only between executions. /ask forks never take it - they
        #: run in a private snapshot (see private_snapshot).
        self.exec_lock = threading.RLock()
        #: Whether executions end with the memory cleanup (off for snapshots,
        #: whose objects are shared with the source environment).
        self.memory_cleanup = True
        AgentEnvironment.environments[self.name] = self

    @classmethod
    def private_snapshot(cls, source_name: str) -> "AgentEnvironment":
        """Create an unregistered snapshot of an environment for a read-only /ask.

        The snapshot gets its own built-ins and namespace dict holding the
        source's runtime variables (copied in one atomic ``dict.copy``, so it
        never waits for - or blocks - code running in the source). The
        objects themselves are shared, not copied: an /ask must not modify
        them in place. Executions in the snapshot skip the memory cleanup
        (it would prune objects the source still uses); the snapshot is
        disposed together with its /ask fork.

        Args:
            source_name: Name of the environment to snapshot.

        Returns:
            The snapshot; it reports the source's name as ``env_name``.

        Raises:
            ValueError: When the environment does not exist.
        """
        if source_name not in cls.environments:
            raise ValueError(f"Environment {source_name} not found.")
        source = cls.environments[source_name]
        source_variables = source.global_variables.copy()

        snapshot = cls.__new__(cls)
        snapshot.name = source.name
        snapshot.description = source.description
        snapshot.parent_env = source.parent_env
        snapshot.global_variables = snapshot._build_initial_globals()
        snapshot.builtin_variables = dict(snapshot.global_variables)
        snapshot.exec_lock = threading.RLock()
        snapshot.memory_cleanup = False
        for key, value in source_variables.items():
            is_builtin = key in source.builtin_variables and source.builtin_variables[key] is value
            if not is_builtin and not (key.startswith("__") and key.endswith("__")):
                snapshot.global_variables[key] = value
        return snapshot

    def _build_initial_globals(self) -> dict:
        """Assemble the built-in namespace exposed to LLM-generated code.

        Returns:
            The dict of built-in variables, modules and functions the
            environment's namespace starts with.
        """

        def get_env_variable(env_name: str, variable_name: str) -> Any:
            """Read a variable from another environment by name.

            Args:
                env_name: Name of the environment to read from.
                variable_name: Variable name in that environment.

            Returns:
                The variable's value, or None when it does not exist.
            """
            if env_name not in AgentEnvironment.environments:
                raise ValueError(f"Environment {env_name} not found.")
            return AgentEnvironment.environments[env_name].global_variables.get(variable_name)

        def load_raw_history(agent_name: str = "", tool_call_id: str = "", contains: str = "") -> list[dict]:
            """Recover original messages from the session's raw history.

            Context compaction clears old tool results and summarizes old
            messages, but every original message stays in the raw history.

            Args:
                agent_name: Only messages of this agent (empty: all agents).
                tool_call_id: Only the call and the result of this tool call.
                contains: Only messages containing this substring.

            Returns:
                The matching original messages (dicts with ``role``,
                ``content``, ``agent`` and, where present, ``tool_calls`` /
                ``tool_call_id`` / ``name``), in order.
            """
            session = runtime_state.session
            if session is None or session.config is None:
                raise RuntimeError("This harness keeps no raw history; the conversation lives in the driving harness.")
            return compaction.search_raw_history(session.config.history_raw_file, agent_name, tool_call_id, contains)

        def load_onnx_from_url(url: str) -> onnx.ModelProto:
            """Download and parse an ONNX model.

            Args:
                url: HTTP(S) URL of the ``.onnx`` file.

            Returns:
                The parsed model, preprocessed like ``load_onnx_from_path``;
                raises on HTTP or parse failure.
            """
            response = httpx.get(url, timeout=30)
            response.raise_for_status()
            onnx_model = onnx.load(BytesIO(response.content))
            preprocess_onnx_model(onnx_model)
            return onnx_model

        def print_message(*args, **kwargs):
            """Capture ``print`` output as the tool result instead of stdout.

            Args:
                *args: Values to print, joined with spaces.
                **kwargs: Ignored (``end``/``sep``/``file`` have no effect).

            Returns:
                None.
            """
            AgentEnvironment._printed_messages().append(" ".join(str(item) for item in args))

        return {
            "parent_env": self.parent_env,
            "env_name": self.name,
            "env_description": self.description,
            "np": np,
            "os": os,
            "sys": sys,
            "onnx": onnx,
            "Counter": Counter,
            "numpy_helper": numpy_helper,
            "run_tensorrt_profiling": self.run_tensorrt_profiling,
            "get_env_variable": get_env_variable,
            "load_onnx_from_path": AgentEnvironment.load_onnx_from_path,
            "save_onnx_model": AgentEnvironment.save_onnx_model,
            "load_onnx_from_url": load_onnx_from_url,
            "load_raw_history": load_raw_history,
            "print": print_message,
            "build_consumers_producers_and_initializer_maps": AgentEnvironment.build_consumers_producers_and_initializer_maps,
        }

    @staticmethod
    def build_consumers_producers_and_initializer_maps(onnx_model: onnx.ModelProto):
        """Build lookup maps for graph traversal.

        Args:
            onnx_model: The model to index.

        Returns:
            ``(consumers, producers, initializer_maps, name_to_node)`` where
            ``consumers`` maps tensor name -> consuming nodes, ``producers``
            maps tensor name -> producing node, ``initializer_maps`` maps
            initializer name -> TensorProto and ``name_to_node`` maps node
            name -> NodeProto.
        """
        consumers: dict[str, list] = {}
        producers: dict[str, Any] = {}
        initializer_maps: dict[str, Any] = {}
        name_to_node: dict[str, Any] = {}
        for initializer in onnx_model.graph.initializer:
            initializer_maps[initializer.name] = initializer

        for node in onnx_model.graph.node:
            for input_name in node.input:
                if input_name == "":
                    continue
                consumers.setdefault(input_name, []).append(node)

            for output_name in node.output:
                producers[output_name] = node

            name_to_node[node.name] = node
        return consumers, producers, initializer_maps, name_to_node

    @staticmethod
    def load_onnx_from_path(onnx_model_path: str) -> onnx.ModelProto:
        """Load an ONNX file and preprocess it for analysis and editing.

        The model is preprocessed with :func:`preprocess_onnx_model`; every
        existing name is kept, so names stay comparable with the user's
        original model, profiling results and PerfView. Lookup maps for graph
        traversal come from :meth:`build_consumers_producers_and_initializer_maps`.

        Args:
            onnx_model_path: Path of the ``.onnx`` file.

        Returns:
            The preprocessed model.

        Raises:
            ValueError: When onnx refuses an external weight file because it
                is a symbolic or hard link; the message names the files and
                how to make regular copies.
        """
        try:
            onnx_model = onnx.load(onnx_model_path)
        except onnx.checker.ValidationError as error:
            linked = linked_external_data_files(onnx_model_path)
            if not linked:
                raise
            raise ValueError(
                f"Cannot load {onnx_model_path}: its external weight file(s) {linked} are symbolic or hard "
                f"links, which onnx {onnx.__version__} refuses to read (path-traversal protection). Copy the "
                "model and its weights into regular files (e.g. `cp -L` into a new folder) and load the copy."
            ) from error
        preprocess_onnx_model(onnx_model)
        return onnx_model

    @staticmethod
    def save_onnx_model(onnx_model: onnx.ModelProto, onnx_model_path: str) -> str:
        """Write a model to disk with its weights in a sibling external-data file.

        External data keeps every model savable regardless of size (a plain
        ``onnx.save`` fails above the 2 GB protobuf limit). The weights go to
        ``<stem>.data`` next to ``onnx_model_path`` (``a/b.onnx`` ->
        ``a/b.data``). The external-data save strips the weights out of the
        proto it writes, so a private copy is written and the caller's model
        stays intact.

        Args:
            onnx_model: The model to write; it is not modified.
            onnx_model_path: Destination ``.onnx`` path; its directory must
                exist.

        Returns:
            ``onnx_model_path``, so the call can initialize the variable that
            keeps the path.
        """
        copied_model = deepcopy(onnx_model)
        onnx.save(
            copied_model,
            onnx_model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=os.path.splitext(os.path.basename(onnx_model_path))[0] + ".data",
        )
        del copied_model
        return onnx_model_path

    def runtime_variable_names(self) -> list[str]:
        """List the variables executed code created (or rebound) in this environment.

        Returns:
            Names whose value is not the original built-in object, excluding
            dunder entries such as ``__builtins__``. Names that merely start
            with ``__`` (the ``__ask_`` variables of /ask forks) are runtime
            variables like any other.
        """
        return [
            name
            for name, value in list(self.global_variables.items())
            if not (name.startswith("__") and name.endswith("__"))
            and not (name in self.builtin_variables and self.builtin_variables[name] is value)
        ]

    def cleanup_memory(self) -> int:
        """Remove ONNX objects and large arrays/bytes from the runtime variables.

        A variable that itself is an ONNX instance, or a numpy array or
        bytes-like object above
        :data:`EXEC_CLEANUP_SIZE_LIMIT_BYTES` is deleted; inside any other
        variable only the offending members are removed (see
        :class:`_MemoryPruner`), so the rest of the data survives. Built-ins,
        environments and their namespaces are never touched. Does nothing
        when :data:`EXEC_MEMORY_CLEANUP_ENABLED` is off. Never raises: a
        variable whose objects refuse inspection is left as it is.

        Returns:
            The number of removed variables and members.
        """
        if not EXEC_MEMORY_CLEANUP_ENABLED or not self.memory_cleanup:
            return 0
        pruner = _MemoryPruner(opaque=[self.global_variables, self.builtin_variables])
        for name in self.runtime_variable_names():
            value = self.global_variables.get(name)
            try:
                kept = pruner.prune(value)
            except Exception:
                # An object that refuses inspection keeps its value: the
                # cleanup must never cost the execution its output or make
                # every later execution in this environment fail.
                continue
            if kept is _REMOVE:
                self.global_variables.pop(name, None)
            elif kept is not value:
                self.global_variables[name] = kept
        removed = pruner.removed_count
        del pruner  # its memo pins every visited original
        if removed:
            # Executed code can leave the removed objects in reference
            # cycles (e.g. functions whose __globals__ is this namespace).
            gc.collect()
        return removed

    def dispose(self) -> None:
        """Unregister this environment and release its namespace memory.

        Clearing ``global_variables`` breaks the namespace's reference
        cycles (it holds bound methods of this environment and functions
        whose ``__globals__`` is the namespace itself), so everything in it
        is freed by reference counting immediately, without waiting for a
        full garbage collection.

        Returns:
            None.
        """
        # A private snapshot shares its source's name but is not registered.
        if AgentEnvironment.environments.get(self.name) is self:
            del AgentEnvironment.environments[self.name]
        self.global_variables.clear()
        self.builtin_variables.clear()

    @staticmethod
    async def clone(name: str, description: str) -> Tuple["AgentEnvironment", list[str]]:
        """Clone an environment together with its runtime variables.

        Every variable executed code created in the source is deep-copied
        with one shared memo (aliasing between variables is preserved). The
        memo is pre-seeded so that modules - also when nested inside
        containers - are shared instead of copied, other environments stay
        shared, and references to the source environment or its namespace
        are redirected to the clone's. A variable that still cannot be
        deep-copied is shared by reference instead.

        Args:
            name: Source environment name.
            description: Description of the new environment.

        Returns:
            ``(new_env, shared)``: the new environment (fresh built-ins,
            copied variables) and ``"name (reason)"``
            for every variable that was shared instead of deep-copied.
        """
        if name not in AgentEnvironment.environments:
            raise ValueError(f"Environment {name} not found.")

        env = AgentEnvironment.environments[name]
        new_env = AgentEnvironment(description, env.name)
        shared = []
        try:
            memo: dict = {id(module): module for module in list(sys.modules.values()) if module is not None}
            memo.update({id(other): other for other in list(AgentEnvironment.environments.values())})
            memo[id(env)] = new_env
            memo[id(env.global_variables)] = new_env.global_variables
            memo[id(env.builtin_variables)] = new_env.builtin_variables
            # Copy between executions only: code running in the source from
            # another thread (an /ask fork) would mutate it mid-copy.
            with env.exec_lock:
                for key in env.runtime_variable_names():
                    value = env.global_variables[key]
                    memo_keys = set(memo)
                    try:
                        new_env.global_variables[key] = deepcopy(value, memo)
                    except (TypeError, CopyError, AttributeError, ValueError) as e:
                        # Drop the partial copies this attempt left in the memo.
                        for memo_key in set(memo) - memo_keys:
                            del memo[memo_key]
                        new_env.global_variables[key] = value
                        shared.append(f"{key} ({type(e).__name__}: {e})")
        except BaseException:
            # The constructor registered the clone in the class registry;
            # a failed copy (e.g. MemoryError) must not leave that
            # half-built environment behind.
            new_env.dispose()
            raise
        return new_env, shared

    def run_tensorrt_profiling(
        self,
        agent_name: str,
        model: onnx.ModelProto,
        is_subgraph_profiling: bool,
        purpose: str,
        trt_input_formats: str = "",
        trt_output_formats: str = "",
        trt_dynamic_shape_options: dict[str, str] = {},
        plugins: list[str] = [],
        build_precisions: list[str] = [],
        input_tensors_dict: dict[str, np.ndarray] = {},
        requires_output_tensors: bool = False,
    ) -> dict:
        """Profile ``model`` with trtexec; see :func:`perf_agent.profiling.run_tensorrt_profiling`.

        Exposed to LLM-generated code inside the environment namespace, so the
        signature is part of the prompt contract and must stay stable.

        Args:
            agent_name: Agent whose config provides the profiling settings.
            model: The ONNX model to profile.
            is_subgraph_profiling: Whether ``model`` is a subgraph of the
                model the user asked to optimize.
            purpose: Free-text purpose recorded with the result.
            trt_input_formats / trt_output_formats: IO format strings.
            trt_dynamic_shape_options: min/opt/max shape strings.
            plugins: Plugin ids or .so paths to load.
            build_precisions: Precisions for Orin platforms.
            input_tensors_dict: Optional real input tensors (``--loadInputs``).
            requires_output_tensors: Dump and return the inference outputs
                (adds ``--dumpRawBindingsToFile``, lengthening the measured
                latency).

        Returns:
            The result dict of :func:`perf_agent.profiling.run_tensorrt_profiling`.
        """
        return profiling.run_tensorrt_profiling(
            env=self,
            agent_name=agent_name,
            model=model,
            is_subgraph_profiling=is_subgraph_profiling,
            purpose=purpose,
            trt_input_formats=trt_input_formats,
            trt_output_formats=trt_output_formats,
            trt_dynamic_shape_options=trt_dynamic_shape_options,
            plugins=plugins,
            build_precisions=build_precisions,
            input_tensors_dict=input_tensors_dict,
            requires_output_tensors=requires_output_tensors,
        )

    def execute_python_code(self, code: str) -> str:
        """Execute code in this environment's namespace and return its printed output.

        After the execution (successful or not) the memory cleanup runs (see
        :meth:`cleanup_memory`); when it removed anything, the number of
        removed variables/members is reported after the output. Output (or
        the error + traceback on failure) is truncated to
        :data:`EXECUTION_OUTPUT_CHAR_LIMIT` characters before that note is
        appended. Nothing the executed code raises escapes this method:
        ``SystemExit`` (LLM-generated code does call ``sys.exit()``) is
        reported like any other error instead of killing the calling thread.
        Characters that are not valid UTF-8 (lone surrogates from undecodable
        file names) are replaced, so the output can always be recorded and sent.
        Executions in one environment are serialized (:attr:`exec_lock`):
        a call from another thread waits until the running one, cleanup
        included, has finished.

        Args:
            code: Python source to execute.

        Returns:
            The captured ``print`` output or the error report, followed by
            the memory-cleanup note when anything was removed.
        """
        # Executing and cleaning up form one step per namespace (see
        # exec_lock): a concurrent execution would otherwise lose the
        # variables it is still using to this execution's cleanup.
        with self.exec_lock:
            try:
                AgentEnvironment._printed_messages().clear()
                exec(code, self.global_variables, self.global_variables)
                output = "\n".join(AgentEnvironment._printed_messages())
                AgentEnvironment._printed_messages().clear()
            except (Exception, SystemExit) as e:
                console_output = "\n".join(AgentEnvironment._printed_messages())
                # Structured error report: the traceback goes into a fenced block
                # so both the LLM and the web UI get a clean, readable rendering.
                output = (
                    f"Error to run the python code: {type(e).__name__}: {e}\n\n"
                    f"```text\n{traceback.format_exc().rstrip()}\n```"
                )
                if console_output:
                    output += f"\n\nConsole output before the error:\n\n```text\n{console_output}\n```"

            # Printed values can hold text decoded from raw OS bytes (file
            # names that are not UTF-8 come back from os.listdir as lone
            # surrogates). Such text can be neither written to the history
            # files nor sent to the LLM: keep the output valid UTF-8.
            output = output.encode("utf-8", "replace").decode("utf-8")

            if len(output) > EXECUTION_OUTPUT_CHAR_LIMIT:
                truncated = len(output) - EXECUTION_OUTPUT_CHAR_LIMIT
                output = output[:EXECUTION_OUTPUT_CHAR_LIMIT] + f"\n... (truncated, {truncated} more chars)"
                # Keep the markdown valid when truncation cut a fenced block open.
                if output.count("```") % 2 == 1:
                    output += "\n```"

            removed = self.cleanup_memory()
            if removed:
                output += ("\n\n" if output else "") + f"[memory cleanup] {removed} variables/members removed after execution."
            return output

    @staticmethod
    async def execute(name: str, code: str, *, host_agent, **kwargs) -> str:
        """Tool entry point for ``ExecutePythonCodeInEnv``."""
        if name not in AgentEnvironment.environments:
            raise ValueError(f"Environment {name} not found.")
        return AgentEnvironment.environments[name].execute_python_code(code)

    # ------------------------------------------------------------------
    # PerfView integration
    # ------------------------------------------------------------------

    @staticmethod
    def create_perfview_using_file_path(onnx_file_path: str, view_name: str = None) -> str:
        """Create a PerfView view for a plain ONNX file (no profiling data)."""
        with _create_perfview_lock:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return perfview_cli.create_view(
                view_name=view_name or "perfview_using_file_path",
                profile0={
                    "layerinfo_file": None,
                    "profile_file": None,
                    "build_log_file": None,
                    "trtperf_file": None,
                    "dlsim_xlsx_file": None,
                    "name": None,
                },
                profile1=None,
                onnx_model=onnx_file_path,
                remote_virtual_folder=f"agent_profiling/{timestamp}",
                description=f"Perfview using file path: {onnx_file_path} at {timestamp}",
                files=[],
            )

    @staticmethod
    def create_perfview_using_tensorrt_profiling(profiling_id: str, view_name: str) -> str:
        """Create (or reuse) a PerfView view for a stored profiling result."""
        with _create_perfview_lock:
            if profiling_id not in runtime_state.profiling_results:
                raise ValueError(f"Profiling {profiling_id} not found.")

            profiling_result = runtime_state.profiling_results[profiling_id]
            if "perfview_url" in profiling_result:
                return profiling_result["perfview_url"]

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            url = perfview_cli.create_view(
                view_name=view_name or profiling_id,
                onnx_model=profiling_result["onnx_model_save_path"],
                profile0=dict(
                    profile_file=profiling_result["profile_path"],
                    build_log_file=profiling_result["console_log_path"],
                    trtperf_file=None,
                    dlsim_xlsx_file=None,
                    name=profiling_result["profiling_name"],
                    layerinfo_file=profiling_result["layer_info_path"],
                ),
                remote_virtual_folder=(
                    f"agent_profiling/{timestamp}/{profiling_result['agent_name']}"
                    f"/{profiling_result['env_name']}/{profiling_result['profiling_name']}"
                ),
                description=f"Profiling result of {profiling_result['profiling_name']} at {timestamp}",
                files=[],
            )
            profiling_result["perfview_url"] = url
            return url


#: Marker returned by :meth:`_MemoryPruner.prune` for a value that must go.
_REMOVE = object()


def _is_heavy(value: Any) -> bool:
    """Tell whether a value itself is something the memory cleanup removes.

    Args:
        value: Any object.

    Returns:
        True for an ONNX instance, a numpy array or a
        bytes/bytearray/memoryview whose footprint exceeds
        :data:`EXEC_CLEANUP_SIZE_LIMIT_BYTES`, or a bound method of such an
        object (it keeps the object alive).
    """
    if isinstance(value, _BYTES_TYPES):
        if isinstance(value, memoryview):
            # A view pins its whole underlying buffer; a released one pins
            # nothing (and refuses every access).
            try:
                source = value.obj
            except ValueError:
                return False
            if isinstance(source, np.ndarray):
                return _array_footprint_bytes(source) > EXEC_CLEANUP_SIZE_LIMIT_BYTES
            if isinstance(source, (bytes, bytearray)):
                return len(source) > EXEC_CLEANUP_SIZE_LIMIT_BYTES
            return value.nbytes > EXEC_CLEANUP_SIZE_LIMIT_BYTES
        return len(value) > EXEC_CLEANUP_SIZE_LIMIT_BYTES
    if isinstance(value, (types.MethodType, types.BuiltinMethodType)):
        owner = getattr(value, "__self__", None)
        return owner is not None and not isinstance(owner, types.ModuleType) and _is_heavy(owner)
    if isinstance(value, np.ndarray):
        return _array_footprint_bytes(value) > EXEC_CLEANUP_SIZE_LIMIT_BYTES
    return _is_onnx_instance(value)


class _PendingMembers:
    """A container whose members :class:`_MemoryPruner` is still walking."""

    __slots__ = ("value", "walk")

    def __init__(self, value: Any, walk):
        """Pair a container with the generator that walks its members.

        Args:
            value: The container (or object) being pruned.
            walk: Generator from :meth:`_MemoryPruner._walk_members`; it
                yields each member to prune, receives that member's outcome
                and finally returns the value to keep.

        Returns:
            None.
        """
        self.value = value
        self.walk = walk


class _MemoryPruner:
    """Remove ONNX instances and large arrays/bytes from inside values, in place.

    Only the offending members are removed: dict entries and set elements
    are deleted, list/tuple/deque/object-ndarray elements and closure cells
    are replaced with None (positions stay meaningful), instance attributes
    are deleted. Immutable containers (tuple, frozenset) are rebuilt and the
    rebuilt object replaces the original in its parent. Modules, classes,
    function ``__globals__`` and the opaque objects (environments and their
    namespaces) are never entered. The walk keeps its own stack instead of
    recursing, so arbitrarily deep structures (long linked node chains,
    onnx-graphsurgeon graphs) are pruned like shallow ones.
    """

    def __init__(self, opaque: list):
        """Create a pruner.

        Args:
            opaque: Objects returned untouched and never traversed.

        Returns:
            None.
        """
        #: Number of removed variables/members.
        self.removed_count = 0
        self._opaque_ids = {id(item) for item in opaque}
        # id -> (original, result). Holding the original keeps its id from
        # being reused by objects created during the pass.
        self._memo: dict[int, tuple[Any, Any]] = {}

    def prune(self, value: Any) -> Any:
        """Prune one value.

        Args:
            value: The value to clean.

        Returns:
            :data:`_REMOVE` when the value itself must go; otherwise the value
            to keep (the same object pruned in place, or a rebuilt immutable).
        """
        outcome = self._visit(value)
        if not isinstance(outcome, _PendingMembers):
            return outcome
        stack = [outcome]
        sent = None  # starts a new walk, then carries each member's outcome
        while stack:
            frame = stack[-1]
            try:
                member = frame.walk.send(sent)
            except StopIteration as finished:
                stack.pop()
                self._memo[id(frame.value)] = (frame.value, finished.value)
                sent = finished.value
                continue
            outcome = self._visit(member)
            if isinstance(outcome, _PendingMembers):
                stack.append(outcome)
                sent = None
            else:
                sent = outcome
        return sent

    def _visit(self, value: Any) -> Any:
        """Decide a value at once, or start walking its members.

        Args:
            value: The value to clean.

        Returns:
            :data:`_REMOVE` or the value to keep when no walk is needed (a
            leaf, heavy or opaque value, or one already visited), otherwise a
            :class:`_PendingMembers` for the value.
        """
        if isinstance(value, _BYTES_TYPES):  # includes np.bytes_ scalars
            if _is_heavy(value):
                self.removed_count += 1
                return _REMOVE
            return value
        if isinstance(value, _SCAN_LEAF_TYPES) or id(value) in self._opaque_ids:
            return value
        if isinstance(value, AgentEnvironment):
            return value
        if _is_heavy(value):
            self.removed_count += 1
            return _REMOVE
        if id(value) in self._memo:
            return self._memo[id(value)][1]
        self._memo[id(value)] = (value, value)  # in progress: cycles see the original
        return _PendingMembers(value, self._walk_members(value))

    def _walk_items(self, items: list):
        """Walk positional items, replacing removed ones with None.

        Args:
            items: The items.

        Yields:
            Each item to prune; receives its outcome.

        Returns:
            ``(new_items, changed)``.
        """
        new_items, changed = [], False
        for item in items:
            kept = yield item
            if kept is _REMOVE:
                kept = None
            changed = changed or kept is not item
            new_items.append(kept)
        return new_items, changed

    def _walk_members(self, value: Any):
        """Walk the members of a non-leaf, non-heavy value and prune them.

        Args:
            value: The container or object.

        Yields:
            Each member to prune; receives its outcome (:data:`_REMOVE` or
            the value to keep in its place).

        Returns:
            The value to keep (``value`` itself or a rebuilt immutable).
        """
        if isinstance(value, dict):
            for key, item in list(value.items()):
                if (yield key) is not key:
                    del value[key]
                    continue
                kept = yield item
                if kept is _REMOVE:
                    del value[key]
                elif kept is not item:
                    value[key] = kept
            return value
        if isinstance(value, (list, collections.deque)):
            new_items, changed = yield from self._walk_items(list(value))
            if changed:
                for index, item in enumerate(new_items):
                    value[index] = item
            return value
        if isinstance(value, tuple):
            new_items, changed = yield from self._walk_items(list(value))
            if not changed:
                return value
            if hasattr(type(value), "_fields"):  # namedtuple
                return type(value)(*new_items)
            try:
                return type(value)(new_items)
            except Exception:
                return tuple(new_items)
        if isinstance(value, (set, frozenset)):
            kept_items, changed = [], False
            for item in list(value):
                kept = yield item
                changed = changed or kept is not item
                if kept is not _REMOVE:
                    kept_items.append(kept)
            if not changed:
                return value
            if isinstance(value, frozenset):
                return frozenset(kept_items)
            value.clear()
            value.update(kept_items)
            return value
        if isinstance(value, np.ndarray):
            if value.dtype == object:
                for index, item in enumerate(list(value.flat)):
                    kept = yield item
                    if kept is not item:
                        value.flat[index] = None if kept is _REMOVE else kept
            return value
        if isinstance(value, types.MethodType):
            yield value.__self__
            return value
        if isinstance(value, types.FunctionType):
            for cell in value.__closure__ or ():
                try:
                    item = cell.cell_contents
                except ValueError:
                    continue  # empty cell
                kept = yield item
                if kept is not item:
                    cell.cell_contents = None if kept is _REMOVE else kept
            if value.__defaults__:
                new_items, changed = yield from self._walk_items(list(value.__defaults__))
                if changed:
                    value.__defaults__ = tuple(new_items)
            for key, item in list((value.__kwdefaults__ or {}).items()):
                kept = yield item
                if kept is not item:
                    value.__kwdefaults__[key] = None if kept is _REMOVE else kept
            return value
        if isinstance(value, (type, types.ModuleType)):
            return value
        try:
            attributes = vars(value)
        except TypeError:
            attributes = {}
        for key, item in list(attributes.items()):
            kept = yield item
            if kept is _REMOVE:
                del attributes[key]
            elif kept is not item:
                attributes[key] = kept
        for cls in type(value).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            for slot in (slots,) if isinstance(slots, str) else slots:
                if slot in ("__dict__", "__weakref__") or not hasattr(value, slot):
                    continue
                item = getattr(value, slot)
                kept = yield item
                if kept is item:
                    continue
                try:
                    if kept is _REMOVE:
                        delattr(value, slot)
                    else:
                        setattr(value, slot, kept)
                except (AttributeError, TypeError):
                    # Frozen dataclasses refuse changes through their own
                    # __setattr__/__delattr__; go around them the way
                    # dataclasses themselves do.
                    object.__setattr__(value, slot, None if kept is _REMOVE else kept)
        return value
