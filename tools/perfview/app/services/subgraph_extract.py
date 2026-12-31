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

"""Extract a subgraph from an ONNX model by 1-based node ids.

The in-process implementation (extract_model_subgraph_from_node_ids) holds
the GIL for the whole run: onnx shape inference and protobuf parsing are
C++ calls that never release it, so extracting from a large model froze the
entire uvicorn worker (event loop included) for many seconds and starved
every other request. Server endpoints must therefore use
extract_model_subgraph_in_subprocess, which runs the same code in a child
process (worker stays responsive, peak memory is returned to the OS on
exit) and serializes extractions machine-wide through an advisory lock so
concurrent clicks cannot stack gigabyte-sized peaks into an OOM.

CLI (used by the subprocess wrapper):
    python -m app.services.subgraph_extract <model_path> <output_path> <ids_csv>
"""
import os
import subprocess
import sys
from io import BytesIO
from tempfile import NamedTemporaryFile

import onnx

from app.core.config import TEMP_DIR
from app.core.fileio import LockedFile
from app.services.model_io import load_model_with_inferred_shapes

# stdout marker the extraction child uses to report external-data locations
# it could not embed (the parent turns it into a user-facing warning).
MISSING_EXTERNAL_DATA_MARKER = "MISSING_EXTERNAL_DATA:"


def extract_model_subgraph_from_node_ids(model_path, node_ids):
    """Slice the model down to node_ids (1-based; empty selects every node).

    Referenced initializers and Constant producers are kept, and dangling
    tensors are promoted to graph inputs/outputs. Externally stored tensor
    data is embedded so the output is self-contained (see
    _embed_external_data); when the data cannot be found the references are
    left as-is and the missing locations are reported instead of failing -
    the model still displays everywhere, only weight-dependent consumers
    (e.g. profiling) may fail.

    Args:
        model_path: Path to the source .onnx model on disk.
        node_ids: Iterable of 1-based node ids to keep; an empty selection
            keeps every node.

    Returns:
        Tuple (bio, filesize, missing_locations): a BytesIO positioned at 0
        containing the serialized subgraph model, its size in bytes, and the
        sorted list of external-data locations that could NOT be embedded
        (empty when the model is fully self-contained).

    Raises:
        Exception: when the model file cannot be loaded.
    """
    try:
        # file-to-file inference: the in-memory variant triples peak memory
        model = load_model_with_inferred_shapes(model_path)
    except Exception:
        raise Exception(f"Failed to load file: {model_path}")

    if model is None:
        raise Exception(f"Failed to load file: {model_path}")

    if len(node_ids) == 0:
        node_ids = range(1, len(model.graph.node) + 1)
    # O(1) membership: callers may pass a plain list of ids.
    node_ids = set(node_ids)

    initializer_mapping = set([item.name for item in model.graph.initializer])
    constant_output_to_nodeid_mapping = {node.output[0]: node_id + 1 for node_id, node in enumerate(model.graph.node) if node.op_type == "Constant"}
    reference_initializers = set()
    reference_constant_node_id = set()
    reference_constant_inp = set()
    for i, node in enumerate(model.graph.node):
        node_id = i + 1
        if node_id in node_ids:
            for inp in node.input:
                if inp in initializer_mapping:
                    reference_initializers.add(inp)
                elif inp in constant_output_to_nodeid_mapping:
                    reference_constant_node_id.add(constant_output_to_nodeid_mapping[inp])
                    reference_constant_inp.add(inp)

    # Rebuild the repeated fields in one pass: per-element del shifts the tail
    # and is quadratic when most of a large graph is dropped.
    kept_nodes = [node for i, node in enumerate(model.graph.node)
                  if (i + 1) in node_ids or (i + 1) in reference_constant_node_id]
    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)

    kept_initializers = [init for init in model.graph.initializer if init.name in reference_initializers]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)

    input_to_node = {}
    output_to_node = {}
    for node in model.graph.node:
        for inp in node.input:
            if inp != "":
                input_to_node[inp] = node

        for out in node.output:
            output_to_node[out] = node

    network_outputs = {item.name: item for item in model.graph.output}
    undefined_inputs = []
    undefined_outputs = []
    for inp in input_to_node:
        if inp not in output_to_node and inp not in reference_initializers and inp not in reference_constant_inp:
            undefined_inputs.append(inp)

    for out in output_to_node:
        if out in input_to_node and out in network_outputs or out not in input_to_node:
            undefined_outputs.append(out)

    tensor_info_mapping = {item.name: item for item in model.graph.value_info}
    for inp in model.graph.input:
        tensor_info_mapping[inp.name] = inp

    for out in model.graph.output:
        tensor_info_mapping[out.name] = out

    for i in range(len(model.graph.input) - 1, -1, -1):
        if model.graph.input[i].name not in undefined_inputs:
            del model.graph.input[i]
        else:
            del undefined_inputs[undefined_inputs.index(model.graph.input[i].name)]

    for i in range(len(model.graph.output) - 1, -1, -1):
        if model.graph.output[i].name not in undefined_outputs:
            del model.graph.output[i]
        else:
            del undefined_outputs[undefined_outputs.index(model.graph.output[i].name)]

    for inp in undefined_inputs:
        if inp in tensor_info_mapping:
            info = tensor_info_mapping[inp]
            model.graph.input.append(onnx.ValueInfoProto(name=inp, type=info.type))
        else:
            model.graph.input.append(onnx.ValueInfoProto(name=inp))

    for out in undefined_outputs:
        if out in tensor_info_mapping:
            info = tensor_info_mapping[out]
            model.graph.output.append(onnx.ValueInfoProto(name=out, type=info.type))
        else:
            model.graph.output.append(onnx.ValueInfoProto(name=out))

    missing_locations = _embed_external_data(model, model_path)

    bio = BytesIO()
    onnx.save_model(model, bio)
    filesize = bio.tell()
    bio.seek(0, 0)
    del model
    return bio, filesize, missing_locations


def _embed_external_data(model, model_path):
    """Embed externally stored tensor data into the model proto in place.

    Models saved with external data keep only a reference (e.g. location
    "model.data" + offset) inside each TensorProto; the model was loaded with
    load_external_data=False, so serializing it as-is produces a file no
    consumer can load without that side file - exactly what happens when the
    extracted model is shipped to another machine (the perf agent board).
    The data files are resolved next to the source model; when they cannot
    be found the model is left untouched and the missing locations are
    returned so callers can warn - viewing keeps working without weights,
    only weight-dependent consumers (profiling) may fail later.

    Args:
        model: The (already sliced) onnx.ModelProto, modified in place.
        model_path: Path of the source model; external locations resolve
            against its directory.

    Returns:
        Sorted list of external-data locations that could not be embedded
        (empty when everything was embedded or nothing was external).
    """
    from onnx.external_data_helper import (
        ExternalDataInfo, convert_model_from_external_data,
        load_external_data_for_model, uses_external_data, _get_all_tensors)

    external_tensors = [t for t in _get_all_tensors(model) if uses_external_data(t)]
    if len(external_tensors) == 0:
        return []
    locations = sorted({ExternalDataInfo(t).location for t in external_tensors})
    base_dir = os.path.dirname(os.path.abspath(model_path))
    missing = [loc for loc in locations if not os.path.exists(os.path.join(base_dir, loc))]
    if len(missing) > 0:
        return missing
    load_external_data_for_model(model, base_dir)
    convert_model_from_external_data(model)
    return []


def extract_model_subgraph_in_subprocess(model_path, node_ids, timeout=600):
    """Run extract_model_subgraph_from_node_ids in a child process.

    Keeps the calling server worker responsive (the extraction's C++ phases
    hold the GIL) and returns the extraction's memory to the OS when the
    child exits. A machine-wide advisory lock serializes extractions so
    several concurrent requests cannot multiply the ~1 GB peak into an OOM;
    queued callers wait on the lock with exponential backoff.

    Args:
        model_path: Path to the source .onnx model on disk.
        node_ids: Iterable of 1-based node ids to keep; empty keeps all.
        timeout: Maximum seconds the child may run before it is killed.

    Returns:
        Tuple (bio, filesize, missing_locations): a BytesIO positioned at 0
        containing the serialized subgraph model, its size in bytes, and the
        list of external-data locations that could not be embedded (empty
        when the model is self-contained; see
        extract_model_subgraph_from_node_ids).

    Raises:
        RuntimeError: when the child process fails or times out.
        TimeoutError: when the serialization lock cannot be acquired.
    """
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    with NamedTemporaryFile(dir=TEMP_DIR, suffix=".onnx", delete=False) as tf:
        output_path = tf.name
    lock_path = os.path.join(TEMP_DIR, "subgraph_extract.lock")
    try:
        # max_retries=12 with doubling delay waits up to ~7 minutes in total,
        # enough for a handful of queued large extractions.
        with LockedFile(lock_path, "a", max_retries=12):
            command = [sys.executable, "-m", "app.services.subgraph_extract",
                       model_path, output_path, ",".join(str(i) for i in node_ids)]
            result = subprocess.run(command, env=env, cwd=repo_root, timeout=timeout,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
            raise RuntimeError("Subgraph extraction failed: " + (detail[-1] if detail else "unknown error"))
        missing_locations = []
        for line in result.stdout.decode("utf-8", "replace").splitlines():
            if line.startswith(MISSING_EXTERNAL_DATA_MARKER):
                missing_locations = [loc for loc in line[len(MISSING_EXTERNAL_DATA_MARKER):].split(",") if loc != ""]
        with open(output_path, "rb") as f:
            data = f.read()
        return BytesIO(data), len(data), missing_locations
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Subgraph extraction timed out after {timeout}s.")
    finally:
        if os.path.exists(output_path):
            os.remove(output_path)


def _cli_main():
    """CLI entry point: extract a subgraph and write it to a file.

    Argv: <model_path> <output_path> <ids_csv> - ids_csv is a
    comma-separated list of 1-based node ids (an empty string keeps every
    node). External-data locations that could not be embedded are reported
    on stdout as one MISSING_EXTERNAL_DATA_MARKER line.

    Returns:
        None. Exits non-zero with the error on stderr when extraction fails.
    """
    model_path, output_path, ids_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    node_ids = set(int(i) for i in ids_csv.split(",") if i != "")
    bio, _, missing_locations = extract_model_subgraph_from_node_ids(model_path, node_ids)
    if len(missing_locations) > 0:
        print(MISSING_EXTERNAL_DATA_MARKER + ",".join(missing_locations), flush=True)
    with open(output_path, "wb") as f:
        f.write(bio.getbuffer())


if __name__ == "__main__":
    _cli_main()
