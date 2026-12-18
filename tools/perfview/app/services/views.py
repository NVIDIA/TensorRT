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

"""View services: normalizing profiling inputs and building/updating views."""
import json
import math
import os
import re
import shutil
import threading
import traceback
import zipfile
from tempfile import NamedTemporaryFile
from typing import List

import requests
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.common import ApiError, RESPONSE_STATUS_SUCCESS, format_date
from app.core.config import ONNX_LAYOUT_CACHING_ROOT, TEMP_DIR, stored_file_path, view_folder
from app.services.trex_svg import generate_graph_svg
from app.core.fileio import BROWSER_USER_AGENT, LockedFile, extract_file_name_by_url
from app.core.memory import release_free_memory
from app.services.kernel_match import generate_kernel_match_report
from app.services.model_io import load_model_with_inferred_shapes
from app.services.graph_layout import run_graph_layout, write_graph_json
from app.services.storage import (
    attachment_meta,
    download_url_to_temp,
    file_meta,
    get_file_instance,
    load_json_file,
    load_normal_file,
    register_file,
)
from db import dao, schemas


def preprocess_layerinfo_json(layerinfo):
    """Annotate each layer with an ONNXNames list derived from its Metadata or Name.

    The Metadata field is consumed (deleted); Myelin ForeignNode and
    Reformatting CopyNode names are also recognized.

    Args:
        layerinfo: Parsed layerinfo.json dict with a "Layers" list; may be
            None. Non-dict (string) layer entries are skipped.

    Returns:
        The same layerinfo object with an "ONNXNames" list added to each
        dict layer; returned unchanged when None or missing "Layers".
    """
    if layerinfo is None or "Layers" not in layerinfo:
        return layerinfo

    onnx_name_parser = re.compile(r"\[ONNX Layer: ([^\]]+)\]")
    myelin_parser = re.compile(r"\{ForeignNode\[(.*?)\.\.\.(.*?)\]\}")
    layers = layerinfo["Layers"]
    for layer in layers:
        if isinstance(layer, str):
            print(f"Skip layer [{layer}] during preprocess layerinfo json, as it isn't a dict object.")
            continue

        onnx_names = []
        if "Metadata" in layer:
            metadata = layer["Metadata"]
            onnx_names = onnx_name_parser.findall(metadata)
            del layer["Metadata"]

        if len(onnx_names) == 0 and "LayerType" in layer and "Name" in layer and layer["Name"].find("{ForeignNode[") != -1:
            myelin_names = myelin_parser.findall(layer["Name"])
            if len(myelin_names) > 0:
                onnx_names = list(myelin_names[0])

        if len(onnx_names) == 0 and "Name" in layer:
            layer_name = layer["Name"]
            onnx_names = layer_name.split(" + ")
            if layer_name.startswith("Reformatting CopyNode for Input Tensor") or layer_name.startswith("Reformatting CopyNode for Output Tensor"):
                p = layer_name.find(" to ")
                if p != -1:
                    layer_name = layer_name[p+4:]
                    onnx_names = layer_name.split(" + ")
                    for i in range(len(onnx_names)):
                        if onnx_names[i].startswith("reshape_before_"):
                            onnx_names[i] = onnx_names[i][len("reshape_before_"):]
                        elif onnx_names[i].startswith("reshape_after_"):
                            onnx_names[i] = onnx_names[i][len("reshape_after_"):]

        layer["ONNXNames"] = onnx_names
    return layerinfo


def preprocess_profile_json(profile):
    """Convert the profile list into a dict keyed by layer name, assigning 0-based "idd" positions.

    Args:
        profile: Parsed profile.json — a list of per-layer dicts each holding
            at least a "name" key; may be None.

    Returns:
        Dict mapping layer name to its (mutated) profile item, each item
        gaining an "idd" key with its 0-based list position. Items without a
        "name" key are dropped. None when profile is None.
    """
    if profile is None:
        return None

    for i, item in enumerate(profile):
        item["idd"] = i

    return {item["name"]: item for item in profile if "name" in item}


def parse_performance_summary(buildlog_content):
    """Extract the trtexec performance summary block and the median GPU latency.

    Args:
        buildlog_content: Full text of a trtexec build log containing an
            "=== Performance summary ===" section.

    Returns:
        Tuple (summary_text, gpu_latency_median). summary_text is the
        cleaned-up summary block (the "[I] " prefixes stripped, lines joined
        with newlines); gpu_latency_median is the "median = X ms" GPU Compute
        Time value in milliseconds as a float. Both are None when the summary
        block cannot be located; gpu_latency_median alone is None when the
        median value is absent.
    """
    start = buildlog_content.find("=== Performance summary ===")
    mid = buildlog_content.find("Total GPU Compute Time:", start + len("=== Performance summary ===") + 1) if start != -1 else -1
    end = buildlog_content.find("\n", mid) if mid != -1 else -1
    if end == -1:
        return None, None

    gpu_latency_median = None
    cleanup_lines = []
    for line in buildlog_content[start:end].strip().split("\n"):
        p = line.find("[I] ")
        if p == -1:
            continue
        line = line[p+4:]
        cleanup_lines.append(line)

        if line.find("GPU Compute Time: ") != -1:
            p = line.find("median = ")
            if p != -1:
                q = line.find(" ms", p)
                if q != -1:
                    gpu_latency_median = float(line[p + len("median = "):q])

    return "\n".join(cleanup_lines), gpu_latency_median


def read_performance_summary(buildlog_path):
    """Read a build log file and parse its performance summary.

    Args:
        buildlog_path: Filesystem path of the trtexec build log; read under
            a file lock.

    Returns:
        Tuple (summary_text, gpu_latency_median) as produced by
        parse_performance_summary (either element may be None).
    """
    with LockedFile(buildlog_path, "r") as f:
        return parse_performance_summary(f.read())


def convert_attachments(db: Session, metadata):
    """Replace the file-id list in metadata["attachments"] with attachment metadata dicts.

    Args:
        db: Database session.
        metadata: View metadata dict whose optional "attachments" key holds a
            list of file ids; mutated in place. Ids of missing files are
            silently dropped.

    Returns:
        True when the metadata contained a non-empty attachments list (and it
        was converted), False otherwise.
    """
    new_attachments = []
    file_ids = metadata.get("attachments", [])
    if len(file_ids) == 0:
        return False

    for file_id in file_ids:
        file = dao.find_file_by_id(db, file_id)
        if file is None:
            continue

        new_attachments.append(attachment_meta(file))
    metadata["attachments"] = new_attachments
    return True


def _missing_required_files(items, with_kernel_match_report):
    """Check whether any required input file is missing.

    Args:
        items: Tuple (model, profile, layerinfo, profile_compared,
            layerinfo_compared) of file ids or loaded handles (None = absent).
        with_kernel_match_report: When True all five items are required;
            otherwise only the model is.

    Returns:
        True when a required item is None, False otherwise.
    """
    model, profile, layerinfo, profile_compared, layerinfo_compared = items
    if with_kernel_match_report:
        return any(item is None for item in [model, profile, layerinfo, profile_compared, layerinfo_compared])
    return model is None


def _load_view_inputs(db: Session, metadata, additions):
    """Load and normalize every referenced input file into `additions`.

    Args:
        db: Database session.
        metadata: View metadata dict holding file ids under keys such as
            model, buildlog(_compared), layerinfo(_compared) and
            profile(_compared).
        additions: Dict populated in place with the parsed and preprocessed
            file contents keyed by the same names.

    Returns:
        Dict of loaded handles for keys model, buildlog, buildlog_compared,
        layerinfo, profile, layerinfo_compared and profile_compared. Each
        value is what the underlying loader returned — for model/buildlog a
        (path, file_instance) tuple — or None when absent or unreadable.
    """
    loaded = {}
    loaded["model"] = get_file_instance(db, metadata.get("model"))
    loaded["buildlog"] = load_normal_file(db, additions, "buildlog", metadata.get("buildlog"))
    loaded["buildlog_compared"] = load_normal_file(db, additions, "buildlog_compared", metadata.get("buildlog_compared"))
    loaded["layerinfo"] = load_json_file(db, additions, "layerinfo", metadata.get("layerinfo"))
    additions["layerinfo"] = preprocess_layerinfo_json(additions.get("layerinfo"))
    loaded["profile"] = load_json_file(db, additions, "profile", metadata.get("profile"))
    additions["profile"] = preprocess_profile_json(additions.get("profile"))
    loaded["layerinfo_compared"] = load_json_file(db, additions, "layerinfo_compared", metadata.get("layerinfo_compared"))
    additions["layerinfo_compared"] = preprocess_layerinfo_json(additions.get("layerinfo_compared"))
    loaded["profile_compared"] = load_json_file(db, additions, "profile_compared", metadata.get("profile_compared"))
    additions["profile_compared"] = preprocess_profile_json(additions.get("profile_compared"))
    return loaded


def _compute_kernel_match_metrics(model_proto, additions):
    """Generate the kernel match report and return the metric totals.

    Runs generate_kernel_match_report (ThorU vs OrinX) which stores the
    grouped report into additions["kernel_match"], then sums the per-group
    average-latency differences.

    Args:
        model_proto: Loaded onnx.ModelProto used to map node names to op types.
        additions: Dict holding the preprocessed layerinfo/profile inputs
            (keys layerinfo, profile, layerinfo_compared, profile_compared);
            receives the "kernel_match" report in place.

    Returns:
        Dict with keys total_diff_full_latency (sum over all groups of
        max(ThorU latency - OrinX latency, 0), in ms) and
        total_diff_exclude_empty_latency (same sum restricted to groups with
        at least one OrinX kernel).

    Raises:
        ApiError: when generate_kernel_match_report fails.
    """
    name_mapping = {node.name: node.op_type for node in model_proto.graph.node}
    try:
        generate_kernel_match_report(name_mapping, "ThorU", additions["layerinfo"], additions["profile"], "OrinX", additions["layerinfo_compared"], additions["profile_compared"], additions)
    except Exception as e:
        traceback.print_exc()
        raise ApiError(f"Failed to generate kernel match report: {e}")

    total_diff_full_latency = 0
    total_diff_exclude_empty_latency = 0
    groups = additions["kernel_match"]
    for key in groups:
        group = groups[key]
        ThorU = group["ThorU"]
        OrinX = group["OrinX"]

        sum_of_thoru_latency = sum([item["profile"].get("averageMs", 0) for item in ThorU if "profile" in item])
        sum_of_orinx_latency = sum([item["profile"].get("averageMs", 0) for item in OrinX if "profile" in item])
        total_diff_full_latency += max(sum_of_thoru_latency - sum_of_orinx_latency, 0)

        if len(OrinX) > 0:
            total_diff_exclude_empty_latency += max(sum_of_thoru_latency - sum_of_orinx_latency, 0)

    return dict(
        total_diff_full_latency=total_diff_full_latency,
        total_diff_exclude_empty_latency=total_diff_exclude_empty_latency
    )


# One heavy view build at a time per worker process: concurrent builds multiply
# the peak memory (model proto + graph dict each) and were a main OOM source.
_view_build_semaphore = threading.BoundedSemaphore(1)


def _load_model_proto(model_path):
    """Load an ONNX model with best-effort shape inference (file-to-file).

    Args:
        model_path: Filesystem path of the .onnx model file.

    Returns:
        The loaded onnx.ModelProto with inferred shapes where possible.
    """
    return load_model_with_inferred_shapes(model_path)


def _fill_view_additions_meta(additions, metadata, model_instance, folder, view_name, with_kernel_match_report):
    """Store view_meta and model_meta into additions.

    Args:
        additions: Dict receiving "view_meta" (virtual_folder, name,
            view_type, metadata) and "model_meta" entries in place.
        metadata: Full view metadata dict embedded into view_meta.
        model_instance: Stored-file DB instance of the ONNX model.
        folder: Virtual folder the view lives in.
        view_name: Display name of the view.
        with_kernel_match_report: Whether the view includes a kernel match
            report; selects the view type.

    Returns:
        The view type string: "onnx_with_kernel_match" or "onnx".
    """
    view_type = "onnx_with_kernel_match" if with_kernel_match_report else "onnx"
    additions["view_meta"] = dict(
        virtual_folder=folder,
        name=view_name,
        view_type=view_type,
        metadata=metadata
    )
    additions["model_meta"] = file_meta(model_instance, with_kernel_match_report=with_kernel_match_report)
    return view_type


def _layout_caching_path(model_instance, ignore_cache):
    """Resolve the layout-cache file path for a model.

    Args:
        model_instance: Stored-file DB instance whose signature keys the cache.
        ignore_cache: When True, bypass caching entirely.

    Returns:
        Path "<ONNX_LAYOUT_CACHING_ROOT>/<signature>.json", or None when
        ignore_cache is set.
    """
    if ignore_cache:
        print(f"Ignore cache for: {model_instance.signature}")
        return None
    return os.path.join(ONNX_LAYOUT_CACHING_ROOT, f"{model_instance.signature}.json")


def _sum_profile_latency(profile_data):
    """Sum the per-layer median latencies of a preprocessed profile.

    Args:
        profile_data: Dict mapping layer name to profile item (each item may
            hold a "medianMs" value in milliseconds); may be None.

    Returns:
        Total of the "medianMs" values in ms (missing values count as 0), or
        None when profile_data is None.
    """
    if profile_data is None:
        return None
    return sum(item.get("medianMs", 0) for item in profile_data.values())


def update_onnx_view(db: Session, view_id: int, metadata):
    """Rebuild an existing ONNX view (serialized per worker: see _view_build_semaphore).

    Freed heap is returned to the OS afterwards (release_free_memory), on
    success and on failure alike.

    Args:
        db: Database session.
        view_id: Id of the view to update.
        metadata: Partial metadata dict; None values keep the stored ones.

    Returns:
        {"view_id": ..., "metrics": {...}} from _update_onnx_view_impl.

    Raises:
        ApiError: propagated from _update_onnx_view_impl on any failure.
    """
    try:
        with _view_build_semaphore:
            return _update_onnx_view_impl(db, view_id, metadata)
    finally:
        # The build's model proto and graph dict are freed by now: hand the
        # pages back so the worker does not keep its build high-water mark.
        release_free_memory()


def _update_onnx_view_impl(db: Session, view_id: int, metadata):
    """Rebuild an existing ONNX view with updated metadata (None values keep the old ones).

    Reloads every referenced file, regenerates the kernel match report and the
    graph layout, and commits the updated view row.

    Args:
        db: Database session.
        view_id: Id of the existing view to rebuild.
        metadata: Metadata dict of file ids and settings; None values keep
            the previously stored ones. Recognized keys include model,
            layerinfo(_compared), profile(_compared), buildlog(_compared),
            folder, name, ignore_cache, with_kernel_match_report (defaults to
            the stored flag) and attachments (file ids appended to the
            view's existing attachments).

    Returns:
        {"view_id": ..., "metrics": {...latency diff totals...}}.

    Raises:
        ApiError: when the view id is unknown, required files are missing or
            unreadable, the ONNX proto fails to load, the kernel match report
            fails, or graph serialization/layout fails.
    """
    view_instance = dao.find_view_by_id(db, view_id)
    if view_instance is None:
        raise ApiError(f"Unknown view_id: {view_id}")

    convert_attachments(db, metadata)
    old_metadata = json.loads(view_instance.meta_data)
    # Attachments named by an update are ADDED to the view's list: an update
    # (the CLI always sends its --files list, usually empty) must not wipe
    # what was attached earlier. Already-attached files are not duplicated.
    new_attachments = metadata.pop("attachments", None) or []
    attachments = old_metadata.get("attachments") or []
    attached_ids = {item["file_id"] for item in attachments}
    old_metadata["attachments"] = attachments + [
        item for item in new_attachments if item["file_id"] not in attached_ids]
    for key in metadata:
        # None means "keep the previous value" during an update.
        if metadata[key] is not None:
            old_metadata[key] = metadata[key]

    metadata = old_metadata
    # The report is a property the view was created with (the create path
    # stores the flag), not something to infer from which files exist: a view
    # built from two layer infos without both profiles is a plain onnx view
    # and must stay updatable as one. Rows without the flag fall back to their
    # view type.
    with_kernel_match_report = bool(metadata.get(
        "with_kernel_match_report", view_instance.view_type == "onnx_with_kernel_match"))
    metadata["with_kernel_match_report"] = with_kernel_match_report
    ignore_cache = metadata.get("ignore_cache", False)

    required = (metadata.get("model"), metadata.get("profile"), metadata.get("layerinfo"),
                metadata.get("profile_compared"), metadata.get("layerinfo_compared"))
    if _missing_required_files(required, with_kernel_match_report):
        if with_kernel_match_report:
            raise ApiError("Missing the required files [all] if with_kernel_match_report")
        raise ApiError("Missing the required file: model.onnx")

    additions = {}
    loaded = _load_view_inputs(db, metadata, additions)
    required = (loaded["model"], loaded["profile"], loaded["layerinfo"],
                loaded["profile_compared"], loaded["layerinfo_compared"])
    if _missing_required_files(required, with_kernel_match_report):
        if with_kernel_match_report:
            raise ApiError("Failed to load the required files [all] if with_kernel_match_report")
        raise ApiError("Failed to read file: model.onnx")

    folder = metadata["folder"]
    view_name = metadata["name"]
    model_path, model_instance = loaded["model"]
    try:
        model_proto = _load_model_proto(model_path)
    except Exception as e:
        traceback.print_exception(e)
        raise ApiError("Failed to load onnx proto.")

    # Recompute the latency-summary metadata the create path also derives, so
    # an update with a new buildlog/profile does not leave stale
    # gpu_latency_median / sum_of_layers_latency behind (the issues panel reads
    # these for its end-to-end impact math).
    if loaded["buildlog"] is not None:
        summary, gpu_latency_median = read_performance_summary(loaded["buildlog"][0])
        if summary is not None:
            metadata["performance_summary"] = summary
        metadata["gpu_latency_median"] = gpu_latency_median
    else:
        metadata["performance_summary"] = None
        metadata["gpu_latency_median"] = None

    if loaded["buildlog_compared"] is not None:
        summary, gpu_latency_median_compared = read_performance_summary(loaded["buildlog_compared"][0])
        if summary is not None:
            metadata["performance_summary_compared"] = summary
        metadata["gpu_latency_median_compared"] = gpu_latency_median_compared
    else:
        metadata["performance_summary_compared"] = None
        metadata["gpu_latency_median_compared"] = None

    metadata["sum_of_layers_latency"] = _sum_profile_latency(additions.get("profile"))
    metadata["sum_of_layers_latency_compared"] = _sum_profile_latency(additions.get("profile_compared"))

    metrics = dict(total_diff_full_latency=0, total_diff_exclude_empty_latency=0)
    if with_kernel_match_report:
        metrics = _compute_kernel_match_metrics(model_proto, additions)

    metadata["metrics"] = metrics
    view_type = _fill_view_additions_meta(additions, metadata, model_instance, folder, view_name, with_kernel_match_report)
    layout_caching_path = _layout_caching_path(model_instance, ignore_cache)

    with NamedTemporaryFile(delete=False, dir=TEMP_DIR) as tf:
        try:
            layout_done = write_graph_json(model_proto, tf.name, additions, layout_caching_path)
        except Exception as e:
            traceback.print_exc()
            raise ApiError(f"Failed to serialize the graph json: {e}")

    # The layout process can run for minutes: release the model proto and the
    # loaded input JSONs first so this worker holds almost nothing meanwhile.
    del model_proto
    additions = None
    if not layout_done:
        try:
            run_graph_layout(tf.name, layout_caching_path)
        except Exception as e:
            traceback.print_exc()
            raise ApiError(f"Failed to run graph layout: {e}")

    view_instance.virtual_folder = folder
    view_instance.name = view_name
    view_instance.view_type = view_type
    view_instance.meta_data = json.dumps(metadata)

    folder_path = view_folder(view_id)
    os.makedirs(folder_path, exist_ok=True)
    shutil.move(tf.name, os.path.join(folder_path, "model.graph.json"))
    db.commit()

    return dict(view_id=view_id, metrics=metadata["metrics"])


def make_onnx_view(db: Session, metadata):
    """Create a new ONNX view (serialized per worker: see _view_build_semaphore).

    Freed heap is returned to the OS afterwards (release_free_memory), on
    success and on failure alike.

    Args:
        db: Database session.
        metadata: Metadata dict of file ids and settings; must include
            with_kernel_match_report, folder and name.

    Returns:
        {"view_id": ..., "metrics": {...}} from _make_onnx_view_impl.

    Raises:
        ApiError: propagated from _make_onnx_view_impl on any failure.
    """
    try:
        with _view_build_semaphore:
            return _make_onnx_view_impl(db, metadata)
    finally:
        # See update_onnx_view.
        release_free_memory()


def _make_onnx_view_impl(db: Session, metadata):
    """Create a new ONNX view from the file ids in metadata.

    Loads and normalizes every referenced file, computes latency summaries and
    (optionally) the kernel match report, runs the graph layout, creates the
    view row and copies issues from a forked view when forked_view_id is set.

    Args:
        db: Database session.
        metadata: Metadata dict; required keys are with_kernel_match_report,
            folder, name and model, with optional layerinfo(_compared),
            profile(_compared), buildlog(_compared), ignore_cache,
            forked_view_id and attachments. Enriched in place with
            gpu_latency_median(_compared), performance_summary(_compared),
            sum_of_layers_latency(_compared) and metrics before being stored.

    Returns:
        {"view_id": ..., "metrics": {...latency diff totals...}}.

    Raises:
        ApiError: when required files are missing or unreadable, the ONNX
            proto fails to load, the kernel match report fails, or graph
            serialization/layout fails.
    """
    with_kernel_match_report = metadata["with_kernel_match_report"]
    ignore_cache = metadata.get("ignore_cache", False)
    forked_view_id = metadata.get("forked_view_id", None)
    convert_attachments(db, metadata)

    required = (metadata.get("model"), metadata.get("profile"), metadata.get("layerinfo"),
                metadata.get("profile_compared"), metadata.get("layerinfo_compared"))
    if _missing_required_files(required, with_kernel_match_report):
        if with_kernel_match_report:
            raise ApiError("Missing the required files [all] if with_kernel_match_report")
        raise ApiError("Missing the required file: model.onnx")

    additions = {}
    loaded = _load_view_inputs(db, metadata, additions)
    required = (loaded["model"], loaded["profile"], loaded["layerinfo"],
                loaded["profile_compared"], loaded["layerinfo_compared"])
    if _missing_required_files(required, with_kernel_match_report):
        if with_kernel_match_report:
            raise ApiError("Failed to load the required files [all] if with_kernel_match_report")
        raise ApiError("Failed to read file: model.onnx")

    folder = metadata["folder"]
    view_name = metadata["name"]
    model_path, model_instance = loaded["model"]
    try:
        model_proto = _load_model_proto(model_path)
    except Exception as e:
        traceback.print_exception(e)
        raise ApiError("Failed to load onnx proto.")

    gpu_latency_median = None
    performance_summary = None
    if loaded["buildlog"] is not None:
        performance_summary, gpu_latency_median = read_performance_summary(loaded["buildlog"][0])
    metadata["gpu_latency_median"] = gpu_latency_median
    metadata["performance_summary"] = performance_summary

    metadata["sum_of_layers_latency"] = _sum_profile_latency(additions.get("profile"))
    metadata["sum_of_layers_latency_compared"] = _sum_profile_latency(additions.get("profile_compared"))

    gpu_latency_median_compared = None
    performance_summary_compared = None
    if loaded["buildlog_compared"] is not None:
        performance_summary_compared, gpu_latency_median_compared = read_performance_summary(loaded["buildlog_compared"][0])
    metadata["gpu_latency_median_compared"] = gpu_latency_median_compared
    metadata["performance_summary_compared"] = performance_summary_compared

    metrics = dict(total_diff_full_latency=0, total_diff_exclude_empty_latency=0)
    if with_kernel_match_report:
        metrics = _compute_kernel_match_metrics(model_proto, additions)

    metadata["metrics"] = metrics
    view_type = _fill_view_additions_meta(additions, metadata, model_instance, folder, view_name, with_kernel_match_report)
    layout_caching_path = _layout_caching_path(model_instance, ignore_cache)

    with NamedTemporaryFile(delete=False, dir=TEMP_DIR) as tf:
        try:
            layout_done = write_graph_json(model_proto, tf.name, additions, layout_caching_path)
        except Exception as e:
            traceback.print_exc()
            raise ApiError(f"Failed to serialize the graph json: {e}")

    # See update_onnx_view: hold nothing heavy while node computes the layout.
    del model_proto
    additions = None
    if not layout_done:
        try:
            run_graph_layout(tf.name, layout_caching_path)
        except Exception as e:
            traceback.print_exc()
            raise ApiError(f"Failed to run graph layout: {e}")

    instance = dao.create_view(db, schemas.View(
        virtual_folder=folder,
        name=view_name,
        view_type=view_type,
        meta_data=json.dumps(metadata)
    ))
    view_id = instance.id
    folder_path = view_folder(view_id)
    os.makedirs(folder_path, exist_ok=True)
    shutil.move(tf.name, os.path.join(folder_path, "model.graph.json"))

    if forked_view_id is not None:
        issues: List[schemas.Issue] = dao.find_issues_by_view_id(db, forked_view_id, "normal")
        if issues is not None and len(issues) > 0:
            for issue in issues:
                dao.create_issue(db, schemas.Issue(
                    keywords=issue.keywords,
                    description=issue.description,
                    view_id=view_id,
                    perf_impact=issue.perf_impact,
                    creator=issue.creator,
                    associate_nodes=issue.associate_nodes
                ))

    db.commit()

    return dict(view_id=view_id, metrics=metadata["metrics"])


def make_trex_view(db: Session, metadata, related_view=None):
    """Create a trex (SVG engine graph) view from layerinfo/profile file ids.

    When related_view is given, its metadata is updated with the new
    related_trex_view_id.

    Args:
        db: Database session.
        metadata: Dict with required layerinfo (file id), folder and name
            keys, and an optional profile file id.
        related_view: Optional view DB instance whose meta_data gains a
            "related_trex_view_id" entry pointing at the new view.

    Returns:
        The id (int) of the newly created trex view.

    Raises:
        ApiError: when layerinfo/folder/name are missing, the layerinfo file
            cannot be read, or SVG rendering fails.
    """
    layerinfo = metadata.get("layerinfo", None)
    profile = metadata.get("profile", None)
    folder = metadata.get("folder", None)
    view_name = metadata.get("name", None)
    if layerinfo is None or folder is None or view_name is None:
        raise ApiError("Missing the required file: layerinfo.json, folder, view_Name")

    layerinfo = get_file_instance(db, layerinfo)
    profile = get_file_instance(db, profile)
    if layerinfo is None:
        raise ApiError("Failed to read file: layerinfo.json")

    layerinfo_path, layerinfo_instance = layerinfo
    profile_path = profile[0] if profile is not None else None

    # Friendly validation before anything reaches trex/graphviz: the file
    # must be JSON carrying a "Layers" list (a TensorRT engine layer dump).
    try:
        with open(layerinfo_path) as f:
            layers_data = json.load(f)
    except Exception as e:
        raise ApiError(f"The layerinfo file \"{layerinfo_instance.name}\" is not valid JSON: {e}")
    layers_list = layers_data.get("Layers") if isinstance(layers_data, dict) else None
    if not isinstance(layers_list, list) or len(layers_list) == 0:
        raise ApiError(f"The layerinfo file \"{layerinfo_instance.name}\" is not a TensorRT engine "
                       "layer dump: it must be a JSON object with a non-empty \"Layers\" list.")

    with NamedTemporaryFile(delete=False, dir=TEMP_DIR) as tf:
        if not generate_graph_svg(layerinfo_path, profile_path, tf.name):
            raise ApiError("Failed to render the trex svg graph (see the server log for the graphviz error).")

    instance = dao.create_view(db, schemas.View(
        virtual_folder=folder,
        name=view_name,
        view_type="trex",
        meta_data=json.dumps(metadata)
    ))
    view_id = instance.id
    folder_path = view_folder(view_id)
    os.makedirs(folder_path, exist_ok=True)
    shutil.move(tf.name, os.path.join(folder_path, "view.svg"))

    if related_view is not None:
        view_meta_data = json.loads(related_view.meta_data)
        view_meta_data["related_trex_view_id"] = view_id
        related_view.meta_data = json.dumps(view_meta_data)

    db.commit()
    return view_id


# Keys of view metadata that reference stored files, per view type.
_FILE_META_KEYS = {
    "onnx": ["model", "layerinfo", "profile", "buildlog"],
    "onnx_with_kernel_match": [
        "model", "layerinfo", "profile", "buildlog",
        "layerinfo_compared", "profile_compared", "buildlog_compared"],
    "trex": ["layerinfo", "profile"],
}


ONNX_VIEW_TYPES = ("onnx", "onnx_with_kernel_match")


def resolve_view_model(db: Session, view_id: int):
    """Resolve an onnx-typed view to (view_instance, meta_data, model_path).

    Args:
        db: Database session.
        view_id: Id of the view to resolve.

    Returns:
        Tuple (view_instance, meta_data, model_path): the view DB instance,
        its parsed metadata dict, and the on-disk path of its ONNX model.

    Raises:
        ApiError: when the view is missing, is not an onnx-typed view, has no
            model id in its metadata, or the model file is absent on disk.
    """
    view_instance = dao.find_view_by_id(db, view_id)
    if view_instance is None:
        raise ApiError(f"Unknown view_id: {view_id}")

    if view_instance.view_type not in ONNX_VIEW_TYPES:
        raise ApiError(f"Unknown view type: {view_instance.view_type}.")

    meta_data = json.loads(view_instance.meta_data)
    model_id = meta_data.get("model", None)
    if model_id is None:
        raise ApiError("Can not found the model in the view meta data.")

    model_path = stored_file_path(model_id)
    if not os.path.exists(model_path):
        raise ApiError(f"Can not found the model in the file system: {model_id}")

    return view_instance, meta_data, model_path


def view_cache_key(*sources):
    """Build the validity key of a cache derived from a view's inputs.

    A view's derived caches (model tree, health check, subgraph zip) must
    follow the view's CURRENT inputs: an update can point the view at another
    model or layer info whose stored file is older than the cache, so
    timestamp comparisons keep serving the previous model's results. The key
    names the inputs themselves (stored file ids are immutable content).

    Args:
        *sources: Values the cached result depends on: stored file ids,
            names, and implementation modules (a module contributes its
            file's mtime, so changing the generator invalidates the cache).

    Returns:
        A JSON string identifying the inputs.
    """
    parts = []
    for source in sources:
        module_file = getattr(source, "__file__", None)
        parts.append(f"{module_file}@{os.path.getmtime(module_file)}" if module_file else source)
    return json.dumps(parts, sort_keys=True, default=str)


def load_view_json_cache(cache_path, key):
    """Read a JSON cache written by store_view_json_cache when its key matches.

    Args:
        cache_path: Path of the cache file.
        key: Key from view_cache_key for the view's current inputs.

    Returns:
        The cached data, or None when the file is missing, unreadable, in an
        older format, or was built from other inputs.
    """
    if not os.path.exists(cache_path):
        return None
    try:
        with LockedFile(cache_path, "r") as f:
            cached = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(cached, dict) or cached.get("cache_key") != key:
        return None
    return cached.get("data")


def store_view_json_cache(cache_path, key, data):
    """Write data as a JSON cache tagged with its input key.

    The key lives in the same file as the data, so a reader can never pair
    one build's data with another build's key.

    Args:
        cache_path: Path of the cache file.
        key: Key from view_cache_key for the inputs data was built from.
        data: JSON-serializable result to cache.

    Returns:
        None.
    """
    with LockedFile(cache_path, "w") as f:
        json.dump(dict(cache_key=key, data=data), f, indent=4)


def zip_cache_matches(zip_path, key):
    """Check whether a cached zip was built from the inputs named by key.

    Args:
        zip_path: Path of the cached zip archive.
        key: Key from view_cache_key for the view's current inputs.

    Returns:
        True when the zip exists and its archive comment equals key.
    """
    if not os.path.exists(zip_path):
        return False
    try:
        with zipfile.ZipFile(zip_path) as archive:
            return archive.comment == key.encode("utf-8")
    except (OSError, zipfile.BadZipFile):
        return False


def stamp_zip_cache(zip_path, key):
    """Record the input key of a freshly built zip in its archive comment.

    Args:
        zip_path: Path of the zip archive just written.
        key: Key from view_cache_key for the inputs it was built from.

    Returns:
        None.
    """
    with zipfile.ZipFile(zip_path, "a") as archive:
        archive.comment = key.encode("utf-8")


def get_view_info_implement(view_id: int, db: Session):
    """Return the view-info data dict; file ids in the metadata are expanded to file metadata dicts.

    Args:
        view_id: Id of the view to describe.
        db: Database session.

    Returns:
        Dict with keys idd, name, virtual_folder, view_type, metadata,
        create_time and update_time (formatted dates). File-referencing
        metadata keys whose file exists are replaced by file_meta dicts.

    Raises:
        ApiError: when the view does not exist.
    """
    view_instance = dao.find_view_by_id(db, view_id)
    if view_instance is None:
        raise ApiError(f"Unknown view_id: {view_id}")

    meta_data = json.loads(view_instance.meta_data) if view_instance.meta_data else {}
    file_keys = _FILE_META_KEYS.get(view_instance.view_type, [])
    # One IN query instead of up to 13 individual lookups.
    file_ids = [meta_data[key] for key in file_keys
                if isinstance(meta_data.get(key), int)]
    instances = {item.id: item for item in dao.find_files_by_ids(db, file_ids)}
    for key in file_keys:
        file_id = meta_data.get(key)
        if isinstance(file_id, int) and file_id in instances and os.path.exists(stored_file_path(file_id)):
            meta_data[key] = file_meta(instances[file_id])

    return dict(
        idd=view_instance.id,
        name=view_instance.name,
        virtual_folder=view_instance.virtual_folder,
        view_type=view_instance.view_type,
        metadata=meta_data,
        create_time=format_date(view_instance.create_time),
        update_time=format_date(view_instance.update_time)
    )


async def get_remote_view_info_implement(view_url, db: Session):
    """Fork a view from another PerfView server: fetch its info and copy its files.

    Posts to <domain>/api/views/<id>/info, downloads every referenced file
    into temp files first, and only then registers them all and commits in
    one short transaction: the first INSERT takes SQLite's write lock, so
    registering between downloads held it for the whole (possibly
    minutes-long) transfer and blocked every other writer.

    Args:
        view_url: URL of the remote view in the form http://domain/view/123.
        db: Database session; the registered files are committed here.

    Returns:
        The remote view-info data dict, with each file-referencing metadata
        entry's file_id/name rewritten to the locally created copy.

    Raises:
        ApiError: when the URL is empty or malformed, the remote request
            fails or returns a non-success status, the response cannot be
            parsed, or a file download fails.
    """
    if view_url is None or view_url == "":
        raise ApiError("Empty view_url")

    view_url = view_url.strip()
    all_matched_view_ids = re.findall("(.*)/view/([0-9]+)", view_url)
    if len(all_matched_view_ids) != 1:
        raise ApiError("Unknown view_url provided. The expected view_url format is: http://domain/view/123")

    domain, view_id = all_matched_view_ids[0]
    dest_url = f"{domain}/api/views/{view_id}/info"
    headers = {
        'user-agent': BROWSER_USER_AGENT,
        'perfview-behavior': "fork-views"
    }
    # (connect, read) timeouts in seconds; a hung peer must not stall this server.
    response = await run_in_threadpool(
        lambda: requests.post(dest_url, verify=False, headers=headers, timeout=(10, 60)))
    if response.status_code != 200:
        msg = str(response.content, encoding="utf-8")
        raise ApiError(f"Failed to post request to server: {domain} with view_id: {view_id}. message: {msg}")

    try:
        response = json.loads(str(response.content, encoding="utf-8"))
    except Exception:
        traceback.print_exc()
        raise ApiError(f"Failed to parse the response from the server: {domain} with view_id: {view_id}")

    if response["status"] != RESPONSE_STATUS_SUCCESS:
        raise ApiError(f"Failed to get view info from the server: {domain} with view_id: {view_id}. message: {response['message']}")

    result = response["data"]
    fields = ["model", "layerinfo", "profile", "buildlog", "layerinfo_compared", "profile_compared", "buildlog_compared"]
    metadata = result.get("metadata") or {}
    downloads = []  # (meta_field, temp_path, signature, size_bytes)
    try:
        for field in fields:
            meta_field = metadata.get(field)
            if meta_field is None:
                continue
            file_url = f"{domain}/api/files/{meta_field['file_id']}/download"
            if not meta_field.get("name"):
                meta_field["name"] = extract_file_name_by_url(file_url)
            try:
                downloads.append((meta_field, *await download_url_to_temp(file_url)))
            except ApiError as e:
                raise ApiError(f"Failed to get view info from the server: {domain} with view_id: {view_id}. message: {e.message}")

        for meta_field, temp_path, signature, size_bytes in downloads:
            instance = register_file(
                db, temp_path,
                name=meta_field["name"], folder=meta_field["virtual_folder"],
                description=meta_field["description"],
                signature=signature, size_bytes=size_bytes,
            )
            meta_field["file_id"] = instance.id
        db.commit()
    finally:
        # register_file moved (or deduplicated and removed) every registered
        # temp file; whatever is left belongs to an aborted fork.
        for _, temp_path, _, _ in downloads:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    return result
