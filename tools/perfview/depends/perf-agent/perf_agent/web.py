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

"""Web front-end: FastAPI static app + WebSocket chat relay.

Serves the single-page UI from ``static/``, relays chat messages between the
browser and the :class:`~perf_agent.session.OptimizationSession`, and exposes
helper endpoints for PerfView links, session file downloads and agent prompt
inspection.
"""

import asyncio
import glob
import json
import os
import re
import threading


from perf_agent import REPO_ROOT, repo_path, runtime_state, trex_graph
from perf_agent.agent import InterruptOutcome, request_chat_interrupt
from perf_agent.config import trex_auto_render_max_nodes_from_env
from perf_agent.console import info_print
from perf_agent.environment import AgentEnvironment
from perf_agent.network import get_local_ip
from perf_agent.session import OptimizationSession

STATIC_DIR = REPO_ROOT / "static"


#: A profiling id as it appears in links (``profile_003``).
PROFILING_ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")

#: Characters of a text file the profiling page previews at most.
PREVIEW_CHAR_LIMIT = 200_000

#: File suffix -> preview kind on the profiling page (others are sniffed).
PREVIEW_KINDS = {".json": "json", ".onnx": "onnx", ".log": "text", ".txt": "text", ".sh": "text", ".py": "text",
                 ".md": "text", ".csv": "text", ".data": "binary", ".cache": "binary", ".timingcache": "binary",
                 ".bin": "binary", ".npy": "binary", ".so": "binary", ".engine": "binary"}


def _find_profiling_folder(session_folder: str, profiling_id: str) -> str | None:
    """Locate the output folder of one profiling run.

    Recorded runs know their folder; any other run (a failed one, or one of
    a resumed session) is found on disk as ``<agent>/<env>/<profiling_id>``.

    Args:
        session_folder: The session folder.
        profiling_id: The profiling id.

    Returns:
        The absolute folder, or None when no such run exists.
    """
    result = runtime_state.profiling_results.get(profiling_id)
    if result and result.get("onnx_model_save_path"):
        return os.path.dirname(result["onnx_model_save_path"])
    candidates = [path for path in glob.glob(os.path.join(session_folder, "*", "*", profiling_id)) if os.path.isdir(path)]
    return max(candidates, key=os.path.getmtime) if candidates else None


def _preview_kind(path: str) -> str:
    """Classify a profiling file for preview.

    Args:
        path: The file path.

    Returns:
        ``"json"``, ``"onnx"``, ``"text"`` or ``"binary"`` (unknown suffixes
        are text when their first bytes decode as UTF-8 without NUL bytes).
    """
    kind = PREVIEW_KINDS.get(os.path.splitext(path)[1].lower())
    if kind is not None:
        return kind
    with open(path, "rb") as f:
        head = f.read(8192)
    try:
        head.decode("utf-8")
    except UnicodeDecodeError:
        return "binary"
    return "binary" if b"\0" in head else "text"


def _onnx_summary(path: str) -> dict:
    """Summarize an ONNX graph without loading its weights.

    Args:
        path: The ``.onnx`` file.

    Returns:
        IR/opset/producer, graph inputs and outputs with dtype and shape,
        node count, op histogram (most frequent first), initializer count
        and whether the external weights file exists.
    """
    import onnx

    model = onnx.load(path, load_external_data=False)

    def describe(value_info) -> dict:
        """Name, dtype and shape of one graph input/output.

        Args:
            value_info: An ``onnx.ValueInfoProto``.

        Returns:
            ``{"name", "dtype", "shape"}``.
        """
        tensor_type = value_info.type.tensor_type
        dims = [dim.dim_param or dim.dim_value for dim in tensor_type.shape.dim]
        return {"name": value_info.name, "dtype": onnx.TensorProto.DataType.Name(tensor_type.elem_type), "shape": dims}

    histogram: dict[str, int] = {}
    for node in model.graph.node:
        histogram[node.op_type] = histogram.get(node.op_type, 0) + 1
    external = {entry.value for init in model.graph.initializer for entry in init.external_data if entry.key == "location"}
    folder = os.path.dirname(path)
    return {
        "ir_version": model.ir_version,
        "opsets": [f"{opset.domain or 'ai.onnx'}:{opset.version}" for opset in model.opset_import],
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "inputs": [describe(value) for value in model.graph.input],
        "outputs": [describe(value) for value in model.graph.output],
        "node_count": len(model.graph.node),
        "op_histogram": sorted(histogram.items(), key=lambda item: (-item[1], item[0])),
        "initializer_count": len(model.graph.initializer),
        "external_weights": [{"file": name, "present": os.path.exists(os.path.join(folder, name))} for name in sorted(external)],
    }


#: Kernels listed in a profiling run's top-kernel table.
TOP_KERNEL_COUNT = 10

def _profiling_summary(folder: str, recorded: dict) -> dict:
    """Summarize one profiling run from its files.

    Args:
        folder: The run folder.
        recorded: The in-memory profiling result (empty for runs not
            recorded in this process).

    Returns:
        ``gpu_latency_ms``, ``kernel_count``, ``kernel_total_ms``,
        ``top_kernels`` (the :data:`TOP_KERNEL_COUNT` slowest: name, layer
        type, tactic, latency, share of the kernel total, fused ONNX node
        count), ``kernels_by_type`` (count and latency per layer type),
        ``node_count`` / ``nodes_by_op`` from the profiled model,
        ``trex_available``, ``trex_auto_render`` (render the graph without a
        click: the node count is known and within
        ``trex_auto_render_max_nodes``) and ``trex_auto_render_max_nodes``
        (0 = never automatic). Parts whose files are missing are None.
    """
    from perf_agent import profiling

    layer_info_path = os.path.join(folder, "layer_info.json")
    profile_path = os.path.join(folder, "profile.json")
    console_log_path = os.path.join(folder, "console.log")
    model_path = os.path.join(folder, "model.onnx")

    latency = recorded.get("model_latency_ms")
    if latency is None and os.path.isfile(console_log_path):
        latency = profiling._parse_console_log(console_log_path, False, folder)[2]
    summary = {
        "gpu_latency_ms": latency if isinstance(latency, (int, float)) and latency >= 0 else None,
        "kernel_count": None, "kernel_total_ms": None, "top_kernels": None, "kernels_by_type": None,
        "node_count": None, "nodes_by_op": None,
        "trex_available": os.path.isfile(layer_info_path) and trex_graph.load_renderer() is not None,
    }

    if os.path.isfile(layer_info_path):
        with open(layer_info_path, "r", encoding="utf-8") as f:
            layer_info = json.load(f)
        profile_data = []
        if os.path.isfile(profile_path):
            with open(profile_path, "r", encoding="utf-8") as f:
                profile_data = json.load(f)
        # The statistics drop layer names but keep the layer order.
        names = [layer.get("Name", "") for layer in layer_info.get("Layers", []) if isinstance(layer, dict)]
        layers, _ = profiling._build_layer_statistics(layer_info, profile_data)
        total = sum(layer.get("LatencyMs", 0.0) for layer in layers)
        kernels = [
            {
                "name": name,
                "layer_type": layer.get("LayerType", ""),
                "tactic": layer.get("TacticName", ""),
                "latency_ms": layer.get("LatencyMs"),
                "share": (layer.get("LatencyMs", 0.0) / total) if total > 0 else None,
                "onnx_node_count": len(layer.get("ONNXNames", [])),
            }
            for name, layer in zip(names, layers)
        ]
        by_type: dict[str, dict] = {}
        for kernel in kernels:
            entry = by_type.setdefault(kernel["layer_type"] or "Unknown", {"count": 0, "latency_ms": 0.0})
            entry["count"] += 1
            entry["latency_ms"] += kernel["latency_ms"] or 0.0
        summary.update(
            kernel_count=len(kernels),
            kernel_total_ms=total,
            top_kernels=sorted(kernels, key=lambda k: k["latency_ms"] or 0.0, reverse=True)[:TOP_KERNEL_COUNT],
            kernels_by_type=sorted(
                ({"layer_type": name, **entry} for name, entry in by_type.items()),
                key=lambda entry: (-entry["latency_ms"], -entry["count"]),
            ),
        )

    if os.path.isfile(model_path):
        model_summary = _onnx_summary(model_path)
        summary.update(node_count=model_summary["node_count"], nodes_by_op=model_summary["op_histogram"])

    max_nodes = trex_auto_render_max_nodes_from_env()
    summary.update(
        trex_auto_render_max_nodes=max_nodes,
        trex_auto_render=summary["trex_available"] and summary["node_count"] is not None
        and 0 < summary["node_count"] <= max_nodes,
    )
    return summary


def _render_trex_svg(folder: str) -> str | None:
    """Render a run's TensorRT engine graph (see :mod:`perf_agent.trex_graph`).

    Args:
        folder: The run folder (``layer_info.json`` and ``profile.json``).

    Returns:
        The SVG text, or None when trex/graphviz or the layer info is missing.

    Raises:
        RuntimeError: When rendering failed.
    """
    renderer = trex_graph.load_renderer()
    layer_info_path = os.path.join(folder, "layer_info.json")
    if renderer is None or not os.path.isfile(layer_info_path):
        return None
    profile_path = os.path.join(folder, "profile.json")
    return renderer(layer_info_path, profile_path if os.path.isfile(profile_path) else None)


#: Config keys whose values the web UI never shows.
SECRET_CONFIG_KEYS = ("password",)


def _redact_config_text(config_text: str) -> str:
    """Mask secret values (device passwords) in a profiling config for display.

    Args:
        config_text: The config file content (JSON).

    Returns:
        The config re-serialized with every :data:`SECRET_CONFIG_KEYS` value
        replaced by ``"******"``; a placeholder note when the text is not
        valid JSON (it cannot be redacted reliably then).
    """
    try:
        config = json.loads(config_text)
    except ValueError:
        return "(the config file is not valid JSON; it is not shown because it may contain passwords)"

    def redact(value):
        """Mask secret entries of a parsed JSON value, at any depth.

        Args:
            value: A parsed JSON value.

        Returns:
            A copy with every secret entry's value replaced.
        """
        if isinstance(value, dict):
            return {key: "******" if key in SECRET_CONFIG_KEYS else redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [redact(item) for item in value]
        return value

    return json.dumps(redact(config), indent=4, ensure_ascii=False)


def _pick_free_port() -> int:
    """Return a free TCP port assigned by the OS."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def web_base_loop(args) -> None:
    """Start the optimization session and serve the web UI (blocking).

    Args:
        args: Parsed launch arguments (port, config, ...); ``args.port`` is
            replaced by the chosen free port when it is 0, and
            ``args.web_urls`` receives the advertised URLs.

    Returns:
        None (returns when the web server stops).
    """
    import uvicorn
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
    from fastapi.staticfiles import StaticFiles

    if args.port == 0:
        args.port = _pick_free_port()
        info_print(f"Automatically assigned web server port: {args.port}")

    # Advertised URLs, shown in the session-ready panel.
    local_ip = get_local_ip()
    web_urls = [f"http://127.0.0.1:{args.port}"]
    if local_ip and local_ip != "127.0.0.1":
        web_urls.insert(0, f"http://{local_ip}:{args.port}")
    args.web_urls = web_urls

    # Fail at launch, not on the first profiling page, on a bad value.
    trex_auto_render_max_nodes_from_env()

    app = FastAPI(title="Chat static")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def revalidate_by_default(request, call_next):
        """Make browsers revalidate every response that sets no caching policy.

        Pages and /static files carry no version in their URLs; without a
        Cache-Control header browsers cache them heuristically and keep
        running a stale UI after an upgrade. "no-cache" keeps the browser's
        copy but checks its ETag first (an unchanged file costs a 304).

        Args:
            request: The incoming request.
            call_next: The next ASGI handler.

        Returns:
            The response, with "Cache-Control: no-cache" added when it set
            no Cache-Control of its own.
        """
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-cache")
        return response
    # Importing trex (pandas, plotly, ...) takes seconds; warm it up in the
    # background so the first profiling page does not wait for it.
    threading.Thread(target=trex_graph.load_renderer, daemon=True, name="trex-warmup").start()

    @app.get("/")
    async def index():
        """Serve the single-page UI."""
        return FileResponse(STATIC_DIR / "index.html")

    def _perfview_unconfigured_response():
        """400 error payload used by every PerfView endpoint when PERFVIEW_SERVER is not set.

        Returns:
            JSONResponse with the configuration hint, or None when the server
            is configured.
        """
        import functions.perfview_cli as perfview_cli
        if perfview_cli.SERVER_URL:
            return None
        return JSONResponse(status_code=400, content={
            "error": "PerfView server is not configured. Export PERFVIEW_SERVER (or launch this session from PerfView) and restart the agent."})

    @app.get("/api/agents")
    async def list_agents():
        """Names of the currently running agents (forks excluded)."""
        names = sorted(name for name in list(runtime_state.agents) if "-fork" not in name)
        return JSONResponse({"agents": names})

    @app.get("/api/perfview/configured")
    async def perfview_configured():
        """Whether a PerfView server address is configured for this session."""
        import functions.perfview_cli as perfview_cli
        return JSONResponse({"configured": bool(perfview_cli.SERVER_URL), "server": perfview_cli.SERVER_URL})

    @app.get("/api/perfview/profilings/{profiling_id}")
    async def perfview_for_profiling(profiling_id: str):
        """Open a PerfView view for one recorded profiling run."""
        unconfigured = _perfview_unconfigured_response()
        if unconfigured is not None:
            return unconfigured
        try:
            # Creating the view waits on the PerfView server; off the event
            # loop, so the agent UI keeps streaming meanwhile.
            url = await asyncio.to_thread(
                AgentEnvironment.create_perfview_using_tensorrt_profiling, profiling_id, profiling_id
            )
        except Exception as e:
            return JSONResponse(status_code=500, content={
                "error": f"Failed to create the PerfView view for {profiling_id}: {e}"})
        return RedirectResponse(url=url)

    def _profiling_folder_or_error(profiling_id: str) -> tuple[str | None, JSONResponse | None]:
        """Resolve a profiling id from a request to its folder.

        Args:
            profiling_id: The id from the URL.

        Returns:
            ``(folder, None)``, or ``(None, error response)`` for an invalid
            id, an uninitialized session or an unknown run.
        """
        if not PROFILING_ID_PATTERN.fullmatch(profiling_id):
            return None, JSONResponse(status_code=400, content={"error": "Invalid profiling id."})
        if app.agent_session.config is None:
            return None, JSONResponse(status_code=400, content={"error": "Agent session not initialized."})
        folder = _find_profiling_folder(app.agent_session.config.session_folder, profiling_id)
        if folder is None:
            return None, JSONResponse(status_code=404, content={"error": f"Profiling {profiling_id} not found."})
        return folder, None

    @app.get("/profilings/{profiling_id}")
    async def profiling_page(profiling_id: str):
        """Serve the profiling page: run details, file previews, PerfView."""
        return FileResponse(STATIC_DIR / "profiling.html")

    @app.get("/api/profilings/{profiling_id}")
    async def profiling_details(profiling_id: str):
        """Describe one profiling run and list its files.

        Returns:
            ``{"id", "recorded", "agent_name", "env_name", "latency_ms",
            "purpose", "is_subgraph_profiling", "folder", "files"}``; each
            file has its path relative to the run folder, size, preview
            kind and session download URL.
        """
        folder, error = _profiling_folder_or_error(profiling_id)
        if error is not None:
            return error
        session_folder = os.path.realpath(app.agent_session.config.session_folder)
        files = []
        for root, _, names in os.walk(folder):
            for name in sorted(names):
                path = os.path.join(root, name)
                files.append({
                    "path": os.path.relpath(path, folder),
                    "size": os.path.getsize(path),
                    "kind": _preview_kind(path),
                    "download_url": "/files/" + os.path.relpath(os.path.realpath(path), session_folder),
                })
        files.sort(key=lambda item: (item["path"].count(os.sep), item["path"]))
        result = runtime_state.profiling_results.get(profiling_id) or {}
        return JSONResponse({
            "id": profiling_id,
            "recorded": bool(result),
            "agent_name": result.get("agent_name") or folder.split(os.sep)[-3],
            "env_name": result.get("env_name") or folder.split(os.sep)[-2],
            "latency_ms": result.get("model_latency_ms"),
            "purpose": result.get("purpose") or "",
            "is_subgraph_profiling": result.get("is_subgraph_profiling"),
            "folder": os.path.relpath(folder, session_folder),
            "files": files,
        })

    @app.get("/api/profilings/{profiling_id}/summary")
    async def profiling_summary(profiling_id: str):
        """Kernel and node statistics of one profiling run (see _profiling_summary)."""
        folder, error = _profiling_folder_or_error(profiling_id)
        if error is not None:
            return error
        try:
            summary = await asyncio.to_thread(
                _profiling_summary, folder, runtime_state.profiling_results.get(profiling_id) or {}
            )
        except Exception as e:
            return JSONResponse(status_code=500, content={"error": f"Cannot summarize {profiling_id}: {e}"})
        return JSONResponse(summary)

    @app.get("/api/profilings/{profiling_id}/trex.svg")
    async def profiling_trex_svg(profiling_id: str):
        """The run's TensorRT engine graph as SVG (trex + graphviz)."""
        folder, error = _profiling_folder_or_error(profiling_id)
        if error is not None:
            return error
        try:
            svg = await asyncio.to_thread(_render_trex_svg, folder)
        except Exception as e:
            return JSONResponse(status_code=500, content={"error": f"{type(e).__name__}: {e}"})
        if svg is None:
            return JSONResponse(status_code=404, content={"error": "No TREx engine graph is available for this run."})
        return Response(content=svg, media_type="image/svg+xml")

    @app.get("/api/profilings/{profiling_id}/preview")
    async def profiling_file_preview(profiling_id: str, path: str):
        """Preview one file of a profiling run.

        Args:
            profiling_id: The profiling id.
            path: The file path relative to the run folder.

        Returns:
            ``{"kind", "content", "truncated", "size"}`` for json/text,
            ``{"kind": "onnx", "summary"}`` for models, ``{"kind": "binary",
            "size"}`` otherwise.
        """
        folder, error = _profiling_folder_or_error(profiling_id)
        if error is not None:
            return error
        root = os.path.realpath(folder)
        file_path = os.path.realpath(os.path.join(root, path))
        if not file_path.startswith(root + os.sep) or not os.path.isfile(file_path):
            return JSONResponse(status_code=404, content={"error": f"File {path} not found in {profiling_id}."})
        kind = _preview_kind(file_path)
        size = os.path.getsize(file_path)
        if kind == "onnx":
            try:
                summary = await asyncio.to_thread(_onnx_summary, file_path)
            except Exception as e:
                return JSONResponse({"kind": "binary", "size": size, "error": f"Cannot read the model: {e}"})
            return JSONResponse({"kind": "onnx", "size": size, "summary": summary})
        if kind == "binary":
            return JSONResponse({"kind": "binary", "size": size})
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read(PREVIEW_CHAR_LIMIT + 1)
        truncated = len(content) > PREVIEW_CHAR_LIMIT
        content = content[:PREVIEW_CHAR_LIMIT]
        if kind == "json" and not truncated:
            try:
                content = json.dumps(json.loads(content), indent=2, ensure_ascii=False)
            except ValueError:
                kind = "text"
        return JSONResponse({"kind": kind, "size": size, "content": content, "truncated": truncated})

    @app.get("/api/session/summary")
    async def session_summary():
        """Session details for the web UI's Session Configuration dialog.

        Returns workspace/config paths, the config file content, the
        sanitized launch arguments and the profiling runs recorded so far
        (count, per-run latency and the cumulative latency).
        """
        config_path = os.path.abspath(args.config) if getattr(args, "config", None) else ""
        config_text = ""
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    config_text = _redact_config_text(f.read())
            except OSError as e:
                config_text = f"(failed to read the config file: {e})"
        profilings = []
        total_latency_ms = 0.0
        for profiling_id, result in dict(runtime_state.profiling_results).items():
            latency = result.get("model_latency_ms")
            if isinstance(latency, (int, float)):
                total_latency_ms += float(latency)
            profilings.append(dict(
                id=profiling_id,
                latency_ms=latency,
                is_subgraph_profiling=bool(result.get("is_subgraph_profiling")),
                purpose=result.get("purpose") or "",
                agent_name=result.get("agent_name") or "",
                env_name=result.get("env_name") or "",
            ))
        launch_arguments = dict(
            exp_name=getattr(args, "exp_name", ""),
            mode=getattr(args, "mode", ""),
            config=config_path,
            port=getattr(args, "port", None),
            profiling_mode=(app.agent_session.config.profiling_config.get("mode", "native")
                            if app.agent_session.config else "unknown"),
            load_session=getattr(args, "load_session", None),
            save_intermediate_models=bool(getattr(args, "save_intermediate_models", False)),
            example_server=getattr(args, "example_server", ""),
            reference_perfview_url=getattr(args, "reference_perfview_url", "") or "",
        )
        return JSONResponse(dict(
            # The repository root (the working directory of every run before
            # the chdir mechanism was removed) - not the process cwd, which
            # is wherever the user happened to launch from.
            workspace=repo_path(),
            config_path=config_path,
            config_text=config_text,
            web_urls=list(getattr(args, "web_urls", [])),
            launch_arguments=launch_arguments,
            profiling_count=len(profilings),
            profiling_total_latency_ms=total_latency_ms,
            profilings=profilings,
        ))

    @app.get("/api/perfview/reference-url")
    async def perfview_reference_url():
        """Deep link back to the PerfView view/selection that launched this session ("" when not provided)."""
        return JSONResponse({"url": getattr(args, "reference_perfview_url", "") or ""})

    @app.get("/api/perfview/files")
    async def perfview_for_file(onnx_file_path: str, view_name: str = None):
        """Open a PerfView view for an arbitrary ONNX file path."""
        unconfigured = _perfview_unconfigured_response()
        if unconfigured is not None:
            return unconfigured
        url = AgentEnvironment.create_perfview_using_file_path(onnx_file_path, view_name)
        return RedirectResponse(url=url)

    @app.get("/api/examples/{name}")
    async def example_content(name: str):
        """Full content of one optimization example (for the prompt dialog's example cards)."""
        manager = getattr(app.agent_session, "agent_definition_manager", None)
        mapping = getattr(manager, "examples_mapping", None) or {}
        example = mapping.get(name)
        if example is None:
            return JSONResponse(status_code=404, content={"error": f"Example {name} not found."})
        return JSONResponse(dict(
            name=name,
            description=example.metadata.get("description", ""),
            content=example.metadata.get("content", ""),
        ))

    @app.get("/api/agents/{agent_name}/prompt")
    async def agent_prompt(agent_name: str):
        """Return the (rendered) system prompt of an agent for inspection."""
        agent = runtime_state.get_agent(agent_name)
        if agent is None:
            return JSONResponse(status_code=404, content={"error": f"Agent {agent_name} not found."})

        prompt_parts = []
        for item in agent.session.system_messages:
            if isinstance(item, dict) and item.get("text") is not None:
                prompt_parts.append(str(item["text"]))
            else:
                prompt_parts.append(str(item))
        return {"agent_name": agent_name, "prompt": "\n\n".join(prompt_parts)}

    @app.get("/files/{path:path}")
    async def download_session_file(path: str):
        """Download a file from the current session folder."""
        if app.agent_session.config is None:
            return Response(status_code=400, content="Agent session not initialized")

        # Resolve symlinks/.. and require the result to stay inside the
        # session folder; os.path.join alone would let an absolute or
        # ..-bearing path escape and expose arbitrary files.
        session_folder = os.path.realpath(app.agent_session.config.session_folder)
        file_path = os.path.realpath(os.path.join(session_folder, path))
        if file_path != session_folder and not file_path.startswith(session_folder + os.sep):
            return Response(status_code=400, content="Invalid path")

        if not os.path.exists(file_path):
            info_print(f"File not found: {file_path}, path={path}, session_folder={app.agent_session.config.session_folder}")
            return Response(status_code=404, content="File not found")

        return FileResponse(file_path)

    @app.get("/health")
    async def health():
        """Liveness probe."""
        return {"ok": True}

    # Every connected browser gets EVERY display event: a single background
    # task drains the session outbuffer and copies each event into the
    # outgoing queue of every socket. With per-connection draining, multiple
    # tabs/clients would steal events from each other.
    #: Outgoing event queue of every connected socket. A socket's sender task
    #: (_send_loop) is its only writer: two overlapping sends on one websocket
    #: break its flow control, and one slow client must not hold up the rest.
    client_queues: dict = {}

    async def _send_loop(websocket: WebSocket, queue: asyncio.Queue) -> None:
        """Send one socket's queued events in order; close it when sending fails.

        Closing (instead of silently forgetting the socket) lets the page see
        the disconnect, reconnect and receive a fresh history replay.

        Args:
            websocket: The client socket this task writes to.
            queue: Its outgoing event queue.

        Returns:
            None.
        """
        try:
            while True:
                await websocket.send_json(await queue.get())
        except asyncio.CancelledError:
            raise
        except Exception:
            client_queues.pop(websocket, None)
            try:
                await websocket.close(code=1011)
            except Exception:
                pass

    @app.on_event("startup")
    async def _start_event_broadcast():
        """Launch the outbuffer -> all-websockets broadcast task.

        Returns:
            None.
        """

        async def _broadcast_loop():
            """Drain the outbuffer and queue each event for every socket.

            Returns:
                None (runs for the life of the server).
            """
            loop = asyncio.get_running_loop()
            while True:
                while not app.agent_session.outbuffer.empty():
                    item = await loop.run_in_executor(None, app.agent_session.outbuffer.get)
                    for queue in list(client_queues.values()):
                        queue.put_nowait(item)
                await asyncio.sleep(0.03)

        asyncio.get_running_loop().create_task(_broadcast_loop())

    def _ack_interrupt(active: bool, content: str) -> None:
        """Publish the immediate interrupt acknowledgement event.

        Args:
            active: Whether an interrupt was actually requested.
            content: The notice text shown by the UI.
        """
        app.agent_session.put_to_outbuffer(
            dict(type="interrupt_requested", active=active, agent_name="system", content=content)
        )

    @app.websocket("/ws")
    async def websocket_chat(websocket: WebSocket):
        """Per-client socket: replay snapshots, then relay client commands.

        Args:
            websocket: The connecting client's socket.

        Returns:
            None (returns when the client disconnects).
        """
        await websocket.accept()
        # The snapshots are queued and the queue registered in one step (no
        # await in between), so every later event is queued after them and
        # none falls into a gap; an event both in the snapshot and still in
        # the outbuffer arrives twice, which the frontend dedupes by id.
        queue: asyncio.Queue = asyncio.Queue()
        session_config = app.agent_session.config
        session_name = os.path.basename(session_config.session_folder) if session_config else ""
        queue.put_nowait(dict(type="set_chat_title", content=f"Optimization session {session_name}".strip()))
        queue.put_nowait(dict(type="history_outputs", content=list(app.agent_session.history_messages)))
        # Ask conversations live apart from the main history.
        queue.put_nowait(dict(type="ask_history", content=list(app.agent_session.ask_messages)))
        client_queues[websocket] = queue
        sender = asyncio.get_running_loop().create_task(_send_loop(websocket, queue))
        try:
            # Sync the pending input queue for a (re)connecting client.
            app.agent_session._broadcast_input_queue()

            while True:
                raw = await websocket.receive_text()

                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                payload_type = payload.get("type")
                if payload_type == "message":
                    # Persistent input: accepted at any time; the session
                    # queues it when an agent is running.
                    app.agent_session.submit_user_message(payload.get("content", ""))
                elif payload_type == "stop":
                    outcome = request_chat_interrupt()
                    _ack_interrupt(
                        outcome is InterruptOutcome.INTERRUPTED,
                        {
                            InterruptOutcome.INTERRUPTED: "Interrupt requested. Waiting for the current operation to finish safely...",
                            InterruptOutcome.QUESTION_CANCELED: "Canceled the agent's question.",
                            InterruptOutcome.NOTHING: "Nothing to interrupt: no agent chat is currently running.",
                        }[outcome],
                    )
                elif payload_type == "ask":
                    # Parallel read-only question to a fork of agent_<id>;
                    # errors surface inside the ask panel via ask events.
                    try:
                        ask_agent_id = int(payload.get("agent_id", 1))
                    except (TypeError, ValueError):
                        ask_agent_id = 1
                    app.agent_session.start_ask(ask_agent_id, payload.get("content", ""))
                elif payload_type == "queue_remove":
                    app.agent_session.remove_pending(payload.get("id"))
                elif payload_type == "queue_send_now":
                    # Cursor-style 'send now': the message leaves the queue
                    # immediately (priority slot), the running agent is
                    # interrupted, and the message is delivered as soon as
                    # the current operation stops.
                    if app.agent_session.send_pending_now(payload.get("id")):
                        # While an agent waits on a question, the promoted
                        # message answers it instead of interrupting.
                        outcome = request_chat_interrupt()
                        _ack_interrupt(
                            outcome is InterruptOutcome.INTERRUPTED,
                            "Send now: interrupting the running agent to deliver the message..."
                            if outcome is InterruptOutcome.INTERRUPTED
                            else "Send now: delivering the message.",
                        )
        except WebSocketDisconnect:
            pass
        except Exception as e:
            info_print(f"WebSocket error: {e}")
        finally:
            client_queues.pop(websocket, None)
            sender.cancel()

    app.agent_session = OptimizationSession(args)
    # Run uvicorn WITHOUT its own signal handlers so the CLI's Ctrl-C handler
    # (session-path resume hint + child-process cleanup) stays in charge.
    server = uvicorn.Server(
        uvicorn.Config(app, host="0.0.0.0", port=args.port, workers=0, log_level="warning", access_log=False)
    )
    server.install_signal_handlers = lambda: None
    server.run()
