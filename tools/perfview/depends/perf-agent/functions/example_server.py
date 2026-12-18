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

"""FastAPI server for managing optimization examples.

Directory layout (relative to ``--examples-dir``):

    <examples_dir>/
        common/                          # platform == common, applies to all
            <name>.md
        <platform>/
            common/                      # platform-specific, all TRT versions
                <name>.md
            <TensorRTVersion>/           # platform + TRT version specific
                <name>.md

Each example file is a markdown document with YAML-like frontmatter:

    ---
    name: <name>
    time: <ISO8601>
    description: <short description>
    ---

    <markdown body>

Endpoints
---------
POST /add_example     Persist a new example to disk and memory.
POST /get_examples    Match examples by (platform, TensorRTVersion).
GET  /health          Liveness probe.
GET  /list_all        Debug: dump everything currently loaded.

UDP discovery
-------------
A background UDP listener answers the JSON probe
``{"query": "example_server"}`` (configurable magic string) with
``{"ip": <local_ip>, "port": <http_port>}`` so clients on the same
network can find the HTTP server without preconfiguration. Any datagram
that is not valid JSON or does not contain the expected magic string is
silently ignored.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COMMON_KEY = "common"
MARKDOWN_SUFFIX = ".md"
FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n\n+(.*)\Z", re.DOTALL)
KEY_VALUE_RE = re.compile(r"^(\w+): (.*)$")


# ---------------------------------------------------------------------------
# In-memory data model
# ---------------------------------------------------------------------------


@dataclass
class Example:
    """Loaded example record kept in memory."""

    name: str
    time: str
    description: str
    content: str
    platform: str
    TensorRTVersion: str
    extra_metadata: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        result: Dict[str, object] = {
            "name": self.name,
            "time": self.time,
            "description": self.description,
            "content": self.content,
            "platform": self.platform,
            "TensorRTVersion": self.TensorRTVersion
        }
        if self.extra_metadata:
            result["metadata"] = self.extra_metadata
        return result


class ExampleStore:
    """Thread-safe collection of examples backed by a filesystem directory."""

    def __init__(self, root_dir: str) -> None:
        self.root_dir = os.path.abspath(root_dir)
        self._lock = threading.RLock()
        # Indexed by (platform, TensorRTVersion, name) for fast updates.
        self._examples: Dict[Tuple[str, str, str], Example] = {}

    # ------------------------------------------------------------------ load

    def load_from_disk(self) -> None:
        """Scan ``self.root_dir`` and load every recognized example."""

        with self._lock:
            self._examples.clear()
            if not os.path.isdir(self.root_dir):
                os.makedirs(self.root_dir, exist_ok=True)
                return

            for top_name in sorted(os.listdir(self.root_dir)):
                top_path = os.path.join(self.root_dir, top_name)
                if not os.path.isdir(top_path):
                    continue

                if top_name == COMMON_KEY:
                    # examples/common/*.md → platform=common, TRT=common
                    self._load_directory(
                        directory=top_path,
                        platform=COMMON_KEY,
                        tensorrt_version=COMMON_KEY,
                    )
                    continue

                # examples/<platform>/...
                platform = top_name
                for sub_name in sorted(os.listdir(top_path)):
                    sub_path = os.path.join(top_path, sub_name)
                    if not os.path.isdir(sub_path):
                        continue
                    tensorrt_version = sub_name  # 'common' or a real version string
                    self._load_directory(
                        directory=sub_path,
                        platform=platform,
                        tensorrt_version=tensorrt_version,
                    )

    def _load_directory(
        self, directory: str, platform: str, tensorrt_version: str
    ) -> None:
        for name in sorted(os.listdir(directory)):
            full = os.path.join(directory, name)
            if not (os.path.isfile(full) and name.endswith(MARKDOWN_SUFFIX)):
                continue

            example = self._parse_file(
                file_path=full,
                platform=platform,
                tensorrt_version=tensorrt_version,
            )
            if example is not None:
                key = (example.platform, example.TensorRTVersion, example.name)
                self._examples[key] = example

    @staticmethod
    def _parse_file(
        file_path: str, platform: str, tensorrt_version: str
    ) -> Optional[Example]:
        try:
            data = open(file_path, "r", encoding="utf-8").read()
        except OSError:
            return None

        match = FRONTMATTER_RE.match(data)
        if match is None:
            return None

        metadata_str, body = match.groups()
        metadata: Dict[str, str] = {}
        for line in metadata_str.split("\n"):
            kv = KEY_VALUE_RE.findall(line)
            if len(kv) == 1:
                key, value = kv[0]
                metadata[key] = value

        file_stem = os.path.splitext(os.path.basename(file_path))[0]
        name = metadata.get("name") or file_stem
        description = metadata.get("description", "")
        time = metadata.get("time", "")

        extra = {
            k: v
            for k, v in metadata.items()
            if k not in {"name", "description", "time"}
        }

        return Example(
            name=name,
            time=time,
            description=description,
            content=body,
            platform=platform,
            TensorRTVersion=tensorrt_version,
            extra_metadata=extra,
        )

    # ------------------------------------------------------------------ write

    def add(
        self,
        *,
        name: str,
        description: str,
        content: str,
        platform: str,
        tensorrt_version: str,
    ) -> Example:
        """Persist a new example to disk and register it in memory."""

        assert all(c not in name for c in "/\\?*|<>:"), "name must not contain '/', '\\', '?', '*', '<', '>', ':', '|' (due to file system path)"
        assert all(c not in platform for c in "/\\?*|<>:"), "platform must not contain '/', '\\', '?', '*', '<', '>', ':', '|' (due to file system path)"
        assert all(c not in tensorrt_version for c in "/\\?*|<>:"), "tensorrt_version must not contain '/', '\\', '?', '*', '<', '>', ':', '|' (due to file system path)"

        platform = platform.strip()
        tensorrt_version = tensorrt_version.strip()
        name = name.strip()
        if not name:
            raise ValueError("name must not be empty")
        if not platform:
            raise ValueError("platform must not be empty")
        if not tensorrt_version:
            raise ValueError("TensorRTVersion must not be empty")

        # platform == common ⇒ TRT version is ignored at query time and on disk.
        if platform == COMMON_KEY:
            target_dir = os.path.join(self.root_dir, COMMON_KEY)
            stored_trt = COMMON_KEY
        else:
            stored_trt = tensorrt_version
            target_dir = os.path.join(self.root_dir, platform, stored_trt)

        os.makedirs(target_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        file_stem = f"{timestamp}_{name}"
        file_path = os.path.join(target_dir, f"{file_stem}.md")

        # Ensure no overwrite if the slug collides within the same second.
        idx = 1
        while os.path.exists(file_path):
            file_path = os.path.join(target_dir, f"{file_stem}_{idx}.md")
            idx += 1

        body = content if content.endswith("\n") else content + "\n"
        time_str = datetime.now().strftime('%Y-%m_%d_%H_%M_%S')
        document = (
            "---\n"
            f"name: {file_stem}\n"
            f"time: {time_str}\n"
            f"description: {description}\n"
            "---\n\n"
            f"{body}"
        )

        with open(file_path, "w", encoding="utf-8") as fout:
            fout.write(document)

        example = Example(
            name=file_stem,
            time=time_str,
            description=description,
            content=body,
            platform=platform,
            TensorRTVersion=stored_trt
        )

        with self._lock:
            key = (example.platform, example.TensorRTVersion, example.name)
            self._examples[key] = example

        return example

    # ------------------------------------------------------------------ read

    def match(self, platform: str, tensorrt_version: str) -> List[Example]:
        """Return examples that should be visible for (platform, TRT) pair.

        Match categories:
          1. platform == "common"  (global examples)
          2. platform == <platform>  AND  TensorRTVersion == "common"
          3. platform == <platform>  AND  TensorRTVersion == <tensorrt_version>
        """

        platform = platform.strip()
        tensorrt_version = tensorrt_version.strip()
        results: List[Example] = []
        with self._lock:
            for example in self._examples.values():
                if example.platform == COMMON_KEY:
                    results.append(example)
                    continue
                if example.platform != platform:
                    continue
                if (
                    example.TensorRTVersion == COMMON_KEY
                    or example.TensorRTVersion == tensorrt_version
                ):
                    results.append(example)

        # Stable ordering: common < platform-common < exact.
        def _bucket(ex: Example) -> int:
            if ex.platform == COMMON_KEY:
                return 0
            if ex.TensorRTVersion == COMMON_KEY:
                return 1
            return 2

        results.sort(key=lambda ex: (_bucket(ex), ex.name))
        return results

    def all(self) -> List[Example]:
        with self._lock:
            return list(self._examples.values())


# ---------------------------------------------------------------------------
# FastAPI app + request/response models
# ---------------------------------------------------------------------------


class AddExampleRequest(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    platform: str = Field(..., min_length=1)
    TensorRTVersion: str = Field(..., min_length=1)


class GetExamplesRequest(BaseModel):
    platform: str = Field(..., min_length=1)
    TensorRTVersion: str = Field(..., min_length=1)


def create_app(examples_dir: str) -> FastAPI:
    """Application factory. Useful for tests and uvicorn factory style."""

    store = ExampleStore(examples_dir)
    store.load_from_disk()

    app = FastAPI(name="Example Server", version="1.0.0")
    app.state.store = store

    @app.get("/health")
    def health() -> Dict[str, object]:
        return {
            "ok": True,
            "examples_dir": store.root_dir,
            "loaded": len(store.all()),
        }

    @app.post("/add_example")
    def add_example(req: AddExampleRequest) -> Dict[str, object]:
        try:
            example = store.add(
                name=req.name,
                description=req.description,
                content=req.content,
                platform=req.platform,
                tensorrt_version=req.TensorRTVersion,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "ok": True,
            "example": example.to_dict(),
            "total": len(store.all()),
        }

    @app.post("/get_examples")
    def get_examples(req: GetExamplesRequest) -> Dict[str, object]:
        matched = store.match(req.platform, req.TensorRTVersion)
        return {
            "ok": True,
            "count": len(matched),
            "examples": [ex.to_dict() for ex in matched],
        }

    @app.get("/list_all")
    def list_all() -> Dict[str, object]:
        items = store.all()
        return {
            "count": len(items),
            "examples": [ex.to_dict() for ex in items],
        }

    # @app.post("/reload")
    # def reload_examples() -> Dict[str, object]:
    #     store.load_from_disk()
    #     return {"ok": True, "loaded": len(store.all())}

    return app


# ---------------------------------------------------------------------------
# UDP discovery service
# ---------------------------------------------------------------------------


DEFAULT_DISCOVERY_QUERY = "example_server"


def _local_ip_for_peer(peer_addr: Tuple[str, int]) -> str:
    """Return the local IP that the kernel would use to reach ``peer_addr``.

    No packet is actually sent on the temporary UDP socket; ``connect``
    only sets the route. Falls back to ``127.0.0.1`` if nothing else is
    available.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((peer_addr[0], 1))
            return probe.getsockname()[0]
    except OSError:
        pass
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


class UdpDiscoveryServer(threading.Thread):
    """Background UDP listener for HTTP-server discovery.

    Reply contract
    --------------
    Probe (UDP datagram, UTF-8 JSON):
        {"query": "<magic>"}            # default magic: "example_server"
    Reply (UDP datagram, UTF-8 JSON):
        {"ok": true, "ip": "<ip>", "port": <http_port>}

    Datagrams that are not valid JSON or do not match the magic string
    are silently dropped to avoid responding to unrelated traffic.
    """

    def __init__(
        self,
        bind_host: str,
        bind_port: int,
        http_port: int,
        magic_query: str = DEFAULT_DISCOVERY_QUERY,
        announced_ip: Optional[str] = None,
    ) -> None:
        super().__init__(name="udp-discovery", daemon=True)
        self.bind_host = bind_host
        self.bind_port = bind_port
        self.http_port = http_port
        self.magic_query = magic_query
        self.announced_ip = announced_ip
        self._stop_event = threading.Event()
        self._sock: Optional[socket.socket] = None

    def stop(self) -> None:
        self._stop_event.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self.bind_host, self.bind_port))
        except OSError as exc:
            print(
                json.dumps(
                    {
                        "event": "udp_bind_failed",
                        "bind": f"{self.bind_host}:{self.bind_port}",
                        "error": str(exc),
                    }
                )
            )
            sock.close()
            return

        sock.settimeout(0.5)
        self._sock = sock
        print(
            json.dumps(
                {
                    "event": "udp_discovery_listening",
                    "bind": f"{self.bind_host}:{sock.getsockname()[1]}",
                    "http_port": self.http_port,
                    "magic_query": self.magic_query,
                }
            )
        )

        while not self._stop_event.is_set():
            try:
                data, addr = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break

            if not self._matches_magic(data):
                continue

            local_ip = self.announced_ip or _local_ip_for_peer(addr)
            reply = json.dumps(
                {"ok": True, "ip": local_ip, "port": self.http_port}
            ).encode("utf-8")

            try:
                sock.sendto(reply, addr)
            except OSError as exc:
                print(
                    json.dumps(
                        {
                            "event": "udp_send_failed",
                            "peer": f"{addr[0]}:{addr[1]}",
                            "error": str(exc),
                        }
                    )
                )

        try:
            sock.close()
        except OSError:
            pass

    def _matches_magic(self, data: bytes) -> bool:
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False
        return isinstance(payload, dict) and payload.get("query") == self.magic_query


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Example server")
    default_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), os.pardir, "examples")
    )
    parser.add_argument(
        "--examples-dir",
        default=os.environ.get("EXAMPLES_DIR", default_dir),
        help="Root directory of examples (default: %(default)s).",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Listen host.")
    parser.add_argument("--port", type=int, default=19000, help="Listen port.")
    parser.add_argument(
        "--udp-host",
        default="0.0.0.0",
        help="UDP discovery bind host (default: %(default)s).",
    )
    parser.add_argument(
        "--udp-port",
        type=int,
        default=19001,
        help="UDP discovery bind port (default: %(default)s, 0 disables).",
    )
    parser.add_argument(
        "--udp-query",
        default=DEFAULT_DISCOVERY_QUERY,
        help='Magic value of {"query": "..."} that triggers a reply.',
    )
    parser.add_argument(
        "--announce-ip",
        default=None,
        help=(
            "Force the IP reported in UDP discovery replies. Defaults to "
            "auto-detecting the local interface used to reach the peer."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)

    print(
        json.dumps(
            {
                "event": "starting",
                "examples_dir": args.examples_dir,
                "host": args.host,
                "port": args.port,
                "udp_host": args.udp_host,
                "udp_port": args.udp_port,
                "announced_ip": args.announce_ip,
                "udp_query": args.udp_query,
            },
            indent=2,
        )
    )

    app = create_app(args.examples_dir)

    udp_server: Optional[UdpDiscoveryServer] = None
    if args.udp_port and args.udp_port > 0:
        udp_server = UdpDiscoveryServer(
            bind_host=args.udp_host,
            bind_port=args.udp_port,
            http_port=args.port,
            magic_query=args.udp_query,
            announced_ip=args.announce_ip,
        )
        udp_server.start()

    import uvicorn

    try:
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level=args.log_level,
        )
    finally:
        if udp_server is not None:
            udp_server.stop()
            udp_server.join(timeout=2.0)


if __name__ == "__main__":
    main()
