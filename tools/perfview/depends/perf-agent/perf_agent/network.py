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

"""Networking helpers: local IP detection and example-server UDP discovery."""

import json
import os
import socket

from perf_agent.console import info_print

#: Default UDP port the example server listens on for discovery broadcasts.
DEFAULT_DISCOVERY_UDP_PORT = 19001


def get_local_ip() -> str:
    """Best-effort detection of the local outbound IP address.

    Opens a UDP socket towards a public address (no packet is actually sent
    for connect on UDP) and reads the socket's local address. Falls back to
    ``127.0.0.1`` when the host has no route.
    """
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(1.0)
        sock.connect(("8.8.8.8", 80))
        local_ip = sock.getsockname()[0]
        sock.close()
        return local_ip
    except Exception:
        return "127.0.0.1"


def discover_example_server() -> str | None:
    """Locate the example server on the LAN via a UDP broadcast query.

    The broadcast address defaults to the ``/24`` broadcast of the local IP
    and can be overridden with the ``AGENT_EXAMPLE_SERVER_BROADCAST_IP``
    environment variable; the port with ``AGENT_EXAMPLE_SERVER_UDP_PORT``.

    Returns:
        ``"<ip>:<port>"`` of the discovered server, or ``None`` on failure.
    """
    sock = None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(1.0)

        broadcast_ip = os.environ.get("AGENT_EXAMPLE_SERVER_BROADCAST_IP")
        if broadcast_ip is None:
            local_ip_parts = get_local_ip().split(".")[:3] + ["255"]
            broadcast_ip = ".".join(local_ip_parts)

        udp_port = int(os.environ.get("AGENT_EXAMPLE_SERVER_UDP_PORT", str(DEFAULT_DISCOVERY_UDP_PORT)))
        info_print(f"Sending broadcast to {broadcast_ip}:{udp_port}")

        sock.sendto(json.dumps({"query": "example_server"}).encode(), (broadcast_ip, udp_port))
        data, _ = sock.recvfrom(2048)
        result = json.loads(data)
        if result["ok"]:
            ip, port = result["ip"], result["port"]
            info_print(f"Discovered example server: {ip}:{port}")
            return f"{ip}:{port}"

        info_print(f"Failed to discover example server: {result}")
        return None
    except Exception as e:
        info_print(f"Failed to discover example server: {e}")
        return None
    finally:
        if sock is not None:
            sock.close()


def resolve_example_server(example_server: str | None) -> str | None:
    """Resolve a raw example-server setting to a usable address.

    The single owner of the setting's semantics, shared by every frontend:
    empty/None disables the remote example store, the sentinel ``"discover"``
    locates the server via UDP broadcast, anything else is used verbatim as
    ``host:port``.

    Args:
        example_server: Raw value from ``--example-server`` or the
            ``AGENT_EXAMPLE_SERVER`` environment variable.

    Returns:
        The resolved ``host:port`` address, or ``None`` when the store is
        disabled or discovery found no server.
    """
    if not example_server:
        return None
    if example_server == "discover":
        example_server = discover_example_server()
        if example_server is None:
            info_print("Fallback to local examples since failed to discover example server.")
    return example_server
