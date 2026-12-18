#!/bin/bash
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


set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SERVER_SCRIPT_REL="scripts/start.sh"
SERVER_SCRIPT_ABS="${REPO_ROOT}/scripts/start.sh"
# start.sh ends in `exec python -m app.serve ...`, which REPLACES the bash
# wrapper, so the running server's argv is this python command line, never
# "bash scripts/start.sh". Must mirror start.sh's exec line exactly.
SERVER_CMD="python -m app.serve --host 0.0.0.0 --workers 8 --port 8891"
DRY_RUN=0

for arg in "$@"; do
    case "${arg}" in
        --dry-run|--dyr-run)
            DRY_RUN=1
            ;;
        *)
            echo "Unknown argument: ${arg}"
            echo "Usage: bash scripts/stop.sh [--dry-run]"
            exit 1
            ;;
    esac
done

find_server_roots() {
    local pid
    local cmd

    while read -r pid cmd; do
        case "${cmd}" in
            # Exact matches only: the exec'd server command line (see
            # SERVER_CMD above) plus the bash wrapper forms, kept for
            # launchers that do not exec. Exact equality avoids killing
            # unrelated processes that merely mention the command.
            "${SERVER_CMD}"|\
            "bash ${SERVER_SCRIPT_REL}"|"bash ${SERVER_SCRIPT_ABS}"|\
            "/bin/bash ${SERVER_SCRIPT_REL}"|"/bin/bash ${SERVER_SCRIPT_ABS}"|\
            "${SERVER_SCRIPT_REL}"|"${SERVER_SCRIPT_ABS}")
                echo "${pid}"
                ;;
        esac
    done < <(ps -eo pid=,args=)
}

collect_descendants() {
    local parent_pid="$1"
    local child_pid

    while read -r child_pid; do
        [[ -z "${child_pid}" ]] && continue
        collect_descendants "${child_pid}"
        echo "${child_pid}"
    done < <(pgrep -P "${parent_pid}" || true)
}

mapfile -t root_pids < <(find_server_roots)

if [[ "${#root_pids[@]}" -eq 0 ]]; then
    echo "No running process found for ${SERVER_SCRIPT_REL}."
    exit 0
fi

declare -a kill_pids=()
for root_pid in "${root_pids[@]}"; do
    while read -r pid; do
        [[ -z "${pid}" ]] && continue
        kill_pids+=("${pid}")
    done < <(collect_descendants "${root_pid}")
    kill_pids+=("${root_pid}")
done

mapfile -t unique_pids < <(printf '%s\n' "${kill_pids[@]}" | awk '!seen[$0]++')

echo "Stopping process tree for ${SERVER_SCRIPT_REL}: ${unique_pids[*]}"
if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "Dry run enabled. No signals were sent."
    exit 0
fi

kill "${unique_pids[@]}" 2>/dev/null || true
sleep 1

mapfile -t remaining_pids < <(
    for pid in "${unique_pids[@]}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            echo "${pid}"
        fi
    done
)

if [[ "${#remaining_pids[@]}" -gt 0 ]]; then
    echo "Force killing remaining processes: ${remaining_pids[*]}"
    kill -9 "${remaining_pids[@]}" 2>/dev/null || true
fi

echo "Done."