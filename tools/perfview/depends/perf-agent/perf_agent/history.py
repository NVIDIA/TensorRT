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

"""Chat-history repair utilities.

The OpenAI-style message protocol requires that every assistant ``tool_calls``
entry is answered by a matching ``role="tool"`` message before the next
user/assistant turn. Histories interrupted mid-tool-call (user abort, crash,
session reload) can violate this, so we patch them with placeholder results
before replaying them to the LLM.
"""


def fix_message_completion(history_raw_messages: list[dict]) -> list[dict]:
    """Insert placeholder tool results for unanswered tool calls.

    Args:
        history_raw_messages: Messages in OpenAI chat format (``role`` of
            ``user`` / ``assistant`` / ``tool``; assistant messages may carry
            ``tool_calls``).

    Returns:
        A new message list in which every tool call has a matching tool
        result, so the sequence is valid for replay/reload.
    """
    placeholder_content = (
        "[Missing tool result inserted during history repair. "
        "Original tool output is unavailable in this session.]"
    )

    def make_placeholder(pending: dict) -> dict:
        return {
            "role": "tool",
            "tool_call_id": pending["id"],
            "name": pending["name"],
            "content": placeholder_content,
        }

    repaired_messages: list[dict] = []
    pending_tool_calls: list[dict] = []

    for message in history_raw_messages:
        role = message.get("role")

        # About to enter the next user/assistant turn while tool calls are
        # still unresolved: close them with placeholders first.
        if role in {"user", "assistant"} and pending_tool_calls:
            repaired_messages.extend(make_placeholder(pending) for pending in pending_tool_calls)
            pending_tool_calls = []

        repaired_messages.append(message)

        if role == "assistant":
            for tool_call in message.get("tool_calls", []):
                tool_call_id = tool_call.get("id")
                tool_name = tool_call.get("function", {}).get("name")
                if tool_call_id and tool_name:
                    pending_tool_calls.append({"id": tool_call_id, "name": tool_name})
        elif role == "tool":
            tool_call_id = message.get("tool_call_id")
            if tool_call_id:
                pending_tool_calls = [
                    pending for pending in pending_tool_calls if pending["id"] != tool_call_id
                ]

    # History may also end with unresolved tool calls.
    repaired_messages.extend(make_placeholder(pending) for pending in pending_tool_calls)
    return repaired_messages
