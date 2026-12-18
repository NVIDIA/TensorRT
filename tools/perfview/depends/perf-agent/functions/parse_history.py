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

import json
import re
from pathlib import Path

# Each record: "YYYY-MM-DD HH:MM:SS { ...pretty-printed json... }"
_RECORD_START_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} ",
    re.MULTILINE,
)

def parse_history(path: str | Path) -> list[dict]:
    """Parse a session history.jsonl file into a list of message dicts.

    File format (from main.py write_history):
        <timestamp> <json object, indent=4>

    Returns:
        List of message dicts (role, content, tool_calls, etc.).
    """
    text = Path(path).read_text(encoding="utf-8")
    chunks = _RECORD_START_RE.split(text)

    messages: list[dict] = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        messages.append(json.loads(chunk))
    return messages

if __name__ == "__main__":
    history = parse_history("sessions/2026-05-27_07-58-45-profiling/history.jsonl")
    # for message in history:
    #     print(message)

    print(history[2]["content"])