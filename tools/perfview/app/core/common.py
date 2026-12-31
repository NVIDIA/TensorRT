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

"""Small helpers shared by the API layer and the view services."""
from datetime import datetime, timedelta

from fastapi.responses import JSONResponse

RESPONSE_STATUS_SUCCESS = "ok"
RESPONSE_STATUS_FAILED = "failed"


class ApiError(Exception):
    """A domain-level failure to report to the client.

    Service-layer code raises this instead of building HTTP responses; the
    global handler in app.main converts it into the standard failed envelope.
    """

    def __init__(self, message, **extra):
        """Store the error message and any extra fields for the failed envelope.

        Args:
            message: Human-readable error message reported to the client.
            **extra: Additional keyword fields merged into the failure
                response envelope.
        """
        super().__init__(message)
        self.message = message
        self.extra = extra


def success(**obj):
    """Build the standard success JSON envelope: {"status": "ok", "data": {...kwargs}}.

    Args:
        **obj: Keyword fields placed under the "data" key of the envelope.

    Returns:
        fastapi JSONResponse with {"status": "ok", "data": {...kwargs}}.
    """
    return JSONResponse(dict(status=RESPONSE_STATUS_SUCCESS, data=obj))


def failed(msg, **kwargs):
    """Build the standard failure JSON envelope: {"status": "failed", "message": msg, ...kwargs}.

    Args:
        msg: Human-readable failure message.
        **kwargs: Additional top-level fields merged into the envelope.

    Returns:
        fastapi JSONResponse with {"status": "failed", "message": msg, ...kwargs}.
    """
    return JSONResponse(dict(status=RESPONSE_STATUS_FAILED, message=msg, **kwargs))


def format_date(date: datetime) -> str:
    """Format a naive UTC timestamp as "YYYY-mm-dd HH:MM:SS" in UTC+8.

    Args:
        date: Naive datetime assumed to be in UTC.

    Returns:
        The timestamp shifted by +8 hours, formatted as "YYYY-mm-dd HH:MM:SS".
    """
    # Historical contract: timestamps are stored naive and rendered in UTC+8.
    return (date + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M:%S")


def is_safe_name(name: str) -> bool:
    """Reject names that could escape their storage folder.

    Args:
        name: File or folder name to validate.

    Returns:
        True when name is non-empty, is not ".", and contains no "..",
        path separators or NUL bytes;
        False otherwise.
    """
    return bool(name) and name != "." and all(part not in name for part in ("..", "/", "\\", "\x00"))
