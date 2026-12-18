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

"""PerfView server: FastAPI application assembly.

Run with `uvicorn app.main:app` from the repository root (see scripts/).

API conventions: every JSON endpoint responds with the envelope
`{"status": "ok", "data": {...}}` or `{"status": "failed", "message": "..."}`.
Validation errors return the same envelope with HTTP 400 and unexpected
exceptions with HTTP 500, so clients never receive a bare HTML error page.
"""
import argparse
import fcntl
import os
import traceback
from contextlib import asynccontextmanager

import fastapi
import urllib3
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.core.common import ApiError, RESPONSE_STATUS_FAILED, success
from app.core.config import DATA_ROOT, SERVER_NAME, SERVER_VERSION, VIEWS_ROOT
from app.services.pipeline_runner import async_pipeline_runner
from app.routers import agent, chat, files, issues, pages, profiling, views

urllib3.disable_warnings()


@asynccontextmanager
async def lifespan(app: fastapi.FastAPI):
    """Application lifespan: start the async pipeline runner on startup and stop it on shutdown.

    The first worker after a full stop recovers unfinished agent tasks (their
    workers died with the previous server). Sibling workers retain a shared
    lifetime lock, so starting or replacing one worker cannot mark another
    worker's active tasks as failed. Orphaned profiling runs are repaired per
    view when the view is opened (repair_view_profiling_runs), not here.

    Args:
        app: The FastAPI application instance being started.

    Returns:
        An async context manager (via asynccontextmanager) that yields while
        the application is running.
    """
    from db import dao
    from db.models import SessionLocal
    # Keep this descriptor open for the whole worker lifetime. All workers
    # sharing a database must also share DATA_ROOT (including this lock).
    with open(os.path.join(DATA_ROOT, ".workers.lock"), "a+") as worker_lock:
        try:
            fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            first_worker = True
        except BlockingIOError:
            first_worker = False
        if first_worker:
            session = SessionLocal()
            try:
                count = dao.fail_unfinished_agent_tasks(
                    session, "Interrupted: the PerfView server restarted while this session was active.")
                session.commit()
                if count > 0:
                    print(f"Marked {count} orphaned agent session(s) as errored after restart.")
            except Exception:
                session.rollback()
                traceback.print_exc()
            finally:
                session.close()
        # Wait for initial recovery, then coexist with existing workers.
        fcntl.flock(worker_lock, fcntl.LOCK_SH)
        async_pipeline_runner.start()
        try:
            yield
        finally:
            async_pipeline_runner.stop()


# title/version mirror GET /api/server/info, so /docs shows the real release.
app = fastapi.FastAPI(title=SERVER_NAME, version=SERVER_VERSION, lifespan=lifespan)


@app.middleware("http")
async def revalidate_by_default(request: fastapi.Request, call_next):
    """Make browsers revalidate every response that sets no caching policy.

    Pages and /static files carry no version in their URLs, and without a
    Cache-Control header browsers cache them heuristically (from
    Last-Modified) and keep running stale JavaScript after a deployment -
    e.g. an old perf_agent.js generating an outdated agent startup script.
    "no-cache" still lets the browser keep its copy but makes it check the
    ETag first, so an unchanged file costs a 304.

    Args:
        request: The incoming request.
        call_next: The next ASGI handler.

    Returns:
        The handler's response, with "Cache-Control: no-cache" added when it
        set no Cache-Control of its own.
    """
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response
# Only per-view artifacts (model.graph.json, view.svg) are served statically;
# mounting VIEWS_ROOT (not DATA_ROOT) keeps the SQLite db, the raw uploaded
# files store and temp/chat artifacts off the public static path.
app.mount("/datas/views", StaticFiles(directory=VIEWS_ROOT), name="datas")


@app.exception_handler(ApiError)
async def api_error_handler(request: fastapi.Request, exc: ApiError):
    """Convert a raised ApiError into the standard failed JSON envelope.

    Args:
        request: The request during which the error was raised (unused).
        exc: The ApiError carrying the message and optional extra fields.

    Returns:
        JSONResponse {"status": "failed", "message": ..., **extra} with
        HTTP 200 (clients read the envelope status, not the HTTP code).
    """
    # Domain-level failures keep HTTP 200: clients read the envelope status.
    return JSONResponse({"status": RESPONSE_STATUS_FAILED, "message": exc.message, **exc.extra}, status_code=200)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: fastapi.Request, exc: RequestValidationError):
    """Convert request-validation failures into the standard failed JSON envelope.

    Args:
        request: The request whose payload failed validation (unused).
        exc: The RequestValidationError listing the invalid fields.

    Returns:
        JSONResponse {"status": "failed", "message": "Invalid request: ..."}
        with HTTP 400, the message joining each error's location and reason.
    """
    details = "; ".join(
        f"{'.'.join(str(part) for part in error.get('loc', []))}: {error.get('msg', 'invalid')}"
        for error in exc.errors()
    )
    return JSONResponse({"status": RESPONSE_STATUS_FAILED, "message": f"Invalid request: {details}"}, status_code=400)


@app.exception_handler(Exception)
async def unhandled_error_handler(request: fastapi.Request, exc: Exception):
    """Convert any unhandled exception into the standard failed JSON envelope.

    The traceback is printed to the server log before responding.

    Args:
        request: The request during which the exception escaped (unused).
        exc: The unhandled exception.

    Returns:
        JSONResponse {"status": "failed", "message": "Internal server error:
        ..."} with HTTP 500.
    """
    traceback.print_exception(exc)
    return JSONResponse({"status": RESPONSE_STATUS_FAILED, "message": f"Internal server error: {exc}"}, status_code=500)

app.include_router(pages.router)
app.include_router(files.router)
app.include_router(views.router)
app.include_router(issues.router)
app.include_router(profiling.router)
app.include_router(agent.router)
app.include_router(chat.router)
# Mounted after the routers: a mount matches its whole prefix, so a route
# under /static (the generated /static/version.js) must be registered first.
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/api/meta/routes")
async def list_api_routes():
    """Live index of every API route: method, path and one-line summary.

    Used by the chat agent (and any client) to discover the server's
    capabilities without a maintained document; the summary is the first
    line of each endpoint's docstring.

    Returns:
        Success envelope {"status": "ok", "data": {"routes": [...]}} sorted
        by path.
    """
    routes = []
    for route in app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api/"):
            continue
        methods = sorted(m for m in (getattr(route, "methods", None) or []) if m not in ("HEAD", "OPTIONS"))
        endpoint = getattr(route, "endpoint", None)
        summary = ""
        if endpoint is not None and endpoint.__doc__:
            summary = endpoint.__doc__.strip().split("\n")[0]
        routes.append(dict(methods=methods, path=path, summary=summary))
    routes.sort(key=lambda r: r["path"])
    return success(routes=routes)


if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser("Run onnx view server")
    parser.add_argument("--port", type=int, default=8891, help="Server port")
    args = parser.parse_args()
    uvicorn.run(app, host="0.0.0.0", port=args.port)
