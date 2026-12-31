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

"""Issue (comment) management attached to views."""
import json
from datetime import datetime

from fastapi import APIRouter
from sqlalchemy.orm import Session

from app.api_models import CreateIssueRequest, UpdateIssueRequest
from app.core.common import failed, format_date, success
from db import dao, schemas
from db.session import default_db_depends

router = APIRouter(tags=["issues"])


def _issue_response(issue):
    """Convert an Issue ORM instance into its API response dict.

    Args:
        issue: Issue ORM instance (db.schemas.Issue row).

    Returns:
        Dict with keys issue_id, keywords, description, creator, perf_impact,
        create_time/update_time (formatted "YYYY-mm-dd HH:MM:SS" strings) and
        associate_nodes (the stored JSON decoded to a dict).
    """
    return dict(
        issue_id=issue.id,
        keywords=issue.keywords,
        description=issue.description,
        creator=issue.creator,
        perf_impact=issue.perf_impact,
        create_time=format_date(issue.create_time),
        update_time=format_date(issue.update_time),
        associate_nodes=json.loads(issue.associate_nodes),
    )


@router.post("/api/issues/create")
async def create_new_issue(params: CreateIssueRequest, db: Session = default_db_depends):
    """Create an issue on a view and put it first in the view's comments_order; returns the issue fields.

    Args:
        params: CreateIssueRequest with view_id, keywords, description,
            creator, optional perf_impact and the associate_nodes dict.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {...}} whose data holds the
        created issue's fields (issue_id, keywords, description, creator,
        perf_impact, create_time, update_time, associate_nodes), or a failure
        envelope when view_id is unknown.
    """
    with db.begin():
        view_instance = dao.find_view_by_id(db, params.view_id)
        if view_instance is None:
            return failed(f"Unknown view_id: {params.view_id}")

        issue = dao.create_issue(db, schemas.Issue(
            keywords=params.keywords,
            description=params.description,
            view_id=params.view_id,
            creator=params.creator,
            perf_impact=params.perf_impact,
            associate_nodes=json.dumps(params.associate_nodes)
        ))

        meta_data = json.loads(view_instance.meta_data)
        if "comments_order" in meta_data:
            meta_data["comments_order"].insert(0, issue.id)
        else:
            issues = dao.find_issues_by_view_id(db, params.view_id, "normal")
            issue_ids = [item.id for item in issues]
            if issue.id in issue_ids:
                issue_ids.remove(issue.id)
                issue_ids.insert(0, issue.id)
            meta_data["comments_order"] = issue_ids
        view_instance.meta_data = json.dumps(meta_data)
        return success(**_issue_response(issue))


@router.post("/api/issues/update")
async def update_issue(params: UpdateIssueRequest, db: Session = default_db_depends):
    """Update an issue's fields and bump its update_time; returns the updated issue fields.

    Args:
        params: UpdateIssueRequest with issue_id and the new keywords,
            description, creator, optional perf_impact and associate_nodes.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {...}} whose data holds the
        updated issue's fields (issue_id, keywords, description, creator,
        perf_impact, create_time, update_time, associate_nodes), or a failure
        envelope when the issue does not exist (or is deleted).
    """
    with db.begin():
        issue = dao.find_issue_by_id(db, params.issue_id, "normal")
        if issue is None:
            return failed(f"Not found issue: {params.issue_id}")

        issue.keywords = params.keywords
        issue.description = params.description
        issue.creator = params.creator
        issue.perf_impact = params.perf_impact
        issue.associate_nodes = json.dumps(params.associate_nodes)
        issue.update_time = datetime.now()
        return success(**_issue_response(issue))


@router.post("/api/views/{view_id}/issues")
async def get_issuelist_by_view_id(view_id: int, db: Session = default_db_depends):
    """List a view's issues in comments_order (creating the order list on first call).

    Args:
        view_id: Id of the view whose issues are listed.
        db: Database session.

    Returns:
        Success envelope {"status": "ok", "data": {"issues": [...]}} with each
        issue rendered by _issue_response (issue_id, keywords, description,
        creator, perf_impact, create_time, update_time, associate_nodes),
        sorted by the view's comments_order (unlisted issues last), or a
        failure envelope when view_id is unknown.
    """
    with db.begin():
        view_instance = dao.find_view_by_id(db, view_id)
        if view_instance is None:
            return failed(f"Unknown view_id: {view_id}")

        issues = dao.find_issues_by_view_id(db, view_id, "normal")
        meta_data = json.loads(view_instance.meta_data)
        if "comments_order" in meta_data:
            comments_ids_ordered = meta_data["comments_order"]
            order_map = {issue_id: order for order, issue_id in enumerate(comments_ids_ordered)}
            # Issues missing from the order list (e.g. created concurrently) go last.
            issues = sorted(issues, key=lambda x: order_map.get(x.id, len(order_map)))
        else:
            # Only write when the order list is first created; reads must not
            # produce a DB write (and an update_time bump) on every page load.
            meta_data["comments_order"] = [item.id for item in issues]
            view_instance.meta_data = json.dumps(meta_data)

        return success(issues=[_issue_response(issue) for issue in issues])


@router.post("/api/issues/{issue_id}/delete")
async def delete_issue(issue_id: int, db: Session = default_db_depends):
    """Soft-delete an issue (status = "delete") and remove it from the view's comments_order.

    Args:
        issue_id: Id of the issue to delete.
        db: Database session.

    Returns:
        Empty success envelope {"status": "ok", "data": {}}, or a failure
        envelope when the issue or its owning view does not exist.
    """
    with db.begin():
        issue = dao.find_issue_by_id(db, issue_id, "normal")
        if issue is None:
            return failed(f"Not found issue: {issue_id}")
        issue.status = "delete"

        view_instance = dao.find_view_by_id(db, issue.view_id)
        if view_instance is None:
            return failed(f"Unknown view_id: {issue.view_id}")

        meta_data = json.loads(view_instance.meta_data)
        if "comments_order" in meta_data:
            comments_ids_ordered = meta_data["comments_order"]
            if issue.id in comments_ids_ordered:
                comments_ids_ordered.remove(issue.id)
        else:
            issues = dao.find_issues_by_view_id(db, issue.view_id, "normal")
            issue_ids = [item.id for item in issues]
            meta_data["comments_order"] = issue_ids
            if issue.id in issue_ids:
                issue_ids.remove(issue.id)

        view_instance.meta_data = json.dumps(meta_data)
        return success()


@router.post("/api/issues/{issue_id}/move")
async def move_issue_to(issue_id: int, direction: str, db: Session = default_db_depends):
    """Move an issue one position "up" or "down" in the view's comments_order.

    Args:
        issue_id: Id of the issue to move.
        direction: Query parameter, "down" moves the issue one position later;
            any other value moves it one position earlier (clamped at 0).
        db: Database session.

    Returns:
        Empty success envelope {"status": "ok", "data": {}}, or a failure
        envelope when the issue or its owning view does not exist.
    """
    with db.begin():
        issue = dao.find_issue_by_id(db, issue_id, "normal")
        if issue is None:
            return failed(f"Issue {issue_id} not exist.")

        view_id = issue.view_id
        view_instance = dao.find_view_by_id(db, view_id)
        if view_instance is None:
            return failed(f"Unknown view_id: {view_id}")

        meta_data = json.loads(view_instance.meta_data)
        if "comments_order" in meta_data:
            issue_ids = meta_data["comments_order"]
        else:
            issues = dao.find_issues_by_view_id(db, view_id, "normal")
            issue_ids = [item.id for item in issues]
            meta_data["comments_order"] = issue_ids

        if issue.id in issue_ids:
            index = issue_ids.index(issue.id)
            del issue_ids[index]
            target = index + 1 if direction == "down" else index - 1
            issue_ids.insert(max(target, 0), issue.id)

        view_instance.meta_data = json.dumps(meta_data)
    return success()
