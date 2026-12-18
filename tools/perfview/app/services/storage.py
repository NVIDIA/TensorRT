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

"""Database-backed file storage: registering uploads and loading stored files.

Every uploaded artifact lives in FILES_ROOT under its zero-padded database id.
The helpers here keep the JSON metadata shapes returned by the API stable.
"""
import json
import os
import shutil
import traceback
from tempfile import NamedTemporaryFile

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.common import ApiError, format_date
from app.core.config import FILES_ROOT, TEMP_DIR, stored_file_path
from app.core.fileio import LockedFile, download_file, extract_file_name_by_url
from db import dao, schemas


def file_meta(instance, with_signature=False, **extra):
    """Metadata dict for a stored file, keyed by `name` (view/file info APIs).

    Args:
        instance: File ORM row to describe.
        with_signature: When True, include the file's content signature under
            the "signature" key.
        **extra: Additional key/value pairs merged into the result.

    Returns:
        Dict with keys file_id, name, description, size_bytes, virtual_folder,
        create_time, update_time (formatted dates), plus optional signature
        and any extra entries.
    """
    meta = dict(
        file_id=instance.id,
        name=instance.name,
        description=instance.description,
        size_bytes=instance.size_bytes,
        virtual_folder=instance.virtual_folder,
        create_time=format_date(instance.create_time),
        update_time=format_date(instance.update_time),
    )
    if with_signature:
        meta["signature"] = instance.signature
    meta.update(extra)
    return meta


def uploaded_file_meta(instance):
    """Metadata dict for upload endpoints, keyed by `file_name`.

    Args:
        instance: File ORM row to describe.

    Returns:
        Dict with keys file_id, file_name, size_bytes, create_time,
        update_time (formatted dates), virtual_folder and description.
    """
    return dict(
        file_id=instance.id,
        file_name=instance.name,
        size_bytes=instance.size_bytes,
        create_time=format_date(instance.create_time),
        update_time=format_date(instance.update_time),
        virtual_folder=instance.virtual_folder,
        description=instance.description,
    )


def attachment_meta(instance):
    """Metadata dict stored in a view's attachment list.

    Args:
        instance: File ORM row to describe.

    Returns:
        Dict with keys file_id, name, size_bytes, create_time and update_time
        (formatted dates).
    """
    return dict(
        file_id=instance.id,
        name=instance.name,
        size_bytes=instance.size_bytes,
        create_time=format_date(instance.create_time),
        update_time=format_date(instance.update_time),
    )


def register_file(db: Session, source_path, *, name, folder, description, signature, size_bytes, link=False):
    """Create a files-table row for source_path and place the content in FILES_ROOT.

    The content is moved by default; with link=True a symlink is created
    instead (used for files that must stay at their reference location).
    Deduplicated by signature: an existing row is reused by dao.create_file.

    Args:
        db: Database session.
        source_path: Path of the content to move (or symlink target).
        name: Display file name stored in the row.
        folder: Virtual folder the file is registered under.
        description: Free-form description stored in the row.
        signature: Content signature used for deduplication.
        size_bytes: Content size in bytes.
        link: When True, symlink source_path into FILES_ROOT instead of moving it.

    Returns:
        The created (or signature-deduplicated existing) File ORM instance.
    """
    os.makedirs(FILES_ROOT, exist_ok=True)
    instance, created = dao.create_file(db, schemas.File(
        virtual_folder=folder,
        name=name,
        signature=signature,
        description=description,
        size_bytes=size_bytes,
    ))
    path = stored_file_path(instance.id)
    # Deduplication reuses both the row and its existing content. Replacing
    # a stored upload with a caller's reference link makes every existing
    # view depend on that reference's lifetime.
    if not created and os.path.exists(path):
        if not link and not os.path.samefile(source_path, path):
            os.unlink(source_path)
        return instance
    # Whatever sits at the path of a NEW row is a leftover, never this row's
    # content: a registration whose transaction rolled back leaves its moved
    # file behind and SQLite hands the same id to the next insert. A missing
    # reference target of a reused row leaves a dangling link. Replace the
    # entry itself in both cases, never write through it.
    if os.path.lexists(path):
        os.unlink(path)
    if link:
        os.symlink(source_path, path)
    else:
        shutil.move(source_path, path)
    return instance


async def download_url_to_temp(file_url):
    """Download file_url into a new temp file without touching the database.

    Kept separate from registration so callers that register several
    downloads (view forks) can finish every slow transfer before their
    transaction takes the database write lock.

    Args:
        file_url: URL to download; the download runs in a thread pool.

    Returns:
        Tuple (temp_path, signature, size_bytes) for the downloaded content;
        the caller owns temp_path (register_file moves it, or the caller
        removes it).

    Raises:
        ApiError: when the download fails (the temp file is removed).
    """
    with NamedTemporaryFile(delete=False, dir=TEMP_DIR) as tf:
        # The download is blocking; keep it off the event loop.
        signature = await run_in_threadpool(download_file, file_url, tf.name)
    if signature is None:
        # Remove the empty temp file so failed downloads don't leak into TEMP_DIR.
        try:
            os.unlink(tf.name)
        except OSError:
            pass
        raise ApiError(f"Download failed from url: {file_url}")
    return tf.name, signature[0], signature[1]


async def create_file_from_url_implement(file_url, file_name, folder, description, db: Session):
    """Download file_url and register it as a stored file, then commit.

    Args:
        file_url: URL to download; the download runs in a thread pool.
        file_name: Name to register the file under; when None or empty it is
            derived from the URL.
        folder: Virtual folder for the new file row.
        description: Description stored in the file row.
        db: Database session.

    Returns:
        Dict {"file_id": <int row id>, "file_name": <str name used>}.

    Raises:
        ApiError: when the download fails.
    """
    if file_name is None or file_name == "":
        file_name = extract_file_name_by_url(file_url)

    temp_path, signature, size_bytes = await download_url_to_temp(file_url)
    instance = register_file(
        db, temp_path,
        name=file_name, folder=folder, description=description,
        signature=signature, size_bytes=size_bytes,
    )
    db.commit()
    return dict(file_id=instance.id, file_name=file_name)


def get_file_instance(db: Session, file_id):
    """Resolve a file id to (path, db_instance), or None if the id or content is missing.

    The returned db_instance can itself be None when the content exists on
    disk but the database row is gone.

    Args:
        db: Database session.
        file_id: Integer id of the stored file; non-int or None yields None.

    Returns:
        Tuple (path, db_instance) where path is the on-disk content location
        and db_instance the File ORM row (possibly None), or None when the id
        is invalid or the content file does not exist.
    """
    if file_id is None or not isinstance(file_id, int):
        return None

    path = stored_file_path(file_id)
    if not os.path.exists(path):
        print(f"Not exist path: {path}")
        return None

    file_instance = dao.find_file_by_id(db, file_id)
    return path, file_instance


def load_normal_file(db: Session, store, key, file_id):
    """Record the metadata of a stored file into store; returns (path, instance).

    An absent reference (file_id is None) returns None; a referenced file that
    exists but cannot be used raises ApiError so the failure is reported
    instead of silently producing a view with missing data.

    Args:
        db: Database session.
        store: Dict receiving the metadata under f"{key}_meta".
        key: Logical name of the file slot (e.g. "layers", "profile").
        file_id: Stored file id, or None for an absent reference.

    Returns:
        Tuple (path, file_instance) for a usable file, or None when file_id is
        absent/invalid or the content is missing on disk.

    Raises:
        ApiError: when the content exists on disk but the database row is missing.
    """
    file = get_file_instance(db, file_id)
    if file is None:
        return None

    path, file_instance = file
    if file_instance is None:
        raise ApiError(f"The {key} file (id={file_id}) is missing from the database.")
    store[f"{key}_meta"] = file_meta(file_instance, with_signature=True)
    return path, file_instance


def load_json_file(db: Session, store, key, file_id):
    """Load a stored JSON file into store[key] plus its metadata; returns the instance.

    Args:
        db: Database session.
        store: Dict receiving the parsed JSON under key and metadata under
            f"{key}_meta".
        key: Logical name of the file slot.
        file_id: Stored file id, or None for an absent reference.

    Returns:
        The File ORM instance, or None when the reference is absent or the
        content is missing on disk.

    Raises:
        ApiError: when the database row is missing or the content is not valid JSON.
    """
    loaded = load_normal_file(db, store, key, file_id)
    if loaded is None:
        return None

    path, file_instance = loaded
    try:
        with LockedFile(path, "r") as f:
            store[key] = json.load(f)
    except Exception as e:
        traceback.print_exception(e)
        raise ApiError(f"Failed to parse the {key} file '{file_instance.name}' (id={file_id}) as JSON: {e}")
    return file_instance
