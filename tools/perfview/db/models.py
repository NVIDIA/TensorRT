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

from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy import Column, Integer, String, DateTime, BigInteger, Float, Text
from sqlalchemy.dialects.mysql import MEDIUMTEXT

# MySQL rejects length-less VARCHAR in DDL, so every String column carries an
# explicit length (mirroring db/product_mysql.sql); large payloads use TEXT
# upgraded to MEDIUMTEXT (16MB) on MySQL.
MediumText = Text().with_variant(MEDIUMTEXT(), "mysql")
import os

Base = declarative_base()

PERFVIEW_DATABASE = os.getenv("PERFVIEW_DATABASE", "sqlite")

if PERFVIEW_DATABASE == "sqlite":
    if os.getenv("PERFVIEW_VERBOSE") == "1":
        print(f"Starting with {PERFVIEW_DATABASE}")
    PERFVIEW_DATA_ROOT = os.path.abspath(os.getenv("PERFVIEW_DATA_ROOT", "./datas"))
    PERFVIEW_DATABASE_FILE = os.path.abspath(os.getenv("PERFVIEW_DATABASE_FILE", os.path.join(PERFVIEW_DATA_ROOT, "perfview.db")))
    # A fresh checkout has no data folder yet; sqlite cannot create the
    # database file unless its directory exists. Together with create_all
    # below this makes the first server start fully self-bootstrapping.
    os.makedirs(os.path.dirname(PERFVIEW_DATABASE_FILE), exist_ok=True)
    SQLALCHEMY_DATABASE_URL = f"sqlite:///{PERFVIEW_DATABASE_FILE}"
    engine = create_engine(
        SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False, "timeout": 500}
    )
else:
    PERFVIEW_DB_USER = os.getenv("PERFVIEW_DB_USER", "root")
    PERFVIEW_DB_PASSWORD = os.getenv("PERFVIEW_DB_PASSWORD")
    if PERFVIEW_DB_PASSWORD is None:
        raise RuntimeError("PERFVIEW_DB_PASSWORD must be set when PERFVIEW_DATABASE is not sqlite")
    PERFVIEW_DB_HOST = os.getenv("PERFVIEW_DB_HOST", "127.0.0.1")
    PERFVIEW_DB_PORT = os.getenv("PERFVIEW_DB_PORT", "3306")
    PERFVIEW_DB_NAME = os.getenv("PERFVIEW_DB_NAME", "trt_perf_view_dev")
    PERFVIEW_DB_CHARSET = os.getenv("PERFVIEW_DB_CHARSET", "utf8mb3")
    SQLALCHEMY_DATABASE_URL = URL.create(
        "mysql+pymysql",
        username=PERFVIEW_DB_USER,
        password=PERFVIEW_DB_PASSWORD,
        host=PERFVIEW_DB_HOST,
        port=int(PERFVIEW_DB_PORT),
        database=PERFVIEW_DB_NAME,
        query={"charset": PERFVIEW_DB_CHARSET},
    )
    engine = create_engine(
        SQLALCHEMY_DATABASE_URL,
        pool_size=10,
        max_overflow=20,
        pool_recycle=300,
        pool_pre_ping=True,
        pool_timeout=30,
        # pymysql sockets have NO timeout by default: a connection dying
        # MID-QUERY (network drop, mysql restart, silent firewall cut) blocks
        # the calling thread - and with the app's sync-DB-in-async-endpoint
        # style, the whole worker event loop - FOREVER. pre_ping only guards
        # checkout, not an in-flight read. Bounded socket ops turn that wedge
        # into an OperationalError the pool then heals from.
        connect_args={"connect_timeout": 10, "read_timeout": 300, "write_timeout": 300},
    )
    
if os.getenv("PERFVIEW_VERBOSE") == "1":
    print(f"Database URI: {engine.url.render_as_string(hide_password=True)}")

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

class File(Base):
    """An uploaded/stored file; the content lives in FILES_ROOT under the zero-padded id."""
    __tablename__ = "files"

    id = Column(Integer, primary_key=True, index=True)
    virtual_folder = Column(String(1024), index=True)
    name = Column(String(1024), index=True)
    description = Column(String(4096))
    signature = Column(String(255))
    size_bytes = Column(BigInteger)
    create_time = Column(DateTime)
    update_time = Column(DateTime)

class View(Base):
    """A PerfView view (onnx, onnx_with_kernel_match or trex); meta_data holds its JSON metadata.

    Views are soft-deleted: status is "normal" for live views and "delete"
    for removed ones; no row or on-disk data is ever destroyed.
    """
    __tablename__ = "views"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(1024), index=True)
    virtual_folder = Column(String(1024), index=True)
    view_type = Column(String(255), index=True)
    status = Column(String(32), index=True, default="normal")
    meta_data = Column(MediumText)
    create_time = Column(DateTime)
    update_time = Column(DateTime)

class Issue(Base):
    """A user comment/issue attached to a view; soft-deleted via status."""
    __tablename__ = "issues"

    id = Column(Integer, primary_key=True, index=True)
    keywords = Column(String(4096))
    creator  = Column(String(255), index=True)
    status   = Column(String(255), index=True)
    view_id   = Column(Integer, index=True)
    perf_impact = Column(Float)
    associate_nodes = Column(MediumText)
    description = Column(String(4096))
    create_time = Column(DateTime)
    update_time = Column(DateTime)

class AgentTask(Base):
    """One perf-agent optimization session on a remote board.

    The worker process writes every state transition here (statuses: queued,
    preparing, uploading, launching, running, completed, stopped, error), the
    API reads it, and terminate_requested carries the stop signal from the
    API to the worker - no shared files are involved. config holds a
    redacted JSON snapshot of the submission (never passwords or API keys).
    """
    __tablename__ = "agent_tasks"

    id = Column(Integer, primary_key=True, index=True)
    task_id = Column(String(255), unique=True, index=True)
    view_id = Column(Integer, index=True)
    status = Column(String(32), index=True, default="queued")
    message = Column(Text, default="")
    launched_url = Column(String(1024))
    terminate_requested = Column(Integer, default=0)
    config = Column(MediumText)
    # JSON array of {time, status, message} entries - the session's full
    # message history (the log); `message` keeps only the latest entry.
    history = Column(MediumText)
    create_time = Column(DateTime)
    update_time = Column(DateTime)

class ChatSession(Base):
    """One chat-agent conversation attached to a view.

    Sessions are created from the viewer's Chat Agent panel; the session_id
    is a client-generated UUID and the title comes from the first user
    message. Messages live in chat_messages; deleting a session removes its
    messages too (handled in the DAO).
    """
    __tablename__ = "chat_sessions"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), unique=True, index=True)
    view_id = Column(Integer, index=True)
    title = Column(String(255), default="New chat")
    create_time = Column(DateTime)
    update_time = Column(DateTime)


class ChatMessage(Base):
    """One message of a chat-agent conversation.

    content holds the full OpenAI-style message object as a JSON string
    (role/content/tool_calls/tool_call_id), so a reloaded session can
    continue the conversation with complete tool context. The autoincrement
    id provides the ordering.
    """
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), index=True)
    role = Column(String(32))
    content = Column(MediumText)
    create_time = Column(DateTime)


class ChatArtifact(Base):
    """A downloadable artifact bundle minted for the chat agent.

    Each row maps an unguessable token to a directory under the server's
    temp folder (chat_artifacts/<token>/) holding one or more files - either
    generated by the run-python tool (PERFVIEW_OUTPUT_DIR) or copied from a
    server path. Download URLs never expire.
    """
    __tablename__ = "chat_artifacts"

    id = Column(Integer, primary_key=True, index=True)
    token = Column(String(64), unique=True, index=True)
    view_id = Column(Integer, index=True)
    name = Column(String(255), default="artifact")
    path = Column(String(1024))
    create_time = Column(DateTime)


# Schema bootstrap. Multi-worker uvicorn imports this module once per
# worker CONCURRENTLY, so both create_all and the forward migrations must
# tolerate an "already exists" race lost to a sibling worker - while real
# problems (bad credentials, unreachable database) must still fail fast.
with engine.connect():
    pass  # connectivity/authentication errors surface here, unswallowed
try:
    Base.metadata.create_all(bind=engine)
except Exception as _bootstrap_error:
    if "exist" not in str(_bootstrap_error).lower() and "duplicate" not in str(_bootstrap_error).lower():
        raise
    print(f"create_all raced with another worker (continuing): {_bootstrap_error}")

# Lightweight forward migrations: databases created before soft deletion lack
# views.status; ones before the agent message log lack agent_tasks.history.
from sqlalchemy import inspect as _sa_inspect, text as _sa_text


def _add_column_if_missing(table, column, ddl):
    """Run an ADD COLUMN migration, tolerating concurrent-worker races.

    Args:
        table: Table name to inspect.
        column: Column that must exist after the call.
        ddl: Full ALTER TABLE statement executed when the column is missing.

    Returns:
        None.
    """
    inspector = _sa_inspect(engine)
    if table not in inspector.get_table_names():
        return
    if column in {col["name"] for col in inspector.get_columns(table)}:
        return
    try:
        with engine.begin() as conn:
            conn.execute(_sa_text(ddl))
        print(f"Migrated: added {table}.{column} column.")
    except Exception as error:
        # A competing worker is the only recoverable DDL failure: verify
        # that its migration actually created the required column.
        if column not in {col["name"] for col in _sa_inspect(engine).get_columns(table)}:
            raise
        print(f"Migration of {table}.{column} raced with another worker (continuing): {error}")


_add_column_if_missing("views", "status",
                       "ALTER TABLE views ADD COLUMN status VARCHAR(32) DEFAULT 'normal'")
_add_column_if_missing("agent_tasks", "history",
                       "ALTER TABLE agent_tasks ADD COLUMN history MEDIUMTEXT"
                       if engine.dialect.name == "mysql" else
                       "ALTER TABLE agent_tasks ADD COLUMN history TEXT")
