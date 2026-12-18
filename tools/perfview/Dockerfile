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

FROM docker.io/python:3.12
LABEL maintainer="tse@nvidia.com"

VOLUME /data
VOLUME /reference

# Database settings are provided at `docker run` time; with the default
# mysql backend the container REQUIRES at least:
#   -e PERFVIEW_DB_PASSWORD=...   (the server refuses to start without it)
#   -e PERFVIEW_DB_HOST=...       (127.0.0.1 inside the container is NOT the host)
# and optionally PERFVIEW_DB_USER / PERFVIEW_DB_NAME / PERFVIEW_DB_PORT /
# PERFVIEW_DB_CHARSET. Set PERFVIEW_DATABASE=sqlite for a standalone run.
ENV PERFVIEW_DATABASE=mysql
ENV PERFVIEW_REFERENCE_DATA_ROOT=/reference
ENV PERFVIEW_DATA_ROOT=/data
ENV PERFVIEW_SERVER_PORT=19220
ENV PERFVIEW_NUM_WORKERS=16
ENV PYTHONPATH=.:depends
WORKDIR /app
RUN mkdir -p /app

# node is required by the graph layout process (app/services/graph_layout.py).
RUN curl -o- https://fnm.vercel.app/install | bash
RUN /bin/bash -c "source ~/.bashrc && fnm install 22 && node -v"

# Single source of python dependencies: requirements.txt. Copied alone
# first so the layer only rebuilds when the dependency list changes.
RUN apt update && apt install -y graphviz sshpass
COPY . /app/
RUN pip install -r /app/requirements.txt
RUN pip install -r /app/depends/perf-agent/requirements.txt

# Fail the build on any syntax error so a broken image never gets published
RUN python -m compileall -q /app/app /app/db /app/cli

EXPOSE 19220

# app.serve wraps uvicorn with the branded banner and quiet logging. The
# database bootstraps itself on startup (db/models.py creates the schema).
ENTRYPOINT ["bash", "-c", "-l", "python -m app.serve --host 0.0.0.0 --workers $PERFVIEW_NUM_WORKERS --port $PERFVIEW_SERVER_PORT >> $PERFVIEW_DATA_ROOT/perfview.log 2>&1"]
