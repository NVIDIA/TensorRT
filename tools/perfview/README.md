# PerfView - ONNX Model Performance Analysis and Visualization Tool

PerfView is a tool that visualizes ONNX models, TensorRT engines, and kernel metrics within a centralized webpage. By cross-referencing ONNX layers with TensorRT layer-wise details and kernel metrics, PerfView can accelerate TensorRT performance debugging and optimization.

![](static/perfview-snapshot.jpg)


# Features

### Analysis & Visualization

- **Interactive model graph**: Pan/zoom through graphs with thousands of nodes, search by name/type/metadata, box-select subgraphs, and export any selection as a standalone ONNX model or generated Python construction code
- **ONNX & TRT Association**: Visualize the correlation between ONNX model layers and TensorRT profiles with interactive mapping — hot layers, precisions and kernel choices at a glance
- **Profiles Comparison**: Compare profiling results across different TensorRT versions / model changes layer by layer, with a kernel match report for regressions
- **TensorRT engine exploration**: Trex views render engine layer graphs directly from `layers.json` exports
- **Subgraph Debugging**: Edit, debug, profile, and optimize specific subgraphs using an interactive online code editor (Monaco), with the remote trtexec pipeline one click away
- **Light & dark themes**: The whole viewer — including Monaco and charts — follows one theme switch



### AI Agents

- **Chat Agent**: An LLM assistant embedded in the viewer. It drives the page through 15 tools plus loadable skills: fuzzy node search and selection, custom graph statistics via in-page JavaScript, python analysis against the model file on the server, live ECharts drawn straight into the chat, KaTeX formulas, profiling runs on saved platforms, subgraph extraction, downloadable artifacts, and `pv://` deep links that jump the graph to whatever the answer mentions. Node selections attach to messages as chips.
- **Perf Agent**: An autonomous optimization agent ([perf-agent](depends/perf-agent)) launched onto a real board over SSH from one dialog. The agent is self-contained — copy `depends/perf-agent` anywhere and it runs standalone without PerfView. PerfView uploads the agent, model and configuration, streams the console into the session history, detects the agent web UI URL, and injects `PERFVIEW_SERVER` / `PERFVIEW_VIEW_ID` / `PERFVIEW_REFERENCE_URL` so every experiment the agent runs is published back as comparable PerfView views — with a deep link back to the exact node selection that launched it.



### Collaboration & Operations

- **Information Sharing**: Share model analysis views and profiling results across teams using a unified URL (the selection is encoded in the URL hash)
- **Comments / Issues**: File issues anchored to specific nodes and share them
- **Remote-board profiling**: Run the trtexec pipeline on remote devices over SSH straight from the view and pull the results back automatically
- **Drag & drop creation**: Drop an `.onnx` (or trex `layers.json`) onto any view page to create a new view from it
- **CLI Tool**: Command-line interface for batch operations (create/compare/upload/download views)



## Server Environment Setup



### Prerequisites

- Python 3.11+ (required by the pinned pandas 3 / NumPy 2.4 dependencies)
- Node.js 22 (fnm install 22)
- SQLite3 or MySQL database
- GraphViz (for graph visualization)



### Get the code

```bash
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/tools/perfview
```

Optional — high-performance kernel libraries for the Perf Agent: the agent
can develop and optimize CUDA kernels (GEMM, attention, ...) as TensorRT
plugins. To let it build on top of CUTLASS / FlashInfer, clone them manually
into the agent's `depends/` directory (they are not shipped with this
repository):

```bash
git clone https://github.com/NVIDIA/cutlass.git depends/perf-agent/depends/cutlass
git clone https://github.com/flashinfer-ai/flashinfer.git depends/perf-agent/depends/flashinfer
```



### Option 1: Docker Setup

1. **Build the Docker image:**

```bash
docker build -t perfview .
```

2. **Run the container:**

```bash
docker run -itd \
  -p 19220:19220 \
  -e PERFVIEW_DATABASE=sqlite \
  -v /path/to/your/data:/data \
  -v /path/to/your/reference:/reference \
  -v /dev/shm:/dev/shm \
  --workdir=/app \
  -e PERFVIEW_SERVER_PORT=19220 \
  --name perfview \
  perfview
```



### Option 2: Local Setup

1. **Install Python dependencies:**

```bash
pip install -r requirements.txt
```

2. **Install Node.js (using fnm):**

```bash
sudo apt install unzip curl ssh sshpass -y
curl -o- https://fnm.vercel.app/install | bash
source ~/.bashrc
fnm install 22
```

3. **Install GraphViz:**

```bash
sudo apt update && sudo apt install -y graphviz
```

4. **Configure environment variables:**

```bash
export PERFVIEW_DATA_ROOT=/path/to/your/data
export PERFVIEW_REFERENCE_DATA_ROOT=/path/to/your/reference
```



## Quick Start



### 1. Start the Server

```bash
# Development mode
bash scripts/dev.sh

# Production mode (MySQL; reads scripts/server.env for credentials)
bash scripts/start.sh

# Or directly, with full control
PYTHONPATH=.:depends python -m app.serve --host 0.0.0.0 --port 19220 --workers 8
```



### 2. Client Access via Web Browser

Open your browser and navigate to:

- `http://server_ip:19220` (Docker setup), `http://server_ip:18899` (dev.sh) or `http://server_ip:8891` (start.sh)

### Deployment boundary

PerfView is a trusted engineering workspace. Its APIs have no built-in
authentication or per-user authorization, and the editor, Chat Agent Python
tool and profiling scripts execute code with the server account's privileges.
Use a dedicated account or container and restrict access to trusted users
through a private network or an authenticated reverse proxy. Sharing a view
URL grants access to the same service capabilities; it is not a read-only share.

All server workers using one database must share `PERFVIEW_DATA_ROOT`,
including its artifacts and worker lifetime lock. The task queue is local to
each worker and does not provide durable job recovery across crashes.



## Usage



### Web Interface

1. **Home Page**: Navigate to `http://server_ip:port` to show the home page of PerfView
2. **Create Views**: Navigate to `http://server_ip:port/create` to upload ONNX models and create performance views
3. **View Management**: Access `http://server_ip:port/views` to manage all your created views



### AI Agents



#### Chat Agent (in the viewer)

Open any view and click the chat icon in the bottom-left dock. The first
click asks for your LLM endpoint (an OpenAI-compatible `base_url`, model
name and API key) — the configuration is stored in the browser's
localStorage only and never on the server. From there you can ask it to
find nodes, compute statistics, chart latencies, run python against the
model, launch profiling runs on your saved platforms, or extract and
download subgraphs; right-click any node to attach the current selection
to your next message.

#### Perf Agent (on a board)

Click the magic-wand icon in the bottom-left dock, then **New Session**.
Fill in the board's SSH credentials, a workspace folder, the LLM settings
and the agent configuration; PerfView uploads `depends/perf-agent`,
the selected subgraph (or whole model) and your startup script to the
board and runs it. The session page streams the console, shows a history
log, and exposes the agent's own web UI once it starts. The agent calls
back into this PerfView server (`PERFVIEW_SERVER`) to publish every
profiling experiment as a view, and its web UI links back to the exact
node selection the session was launched from (`PERFVIEW_REFERENCE_URL`).

The Perf Agent also runs **standalone, without PerfView**: copy the
`depends/perf-agent` directory to any machine, `pip install -r
requirements.txt` inside it, and start it with `python main.py
--mode web` and tell it in the conversation what to optimize (see
[depends/perf-agent/README.md](depends/perf-agent/README.md)). Without
`PERFVIEW_SERVER` in the environment it simply skips publishing views —
optimization, profiling and its web UI all work on their own.

### CLI Usage

The CLI tool provides programmatic access to PerfView functionality:

#### Install the CLI and point it at your server

```bash
cd tools/perfview
pip install ./cli  # install perfview cli from the cli folder

export PERFVIEW_SERVER="http://server_ip:port"
```

See [cli/README.md](cli/README.md) for full installation and usage instructions.

#### Create ONNX Model View

```bash
perfview onnx model.onnx --name="My Model"
```



#### Create ONNX Model View with TensorRT profiles

```bash
perfview onnx model.onnx --layers=layers.json --profile=profile.json --name="My Model"
```



#### Compare Two Profiles

```bash
perfview onnx model.onnx \
  --layers=layers1.json --profile=profile1.json --profile-name=TRT10.13 \
  --layers2=layers2.json --profile2=profile2.json --profile-name2=TRT8.6 \
  --name="Comparison View"
```



#### Create TensorRT Engine Trex View

```bash
perfview trex layers.json --profile=profile.json --name="My Engine"
```



#### Upload File to Existing View

```bash
perfview upload 123 newfile.json --name="additional_newfile.json" --desc="Additional Data"
```



#### Download View Data

```bash
# Download files using a specific view ID.
perfview download --view=123

# Download files using a specific folder path.
perfview download --folder=remote_virtual_folder
```



## Configuration



### Environment Variables

#### Common (any database)

| Variable                              | Description                                                                 | Default                |
| ------------------------------------- | --------------------------------------------------------------------------- | ---------------------- |
| `PERFVIEW_DATABASE`                   | Database backend: `sqlite` or `mysql`                                       | `sqlite` (Docker: `mysql`) |
| `PERFVIEW_DATA_ROOT`                  | Data storage directory                                                      | `./datas`              |
| `PERFVIEW_REFERENCE_DATA_ROOT`        | Reference data directory                                                    | `./datas/reference`    |
| `PERFVIEW_LAYOUT_MAX_MEMORY_MB`       | Node.js heap limit (MB) for the graph-layout subprocess                     | `40960`                |
| `PERFVIEW_WORKER_HEALTHCHECK_TIMEOUT` | Seconds a worker may miss health pings before it is killed and restarted    | `60`                   |
| `PERFVIEW_VERBOSE`                    | Set to `1` to print configuration details at startup                        | -                      |
| `PERFVIEW_DEBUG`                      | Set to `1` to run remote commands without a forced pty (`ssh -tt`); Stop then only kills the local ssh | -      |
| `PERFVIEW_SERVER_PORT`                | Server port (Docker image entrypoint only)                                  | `19220`                |
| `PERFVIEW_NUM_WORKERS`                | Number of server workers (Docker image entrypoint only)                     | `16`                   |

#### SQLite (`PERFVIEW_DATABASE=sqlite`)

| Variable                 | Description          | Default                            |
| ------------------------ | -------------------- | ---------------------------------- |
| `PERFVIEW_DATABASE_FILE` | SQLite database file | `$PERFVIEW_DATA_ROOT/perfview.db`  |

#### MySQL (`PERFVIEW_DATABASE=mysql`)

| Variable               | Description                      | Default             |
| ---------------------- | -------------------------------- | ------------------- |
| `PERFVIEW_DB_HOST`     | Database host                    | `127.0.0.1`         |
| `PERFVIEW_DB_PORT`     | Database port                    | `3306`              |
| `PERFVIEW_DB_NAME`     | Database name                    | `trt_perf_view_dev` |
| `PERFVIEW_DB_USER`     | Database user                    | `root`              |
| `PERFVIEW_DB_PASSWORD` | Database password (**required**) | -                   |
| `PERFVIEW_DB_CHARSET`  | Connection charset               | `utf8mb3`           |




### Database Configuration

PerfView supports both SQLite and MySQL:

- **SQLite**: Default option, no additional setup required
- **MySQL**: Set environment variables or the ignored `scripts/server.env`;
  `scripts/start.sh` selects MySQL. The Docker image also defaults to MySQL,
  so pass `PERFVIEW_DATABASE=sqlite` for the standalone Docker example above.



## Development



### Project Structure

```
├── app/                            # FastAPI backend
│   ├── main.py                     #   application wiring: routers, lifespan, static mounts
│   ├── serve.py                    #   server launcher CLI (startup banner + uvicorn workers)
│   ├── api_models.py               #   pydantic request models
│   ├── layout.js                   #   node.js entry of the graph-layout subprocess (dagre)
│   ├── core/                       #   infrastructure primitives
│   │   ├── config.py               #     environment variables, storage roots
│   │   ├── common.py               #     response envelope helpers, ApiError
│   │   ├── fileio.py               #     locked file access, hashing, downloads
│   │   ├── memory.py               #     return freed heap memory to the OS
│   │   └── remote_executor.py      #     ssh/scp and local process execution
│   ├── routers/                    #   REST endpoints under /api + flat page routes
│   │   ├── files.py                #     uploads, imports, downloads, build-log parsing
│   │   ├── views.py                #     view lifecycle, listing, reports, /view/{id}
│   │   ├── profiling.py            #     subgraph editing, remote profiling pipelines
│   │   ├── agent.py                #     perf-agent tasks on remote boards
│   │   ├── chat.py                 #     chat-agent conversations, run-python tool
│   │   ├── issues.py               #     issues (comments) attached to views
│   │   └── pages.py                #     /, /views, /create, /help
│   ├── services/                   #   domain logic
│   │   ├── storage.py              #     database-backed file storage
│   │   ├── views.py                #     building / updating views
│   │   ├── graph_layout.py         #     ONNX graph layout (drives layout.js)
│   │   ├── node_tree.py            #     hierarchical node tree from node names
│   │   ├── model_io.py             #     memory-conscious ONNX loading
│   │   ├── kernel_match.py         #     kernel matching between two engine profiles
│   │   ├── health_check.py         #     model/profile issue detection
│   │   ├── subgraph_extract.py     #     subgraph extraction by node ids
│   │   ├── subgraph_export.py      #     per-layer subgraph export
│   │   ├── profiling_pipeline.py   #     remote profiling pipeline (annotated shell script)
│   │   ├── pipeline_runner.py      #     background runner for pipelines and agent tasks
│   │   ├── perf_agent.py           #     perf-agent launcher
│   │   ├── code_compiler.py        #     subgraph DSL -> ONNX compiler
│   │   └── trex_svg.py             #     TensorRT engine plan -> SVG (graphviz)
│   └── parsers/
│       └── trt_build_log.py        #     trtexec build/profile log converter
├── db/                             # persistence layer (SQLite / MySQL)
│   ├── models.py                   #   SQLAlchemy models, engine, self-bootstrapping schema
│   ├── dao.py                      #   query helpers
│   ├── schemas.py                  #   pydantic row schemas
│   └── session.py                  #   FastAPI session dependency
├── static/                         # web frontend (first-party code unless noted)
│   ├── index.html                  #   home page
│   ├── views.html / views.js       #   views list
│   ├── create_view.html / .js      #   create / fork a view
│   ├── help.html                   #   help page
│   ├── onnx.html / onnx.js         #   the graph viewer page (/view/{id})
│   ├── trex.html                   #   TensorRT engine (trex) viewer
│   ├── theme.css                   #   shared design tokens and dialog classes
│   ├── onnx-metadata.json          #   ONNX operator metadata (third-party, from Netron)
│   ├── metadata.json               #   ONNX operator metadata (third-party, from Netron)
│   ├── icons/                      #   IcoMoon Free icon font subset (third-party)
│   ├── onnx/                       #   viewer modules
│   │   ├── render.js               #     graph rendering, selection, box select
│   │   ├── viewer_ui.js            #     Vue UI layer: dialogs, tables, panels
│   │   ├── graph_model.js          #     in-memory ONNX graph (QDQ fusion, topo sort)
│   │   ├── birdeye.js              #     bird's-eye minimap
│   │   ├── highlight.js            #     Python syntax highlighting
│   │   ├── sanitize.js             #     HTML sanitizing (DOMPurify)
│   │   ├── constants.js            #     shared constants
│   │   ├── dsl_reference.md        #     subgraph DSL reference (served as data)
│   │   ├── agent_config_reference.md #   perf-agent config reference (served as data)
│   │   └── panels/                 #     floating panels: ui_core, window_manager,
│   │                               #     subgraph_editor, profile_tables, info_panels,
│   │                               #     issues, chat_agent, perf_agent
│   ├── chat/                       #   chat agent system prompt, optimization knowledge
│   │   └── skills/                 #     and skills (served as data)
│   └── depends/                    #   bundled third-party libs (vue, element-ui, echarts,
│                                   #   monaco, katex, marked, dompurify, dagre, spark-md5)
├── cli/                            # command-line client package (pip install ./cli)
├── depends/
│   ├── trex/                       #   NVIDIA TensorRT engine explorer (Apache-2.0)
│   └── perf-agent/                 #   self-contained perf optimization agent uploaded to
│                                   #   boards (agents, functions, configs, examples, web UI)
├── scripts/
│   ├── dev.sh                      #   local development server (SQLite)
│   ├── start.sh / stop.sh          #   production server (MySQL; secrets in server.env)
│   └── profiling_example.sh        #   example annotated profiling pipeline script
├── Dockerfile
├── CONTRIBUTING.md
├── LICENSE                         # Apache-2.0
└── THIRD-PARTY-NOTICES.md          # bundled components' license texts
```



## Third-Party Open-Source Components

PerfView bundles the following open-source libraries and assets under
`static/depends/` (and the perf agent's web UI under
`depends/perf-agent/static/depends/`). They keep their own licenses; the
Apache-2.0 license applies to first-party code only. Full license texts:
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

The CLI and standalone Perf Agent carry their own license copies. Keep the
Agent's `LICENSE` and `THIRD-PARTY-NOTICES.md` when copying it to another
machine; PerfView includes these files in board uploads.


| Component                                     | Files                                                                                                                             | Project                                                                                                                                                                    |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vue 2                                         | `static/depends/vue.js`                                                                                                           | [https://github.com/vuejs/vue](https://github.com/vuejs/vue)                                                                                                               |
| Element UI                                    | `static/depends/element-ui.js`, `static/depends/element-ui.css`, `static/depends/element-icons.woff`                              | [https://github.com/ElemeFE/element](https://github.com/ElemeFE/element)                                                                                                   |
| Apache ECharts                                | `static/depends/echarts.min.js`                                                                                                   | [https://github.com/apache/echarts](https://github.com/apache/echarts)                                                                                                     |
| Monaco Editor                                 | `static/depends/monaco/`                                                                                                          | [https://github.com/microsoft/monaco-editor](https://github.com/microsoft/monaco-editor)                                                                                   |
| KaTeX                                         | `static/depends/katex/`                                                                                                           | [https://github.com/KaTeX/KaTeX](https://github.com/KaTeX/KaTeX)                                                                                                           |
| Marked                                        | `static/depends/marked.min.js`                                                                                                    | [https://github.com/markedjs/marked](https://github.com/markedjs/marked)                                                                                                   |
| Dagre / graphlib (via Netron's layout bundle) | `static/depends/graph.js`                                                                                                         | [https://github.com/dagrejs/dagre](https://github.com/dagrejs/dagre) · [https://github.com/lutzroeder/netron](https://github.com/lutzroeder/netron)                        |
| ONNX operator metadata (from Netron)          | `static/onnx-metadata.json`, `static/metadata.json`                                                                               | [https://github.com/lutzroeder/netron](https://github.com/lutzroeder/netron) · [https://github.com/onnx/onnx](https://github.com/onnx/onnx)                                |
| SparkMD5                                      | `static/depends/spark-md5.js`                                                                                                     | [https://github.com/satazor/js-spark-md5](https://github.com/satazor/js-spark-md5)                                                                                         |
| TensorRT Engine Explorer (trex)               | `depends/trex/`                                                                                                                   | [https://github.com/NVIDIA/TensorRT/tree/main/tools/experimental/trt-engine-explorer](https://github.com/NVIDIA/TensorRT/tree/main/tools/experimental/trt-engine-explorer) |
| Vue 3                                         | `depends/perf-agent/static/depends/js/vue.global.prod.js`                                                                         | [https://github.com/vuejs/core](https://github.com/vuejs/core)                                                                                                             |
| PrismJS                                       | `depends/perf-agent/static/depends/js/prism.min.js`, `prism-python.min.js`, `depends/perf-agent/static/depends/css/prism.min.css` | [https://github.com/PrismJS/prism](https://github.com/PrismJS/prism)                                                                                                       |
| DOMPurify                                     | `static/depends/purify.min.js`, `depends/perf-agent/static/depends/js/purify.min.js`                                               | [https://github.com/cure53/DOMPurify](https://github.com/cure53/DOMPurify)                                                                                                 |
| Marked                                        | `depends/perf-agent/static/depends/js/marked.min.js`                                                                              | [https://github.com/markedjs/marked](https://github.com/markedjs/marked)                                                                                                   |
| IcoMoon Free icon subset                      | `static/icons/`                                                                                                                    | [https://github.com/Keyamoon/IcoMoon-Free](https://github.com/Keyamoon/IcoMoon-Free)                                                                                       |




## License

This project is maintained by NVIDIA and licensed under the Apache License 2.0.
First-party code carries the `SPDX-License-Identifier: Apache-2.0` header; see the
[LICENSE](LICENSE) file for the full text. Bundled third-party components
(table above) remain under their own licenses — see
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md)
(commits must carry a DCO sign-off).
