# PerfView CLI

Command-line client for a running PerfView server: create ONNX/trex views,
update them with profiling data, attach files and download view data.

## Installation

From the internal package index (when published):

```bash
# The index is plain HTTP, so pip ignores it unless the host is trusted
pip install perfview --index-url=http://<your-index-host>:1999/simple --trusted-host=<your-index-host>
```

Directly from this repository (no index needed):

```bash
pip install ./cli            # from the repository root
# or, for development (editable):
pip install -e ./cli
```

The CLI requires Python >= 3.8 and `requests`.

## Configuration

Point the CLI at your PerfView server. On first use it asks for the URL and,
once the server answers the connection check, stores it in
`~/.perfview/config.json`; the environment variable always overrides the
stored value:

```bash
export PERFVIEW_SERVER="http://<server_ip>:<port>"
```

## Usage

```bash
# Create an ONNX view (view name defaults to the file name)
perfview onnx model.onnx --name="My Model"

# Create an ONNX view with TensorRT profiling data
perfview onnx model.onnx --layers=layers.json --profile=profile.json --log=build.log

# Two profiles for comparison (suffix 2 = compared profile)
perfview onnx model.onnx --layers=a.json --profile=a_prof.json \
                         --layers2=b.json --profile2=b_prof.json

# Update an existing view (view id from the URL)
perfview update 42 --layers=new_layers.json --profile=new_profile.json

# Attach a file to a view
perfview upload 42 report.xlsx --desc="perf report"

# Create a trex view from an engine layer file
perfview trex layers.json --profile=profile.json --name="My Engine"

# Download a view's data (by id or by folder)
perfview download --view=42 --local=./out --attachment --metadata
perfview download --folder=my_folder --local=./out
```

Run `perfview --help` or `perfview <subcommand> --help` for all options.

## Releasing

```bash
pip install build twine   # once (twine + setuptools + wheel also work)
./release.sh              # builds sdist+wheel; uploads via twine -r localhost
./release.sh --build-only # build only; skip upload
# Credentials come from the [localhost] section in ~/.pypirc.
# Optional: PERFVIEW_TWINE_REPOSITORY=localhost ./release.sh
# Optional: PERFVIEW_INDEX_URL=http://<index-host>:1999 ./release.sh
```

The version is single-sourced from `perfview/__init__.py`.
