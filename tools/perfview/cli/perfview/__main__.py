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

import argparse
import os
import textwrap

import perfview.cli as cli
from perfview import __version__, console

#: One-line description of each subcommand, shown in the banner and --help.
ACTIONS = {
    "onnx": "create an ONNX analysis view from a model and its profiling files",
    "update": "update an existing view's model / profiling files",
    "upload": "attach a file to an existing view",
    "trex": "create a TensorRT engine (trex) view from a layer-info json",
    "download": "download the files of one view or a whole folder",
}


#: How a file argument may be given (shared trailer of every file option).
FILE_SOURCES = "a local path, an http(s) URL, or 'local:<path on the server>'"


def _add_profile_arguments(parser, profile_name_default=None):
    """Arguments describing the two profiles of an onnx view (suffix 2 = compared).

    Adds --layers/--profile/--log/--profile-name options
    for the main profile ("Profile A") and their "2"-suffixed counterparts
    for the compared profile ("Profile B"), each with full help text.

    Args:
        parser: argparse (sub)parser to add the options to.
        profile_name_default: Default for --profile-name; when set, the
            compared profile's --profile-name2 defaults to "Profile B".
    """
    for suffix, default, side in (("", profile_name_default, "profile A (the main profile)"),
                                  ("2", "Profile B" if profile_name_default else None, "profile B (the compared profile)")):
        group = parser.add_argument_group(
            f"{side}",
            "Give EITHER the two pre-generated JSON files (--layers%s + --profile%s, "
            "authoritative) OR a build log to derive them from (--log%s). "
            "Every file accepts %s." % (suffix, suffix, suffix, FILE_SOURCES))
        group.add_argument(f"--layers{suffix}", type=str, metavar="FILE",
                           help=f"trtexec layer-information JSON (--exportLayerInfo) of {side}")
        group.add_argument(f"--profile{suffix}", type=str, metavar="FILE",
                           help=f"trtexec per-layer profile JSON (--exportProfile) of {side}")
        group.add_argument(f"--log{suffix}", type=str, metavar="FILE",
                           help="trtexec build log to derive the two JSON files from (fallback)")
        group.add_argument(f"--profile-name{suffix}", type=str, default=default, metavar="NAME",
                           help=f"display name of the profile{' (default: %(default)s)' if default else ''}")


def _profile_from_args(args, suffix=""):
    """Build the profile dict expected by perfview.cli from the parsed suffixed arguments.

    Args:
        args: Parsed argparse namespace.
        suffix: "" for the main profile or "2" for the compared profile.

    Returns:
        Dict with keys layerinfo_file, profile_file, build_log_file and
        name, taken from the correspondingly suffixed arguments (values may
        be None).
    """
    return {
        "layerinfo_file": getattr(args, f"layers{suffix}"),
        "profile_file": getattr(args, f"profile{suffix}"),
        "build_log_file": getattr(args, f"log{suffix}"),
        "name": getattr(args, f"profile_name{suffix}"),
    }


def main():
    """CLI entry: dispatch the onnx/update/upload/trex/download subcommands to perfview.cli.

    Parses sys.argv, validates the arguments, resolves and preflights the
    target server, fills in default view names from input file basenames,
    calls the matching perfview.cli function and prints the result. Exits
    with code 1 (after printing help) when no subcommand is given, with
    code 1 when "download" is given neither --view nor --folder or some of
    the requested files fail to download, and with code 2 on server
    configuration/connectivity problems (see perfview.cli).
    """
    formatter = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(
        prog="perfview",
        formatter_class=formatter,
        description="Command-line client for a running PerfView server: create and\n"
                    "update analysis views, attach files, and download a view's data.",
        epilog=textwrap.dedent("""\
            server:
              The target server comes from the PERFVIEW_SERVER environment variable
              when set, otherwise from ~/.perfview/config.json (filled in by a
              one-time prompt on first use). Every run starts with a preflight that
              verifies the address is reachable and really is a PerfView server.

            examples:
              perfview onnx model.onnx --layers layers.json --profile profile.json
              perfview onnx model.onnx --log build.log --name "resnet50 fp16"
              perfview onnx model.onnx --layers a.json --profile a_prof.json \\
                       --layers2 b.json --profile2 b_prof.json     # A/B comparison
              perfview update 42 --profile new_profile.json
              perfview upload 42 ./notes.pdf --desc "tuning notes"
              perfview trex engine_layers.json --profile engine_profile.json
              perfview download --view 42 --local ./out --metadata

            Run 'perfview <command> --help' for the full options of one command."""),
    )
    parser.add_argument("--version", action="version", version=f"perfview {__version__}")
    subparser = parser.add_subparsers(dest="type", metavar="command",
                                      title="commands")

    create_onnx_view = subparser.add_parser(
        "onnx", help=ACTIONS["onnx"], formatter_class=formatter,
        description="Create an ONNX analysis view: uploads the model (plus the profiling\n"
                    "files of up to two profiles for an A/B comparison) and builds the view.",
        epilog=textwrap.dedent("""\
            examples:
              perfview onnx model.onnx
              perfview onnx model.onnx --layers layers.json --profile profile.json
              perfview onnx model.onnx --log build.log --folder release-2026-08
              perfview onnx model.onnx --layers a.json --profile a.json \\
                       --layers2 b.json --profile2 b.json --profile-name2 'TRT 10.16'"""))
    create_onnx_view.add_argument("onnx", type=str, metavar="onnx_model",
                                  help=f"the ONNX model to analyze: {FILE_SOURCES}")
    _add_profile_arguments(create_onnx_view, profile_name_default="Profile A")
    create_onnx_view.add_argument("--name", type=str, metavar="NAME",
                                  help="view name (default: the model's file name)")
    create_onnx_view.add_argument("--folder", type=str, default="default", metavar="FOLDER",
                                  help="virtual folder the view is filed under (default: %(default)s)")
    create_onnx_view.add_argument("--desc", type=str, default="no description", metavar="TEXT",
                                  help="view description shown in the views list")
    create_onnx_view.add_argument("--files", type=str, nargs="+", default=[], metavar="FILE",
                                  help=f"extra files attached to the view; each accepts {FILE_SOURCES}")

    update_onnx_view_parser = subparser.add_parser(
        "update", help=ACTIONS["update"], formatter_class=formatter,
        description="Update an existing view: any provided file replaces the stored one\n"
                    "and the view is rebuilt. Omitted options keep their current values.",
        epilog="example:\n  perfview update 42 --profile new_profile.json --desc \"rerun with cudaGraph\"")
    update_onnx_view_parser.add_argument("view_id", type=int,
                                         help="id of the view to update (the number in its /view/<id> URL)")
    update_onnx_view_parser.add_argument("--onnx", type=str, metavar="FILE",
                                         help=f"replacement ONNX model: {FILE_SOURCES}")
    _add_profile_arguments(update_onnx_view_parser)
    update_onnx_view_parser.add_argument("--name", type=str, metavar="NAME", help="new view name")
    update_onnx_view_parser.add_argument("--folder", type=str, metavar="FOLDER", help="new virtual folder")
    update_onnx_view_parser.add_argument("--desc", type=str, metavar="TEXT", help="new view description")
    update_onnx_view_parser.add_argument("--files", type=str, nargs="+", default=[], metavar="FILE",
                                         help=f"extra files attached to the view; each accepts {FILE_SOURCES}")

    upload_file_parser = subparser.add_parser(
        "upload", help=ACTIONS["upload"], formatter_class=formatter,
        description="Upload one file and attach it to an existing view (it appears in the\n"
                    "view's Attachments list).",
        epilog="example:\n  perfview upload 42 ./tuning_notes.pdf --desc \"nsys findings\"")
    upload_file_parser.add_argument("view_id", type=int,
                                    help="id of the view to attach the file to")
    upload_file_parser.add_argument("file", type=str,
                                    help=f"the file to upload: {FILE_SOURCES}")
    upload_file_parser.add_argument("--name", type=str, metavar="NAME",
                                    help="server-side file name (default: the local file name)")
    upload_file_parser.add_argument("--folder", type=str, metavar="FOLDER",
                                    help="virtual folder the file is stored under")
    upload_file_parser.add_argument("--desc", type=str, metavar="TEXT", help="file description")

    create_trex_view = subparser.add_parser(
        "trex", help=ACTIONS["trex"], formatter_class=formatter,
        description="Create a TensorRT engine (trex) view from an engine layer-information\n"
                    "JSON, optionally with its profiling JSON.",
        epilog="example:\n  perfview trex engine_layers.json --profile engine_profile.json")
    create_trex_view.add_argument("layers", type=str,
                                  help=f"engine layer-information JSON (trtexec --exportLayerInfo): {FILE_SOURCES}")
    create_trex_view.add_argument("--profile", type=str, metavar="FILE",
                                  help=f"engine profiling JSON (trtexec --exportProfile): {FILE_SOURCES}")
    create_trex_view.add_argument("--name", type=str, metavar="NAME",
                                  help="view name (default: the layers file's name)")
    create_trex_view.add_argument("--folder", type=str, default="default", metavar="FOLDER",
                                  help="virtual folder the view is filed under (default: %(default)s)")
    create_trex_view.add_argument("--desc", type=str, default="no description", metavar="TEXT",
                                  help="view description shown in the views list")

    download = subparser.add_parser(
        "download", help=ACTIONS["download"], formatter_class=formatter,
        description="Download the model and profiling files of one view (--view) or of every\n"
                    "onnx view in a virtual folder (--folder) into a local directory.",
        epilog="examples:\n"
               "  perfview download --view 42 --local ./out\n"
               "  perfview download --folder release-2026-08 --metadata --attachment")
    download.add_argument("--view", type=int, metavar="ID",
                          help="download this single view")
    download.add_argument("--folder", type=str, metavar="FOLDER",
                          help="download every onnx view in this virtual folder")
    download.add_argument("--local", type=str, default=".", metavar="DIR",
                          help="local destination directory (default: current directory)")
    download.add_argument("--attachment", action="store_true",
                          help="also download the views' attachments")
    download.add_argument("--metadata", action="store_true",
                          help="also write each view's metadata as <id>_metadata.json")
    args = parser.parse_args()

    if args.type not in ACTIONS:
        parser.print_help()
        exit(1)

    # Pure argument validation must run before the first-use server prompt
    # and the network preflight - bad flags need no server.
    if args.type == "download" and args.view is None and args.folder is None:
        console.error("Pass --view <id> or --folder <name> to choose what to download.")
        exit(1)

    cli.require_server()
    console.banner(__version__, ACTIONS[args.type], cli.SERVER_URL,
                   source=None if cli.SERVER_SOURCE == "unset" else cli.SERVER_SOURCE)
    cli.preflight_server()

    if args.type == "onnx" and args.name is None:
        args.name = os.path.basename(args.onnx)
    elif args.type == "trex" and args.name is None:
        args.name = os.path.basename(args.layers)
    elif args.type == "upload" and args.name is None:
        args.name = os.path.basename(args.file)

    if args.type == "trex":
        url = cli.create_trex(
            args.name,
            args.layers, args.profile, args.folder, args.desc
        )
        console.result("View created", url)
    elif args.type == "onnx":
        url = cli.create_view(
            args.name,
            args.onnx,
            _profile_from_args(args),
            _profile_from_args(args, "2"),
            args.folder, args.desc, args.files
        )
        console.result("View created", url)
    elif args.type == "upload":
        url = cli.upload_file_to_view(
            args.view_id,
            args.file,
            args.name,
            args.folder,
            args.desc
        )
        console.result("File attached", url)
    elif args.type == "download":
        failed = cli.download_views(args.view, args.folder, args.attachment, args.metadata, args.local)
        if failed:
            console.error(f"{failed} file(s) failed to download - see the messages above.")
            exit(1)
        console.result("Download finished", os.path.abspath(args.local))
    elif args.type == "update":
        url = cli.update_view(
            args.name,
            args.onnx,
            args.view_id,
            _profile_from_args(args),
            _profile_from_args(args, "2"),
            args.folder, args.desc, args.files
        )
        console.warn("Clear the browser cache if the updated data does not show up.")
        console.result("View updated", url)


if __name__ == "__main__":
    main()
