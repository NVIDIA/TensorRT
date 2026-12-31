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

"""Agent system-prompt definitions, rendered with Jinja2.

English definition files live under ``agents/``:

* ``roles/*.md``     - one file per agent role; the file stem is the role
  name agents see. Each file starts with a frontmatter block (``---`` ...
  ``---``) holding a JSON fragment, followed by the Jinja2 prompt template
  body. The frontmatter declares (see :data:`ROLE_TIERS`):

  - ``"tier"``: ``entry`` (exactly one role: the agent the user talks to),
    ``workflow`` (runs one kind of task end to end) or ``expert`` (executes
    one delegated piece of a workflow);
  - ``"description"``: one line telling a parent agent what the role does;
  - ``"tools"``: the tool names the role may call;
  - ``"subagents"``: the roles it may create with ``CreateNewSubagent``
    (the tool must be listed exactly when this list is not empty);
    ``["*"]`` means every role except the entry role. They are rendered
    into the template as ``subagent_roles``, grouped by tier.
* ``fragments/*.md`` - shared prompt fragments; each file becomes a template
  variable named after the file stem with ``-`` replaced by ``_``
  (``runtime-environment.md`` -> ``runtime_environment``).
* ``knowledge/<platform_suffix>.md`` - platform knowledge, exposed as
  ``base_knowledge``.

Additional variables available to templates are listed in
:data:`STATIC_TEMPLATE_FILES` plus ``mode_specific_prefix``, ``harness`` and
the lazily rendered ``example_schemas`` (recomputed on every
:meth:`AgentDefinitionManager.get_agent_definition` call so newly written
examples appear in subsequently created agents).

``harness`` identifies which frontend drives the agents and enables
conditional prompt sections (see :data:`SUPPORTED_HARNESSES`):

* ``"web"``      - the built-in web UI (file links served under ``/files``).
* ``"terminal"`` - the built-in terminal frontend (autorun included).
* ``"server"``   - an external agent harness (e.g. Claude Code) driving the
  capability HTTP server; built-in orchestration tools such as
  ``CreateNewSubagent``/``SetTaskToFinish`` do not exist there.
"""

import inspect
import json
import os
import re
from copy import deepcopy

import onnx
from jinja2 import Environment, StrictUndefined

from perf_agent import environment as exec_environment
from perf_agent import repo_path
from perf_agent.examples import Example, examples_to_schema

_FRONTMATTER_PATTERN = re.compile(r"\A---\n(.*?)\n---\n\n+(.*)\Z", re.DOTALL)

#: Frontends that can drive the agents; the value is exposed to prompt
#: templates as the ``harness`` variable for conditional rendering.
SUPPORTED_HARNESSES = ("web", "terminal", "server")

#: Role tiers, from the user-facing entry agent down to delegated experts.
ROLE_TIERS = ("entry", "workflow", "expert")

#: Root folder of the English agent prompt definitions.
AGENTS_ROOT = "agents"

#: Prompt resource subfolders (see the module docstring).
ROLES_SUBFOLDER = "roles"
FRAGMENTS_SUBFOLDER = "fragments"
KNOWLEDGE_SUBFOLDER = "knowledge"

#: Template variable name -> project file whose content is injected verbatim.
STATIC_TEMPLATE_FILES = {
    "layer_norm_pluginv2": "functions/layer_norm.pluginv2",
    "layer_norm_pluginv3": "functions/layer_norm.pluginv3",
    "plugin_v2_template": "functions/plugin_v2_template.cu",
    "plugin_v3_template": "functions/plugin_v3_template.cu",
}

#: Template variable name -> absolute path of a bundled dependency directory.
STATIC_TEMPLATE_PATHS = {
    "cutlass_include_path": "depends/cutlass/include",
    "cutlass_examples_path": "depends/cutlass/examples",
}


def format_runtime_environment(header_lines: list[str], profiling_environment: list[str]) -> str:
    """Format the runtime-environment section appended to system prompts.

    Args:
        header_lines: Session-specific lines (environment name, agent name,
            workspace directory, running mode, ...).
        profiling_environment: "key: value" description lines of the
            profiling target platform.

    Returns:
        The formatted section, starting with a blank line so it can be
        appended directly to a rendered role prompt.
    """
    return "\n".join(
        [
            "",
            "# Current runtime environment",
            *header_lines,
            "",
            "# The TensorRT profiling environment is:",
            *[f"- {env}" for env in profiling_environment],
        ]
    )


def parse_agent_definition(agent_definition: str) -> tuple[dict, str] | None:
    """Split an agent definition file into (metadata, template body).

    The frontmatter is a JSON object body without the surrounding braces,
    e.g. ``"tools": ["ExecutePythonCodeInEnv", ...]``.
    """
    match = _FRONTMATTER_PATTERN.match(agent_definition)
    if match is None:
        return None

    metadata_string, content = match.groups()
    metadata = json.loads(f"{{{metadata_string}}}")
    return metadata, content


class AgentDefinitionManager:
    """Loads, validates and renders the agent system prompts."""

    def __init__(
        self,
        tensorrt_version: str,
        examples_mapping: dict[str, Example],
        mode_specific_prefix: str,
        all_tools: dict,
        platform_suffix: str,
        harness: str,
    ):
        """Build an English prompt manager for one platform/harness combination.

        Args:
            tensorrt_version: TensorRT version string shown to the agent.
            examples_mapping: Known examples, rendered into ``example_schemas``.
            mode_specific_prefix: Prefix for file links in delivery prompts.
            all_tools: Tool registry used to validate role frontmatter names.
            platform_suffix: Knowledge file selector (thor/orin10x/orin8x/x86).
            harness: Driving frontend, one of :data:`SUPPORTED_HARNESSES`;
                exposed to templates for conditional rendering.
        """
        if harness not in SUPPORTED_HARNESSES:
            raise ValueError(f"Unknown harness {harness!r}; expected one of {SUPPORTED_HARNESSES}.")

        self.tensorrt_version = tensorrt_version
        self.all_tools = all_tools
        self.examples_mapping = examples_mapping
        self.platform_suffix = platform_suffix
        self.harness = harness

        # StrictUndefined makes a typo'd/missing placeholder fail loudly at
        # render time instead of silently producing an empty prompt section.
        self._jinja_env = Environment(undefined=StrictUndefined, keep_trailing_newline=True, autoescape=False)
        self.prompts_folder = repo_path(AGENTS_ROOT)
        self._template_context = self._build_template_context(mode_specific_prefix)

        self.agent_definitions: dict[str, dict] = {}
        self._load_agent_definitions()

    def _build_template_context(self, mode_specific_prefix: str) -> dict[str, str]:
        """Collect all static template variables (everything but example_schemas).

        Args:
            mode_specific_prefix: Prefix for file links in delivery prompts.

        Returns:
            The variable name -> value mapping role templates render with.
        """
        context = {
            "mode_specific_prefix": mode_specific_prefix,
            "harness": self.harness,
            # The memory-cleanup prompt sections follow the live settings
            # (PERF_AGENT_EXEC_MEMORY_CLEANUP / PERF_AGENT_EXEC_CLEANUP_SIZE_MB).
            "exec_memory_cleanup": exec_environment.EXEC_MEMORY_CLEANUP_ENABLED,
            "exec_cleanup_size_mb": f"{exec_environment.EXEC_CLEANUP_SIZE_LIMIT_BYTES / 2**20:g}",
            # The delivery script must preprocess models exactly like the
            # environment loaders, so the prompt quotes the real source.
            "onnx_preprocess_source": inspect.getsource(exec_environment.preprocess_onnx_model),
            # The environments import this same onnx; make_model stamps its
            # newest opset when no opset_imports are given.
            "onnx_version": onnx.__version__,
            "onnx_default_opset": onnx.defs.onnx_opset_version(),
        }

        for variable_name, file_path in STATIC_TEMPLATE_FILES.items():
            with open(repo_path(file_path), "r") as f:
                context[variable_name] = f.read()

        for variable_name, dir_path in STATIC_TEMPLATE_PATHS.items():
            context[variable_name] = repo_path(dir_path)

        fragments_folder = os.path.join(self.prompts_folder, FRAGMENTS_SUBFOLDER)
        for file_name in os.listdir(fragments_folder):
            if file_name.endswith(".md"):
                path = os.path.join(fragments_folder, file_name)
                variable_name = file_name.removesuffix(".md").replace("-", "_")
                with open(path, "r") as f:
                    # Fragments are templates too: they render against the
                    # context built so far (harness, mode_specific_prefix and
                    # every static file/path variable), so fragments and role
                    # bodies share one variable universe.
                    context[variable_name] = self._jinja_env.from_string(f.read()).render(**context)

        base_knowledge_file = os.path.join(self.prompts_folder, KNOWLEDGE_SUBFOLDER, f"{self.platform_suffix}.md")
        with open(base_knowledge_file, "r") as f:
            # Knowledge is a template too (memory-cleanup notes are conditional).
            context["base_knowledge"] = self._jinja_env.from_string(f.read()).render(**context)

        return context

    def _load_agent_definitions(self) -> None:
        """Parse and validate every role file under ``roles/``.

        Raises:
            ValueError: On a missing frontmatter, an unknown tier, tool or
                subagent role, not exactly one entry role, or a
                ``CreateNewSubagent`` tool that does not match the role's
                ``subagents`` list.
        """
        roles_folder = os.path.join(self.prompts_folder, ROLES_SUBFOLDER)
        for file_name in sorted(os.listdir(roles_folder)):
            if not file_name.endswith(".md"):
                continue

            path = os.path.join(roles_folder, file_name)
            with open(path, "r") as f:
                parsed = parse_agent_definition(f.read())
            if parsed is None:
                raise ValueError(f"Agent definition {path} has no valid frontmatter block.")

            metadata, content = parsed
            name = file_name.removesuffix(".md")
            if metadata["tier"] not in ROLE_TIERS:
                raise ValueError(f"Role {name}: tier must be one of {ROLE_TIERS}, got {metadata['tier']!r}.")
            if ("CreateNewSubagent" in metadata["tools"]) != bool(metadata["subagents"]):
                raise ValueError(f"Role {name}: list CreateNewSubagent exactly when 'subagents' is not empty.")

            self.agent_definitions[name] = {
                "name": name,
                "tier": metadata["tier"],
                "description": metadata["description"],
                "subagents": list(metadata["subagents"]),
                # Fail fast on unknown tool names in the frontmatter.
                "tools": {tool_name: self.all_tools[tool_name] for tool_name in metadata["tools"]},
                "template": self._jinja_env.from_string(content),
            }

        entry_roles = [name for name, definition in self.agent_definitions.items() if definition["tier"] == "entry"]
        if len(entry_roles) != 1:
            raise ValueError(f"Exactly one role must have tier 'entry'; found {entry_roles}.")
        self.entry_role = entry_roles[0]

        for name, definition in self.agent_definitions.items():
            if "*" in definition["subagents"]:
                if definition["subagents"] != ["*"]:
                    raise ValueError(f"Role {name}: '*' must be the only entry of 'subagents'.")
                # Tier order first, so the rendered list reads entry->expert.
                definition["subagents"] = sorted(
                    (role for role in self.agent_definitions if role != self.entry_role),
                    key=lambda role: (ROLE_TIERS.index(self.agent_definitions[role]["tier"]), role),
                )
            unknown = [role for role in definition["subagents"] if role not in self.agent_definitions]
            if unknown:
                raise ValueError(f"Role {name} lists unknown subagent roles: {unknown}.")
            if "parameters" in definition["tools"].get("CreateNewSubagent", {}):
                definition["tools"]["CreateNewSubagent"] = self._create_subagent_tool(definition)

    def _create_subagent_tool(self, definition: dict) -> dict:
        """Specialize the ``CreateNewSubagent`` tool to the roles one role may create.

        Args:
            definition: The parent role's parsed definition.

        Returns:
            A copy of the registry entry whose ``role`` parameter is an enum
            of the allowed roles, each described in the parameter text.
        """
        registry_entry = self.all_tools["CreateNewSubagent"]
        # Only the schema is per-role; the bound execution function is shared.
        tool = {**registry_entry, "parameters": deepcopy(registry_entry["parameters"])}
        role_parameter = tool["parameters"]["properties"]["role"]
        role_parameter["enum"] = list(definition["subagents"])
        role_parameter["description"] += " " + "; ".join(
            f"{role}: {self.agent_definitions[role]['description']}" for role in definition["subagents"]
        )
        return tool

    def _subagent_roles_text(self, definition: dict) -> str:
        """Render the roles a role may create as a markdown list grouped by tier.

        Args:
            definition: The parent role's parsed definition.

        Returns:
            One ``- `role` (tier): description`` line per allowed subagent role.
        """
        return "\n".join(
            f"- `{role}` ({self.agent_definitions[role]['tier']}): {self.agent_definitions[role]['description']}"
            for role in definition["subagents"]
        )

    def get_agent_definition(self, name: str) -> dict:
        """Render an agent definition with the current example database.

        Args:
            name: Role name.

        Returns:
            The definition dict (``name``, ``tier``, ``description``,
            ``subagents``, ``tools``) with the rendered ``content``.
        """
        definition = self.agent_definitions[name]
        definition["content"] = definition["template"].render(
            **self._template_context,
            example_schemas=examples_to_schema(self.examples_mapping),
            subagent_roles=self._subagent_roles_text(definition),
        )
        return definition
