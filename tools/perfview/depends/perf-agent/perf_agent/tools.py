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

"""Tool registry exposed to the agents.

Each entry maps a tool name to its JSON-schema parameters (sent to the LLM)
and the async ``execution_function`` implementing it. Execution functions are
called as ``fn(**arguments, host_agent=agent)`` by the chat loop in
:mod:`perf_agent.agent`.
"""

from perf_agent.environment import AgentEnvironment


def build_tool_registry(session) -> dict:
    """Build the full tool registry bound to an OptimizationSession.

    Args:
        session: The :class:`~perf_agent.session.OptimizationSession` whose
            methods implement the session-scoped tools.

    Returns:
        Mapping of tool name -> ``{"execution_function", "description",
        "parameters"}``. Agent definitions select their subset by name.
    """
    return {
        "ExecutePythonCodeInEnv": {
            "execution_function": AgentEnvironment.execute,
            "description": (
                "Execute python in the specific environment. The local and global variables will be "
                "preserved in the environment. All changes will be inplace. Return the result of the "
                "code execution. The result will be truncated to 3000 characters if it is too long."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "What environment you want to run in."},
                    "code": {"type": "string", "description": "Python code to executed."},
                },
                "required": ["name", "code"],
            },
        },
        "CreateNewSubagent": {
            "execution_function": session.CreateNewSubagent,
            "description": (
                "Create a new subagent with one of the roles you may delegate to. Return the name of the new "
                "subagent; give it work and ask it questions with CallSubAgent, as many times as needed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "base_env_name": {"type": "string", "description": "The environment the subagent starts working in."},
                    # Each role's definition narrows this to an enum of the
                    # roles it may create (see AgentDefinitionManager).
                    "role": {"type": "string", "description": "The role of the new subagent."},
                },
                "required": ["base_env_name", "role"],
            },
        },
        "CallSubAgent": {
            "execution_function": session.CallSubAgent,
            "description": "Call a subagent to execute some specific task or just ask questions to the subagent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "agent_name": {"type": "string", "description": "The name of the subagent to execute the specific task."},
                    "action": {
                        "type": "string",
                        "description": (
                            "The description of the specific task to execute by the subagent. "
                            "Or the question to ask the subagent."
                        ),
                    },
                },
                "required": ["agent_name", "action"],
            },
        },
        "CloneEnvironment": {
            "execution_function": session.CloneEnvironment,
            "description": (
                "Clone the specific environment. If you wanna do another optimization task starting from the "
                "same state but with different settings, use this tool to clone the environment. The new "
                "environment gets the same built-ins plus a deep copy of every variable created in the base "
                "environment."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "base_env_name": {"type": "string", "description": "What environment you want to clone."},
                    "description": {
                        "type": "string",
                        "description": (
                            "The description of the new environment to help the next agent understand "
                            "the new environment why you want to clone it."
                        ),
                    },
                },
                "required": ["base_env_name", "description"],
            },
        },
        "WriteTextFile": {
            "execution_function": session.WriteTextFile,
            "description": "Write text content to a file at the given path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The file absolute path to write to."},
                    "type": {"type": "string", "description": "The type of the file. Now we have the following types: text, markdown, code."},
                    "content": {"type": "string", "description": "The content to write to the file."},
                },
                "required": ["path", "type", "content"],
            },
        },
        "LoadTextFile": {
            "execution_function": session.LoadTextFile,
            "description": "Load the content of a file. The maximum lines of read is 300.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "What file you want to load."},
                    "line_start": {"type": "integer", "description": "Which line number you wanna start reading from? This is 0 start index."},
                    "num_lines": {"type": "integer", "description": "How many lines do you want to read? The maximum value is 300."},
                },
                "required": ["path", "line_start", "num_lines"],
            },
        },
        "WriteExample": {
            "execution_function": session.WriteExample,
            "description": (
                "Write an example. The example must not contain any model-specific information. "
                "It should be a general-purpose example applicable to any model."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "is_trt_specific": {
                        "type": "boolean",
                        "description": (
                            "Whether the example is TensorRT-specific. Set it to False if the examples are "
                            "graph - level updates or some common optimization techniques. Set it to True if "
                            "you have strong confidence that the examples are TensorRT - specific optimization techniques."
                        ),
                    },
                    "name": {
                        "type": "string",
                        "description": (
                            "The file name of the example. Format is: word1-word2-word3-... . Do not include "
                            "the file extension, time prefix and spaces. System will automatically add the "
                            "time prefix to the name."
                        ),
                    },
                    "short_description": {
                        "type": "string",
                        "description": (
                            "The short description of the example. Please use less than 100 characters. The "
                            "description should be written in a trigger-based imperative tone. For example: "
                            "specify when or what conditions you should invoke this example, in which scenarios "
                            "you need to enable this example, etc."
                        ),
                    },
                    "content": {"type": "string", "description": "The step-by-step description of the example. Please use markdown format."},
                },
                "required": ["is_trt_specific", "name", "short_description", "content"],
            },
        },
        "LoadExampleContent": {
            "execution_function": session.LoadExampleContent,
            "description": (
                "Load the full content of an example listed under \"Examples\" in your instructions: "
                "the method, measured settings and gains, pitfalls and related examples."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The example's <name>, exactly as listed."},
                },
                "required": ["name"],
            },
        },
        "RunBash": {
            "execution_function": session.RunBash,
            "description": (
                "Run a bash command line in your workspace directory and return its exit status and combined "
                "stdout/stderr (long output keeps its head and tail). Use it for shell work: inspecting files and "
                "folders, archives, git, nvidia-smi, running scripts. Commands that delete files (rm) need the "
                "user's approval unless the session runs in permissive mode, so avoid deleting unless necessary."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash command line (may span several lines)."},
                    "timeout_seconds": {"type": "integer", "description": "Kill the command after this many seconds (default 300)."},
                },
                "required": ["command"],
            },
        },
        "AskUser": {
            "execution_function": session.AskUser,
            "description": (
                "Ask the user a question and wait for the answer - for a decision, a confirmation or missing "
                "information. Returns the user's answer, or a note that the user canceled the question."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": (
                            "The question in markdown, in the user's language: what you found, what you propose "
                            "(with the evidence, expected gain and risk), and exactly what the user should answer."
                        ),
                    },
                },
                "required": ["question"],
            },
        },
        "SetTaskToFinish": {
            "execution_function": session.SetTaskToFinish,
            # The turn ends right after this call: its result is never sent
            # back to the LLM (see Agent._chat_loop).
            "ends_turn": True,
            "description": (
                "Mark the current task as finished and give the user the final report. The summary is shown "
                "to the user as the closing message of the task, and your turn ends with this call - call it "
                "in a message of its own, with no other text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "is_normal": {"type": "boolean", "description": "Whether the task is finished normally."},
                    "summary": {
                        "type": "string",
                        "description": (
                            "The final report for the user, in markdown and in the user's language: what was done, "
                            "the key numbers, and every deliverable path, download link and profiling link verbatim."
                        ),
                    },
                },
                "required": ["is_normal", "summary"],
            },
        },
        "BuildPluginV3": {
            "execution_function": session.BuildPluginV3,
            "description": (
                "Compile a plugin using the plugin instance code. You will get the return value, "
                "which is the id of the compiled plugin."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "plugin_instance": {"type": "string", "description": "The plugin instance code."},
                },
                "required": ["plugin_instance"],
            },
        },
        "BuildPluginV2": {
            "execution_function": session.BuildPluginV2,
            "description": (
                "Compile a plugin using the plugin instance code. You will get the return value, "
                "which is the id of the compiled plugin."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "plugin_instance": {"type": "string", "description": "The plugin instance code."},
                },
                "required": ["plugin_instance"],
            },
        },
    }
