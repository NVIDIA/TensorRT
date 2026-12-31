/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { sanitize_html } from "../sanitize.js";
import { load_saved_profiling_platforms } from "./subgraph_editor.js";

// The Chat Agent: an LLM assistant embedded in the viewer.
// The browser talks to an OpenAI-compatible endpoint directly (the API key
// lives only in localStorage), streams the reply, executes tool calls
// against the page / the PerfView backend, and persists every message of a
// session to the server database.

// The ONE global LLM endpoint configuration, shared by the Chat Agent and
// the Perf Agent. Chat calls the LLM directly; launching a Perf Agent sends
// the settings to the server so it can configure the agent workspace.
const LLM_SETTINGS_STORAGE_KEY = "perfview_llm_settings";
const CHAT_MAX_TOOL_ROUNDS = 120;
const CHAT_SKILL_NAMES = ["subgraph-extraction", "profiling", "perf-agent",
                          "issues", "python-analysis", "page-javascript-api",
                          "api-reference"];

// Base tool schemas (OpenAI function-calling format). Kept deliberately
// small (15 tools); everything else is documented through skills that the
// model loads on demand with load_skill.
const CHAT_TOOLS = [
    {type: "function", function: {name: "run_js",
        description: "Execute JavaScript inside the viewer page and return its result (JSON-serialized). The code runs as an async function body; use the stable `pv` page API described in the system prompt.",
        parameters: {type: "object", properties: {code: {type: "string", description: "JavaScript code; `return` the value you want back."}}, required: ["code"]}}},
    {type: "function", function: {name: "run_python",
        description: "Execute python on the PerfView server (fresh subprocess, 60s timeout). The model file path is in the PERFVIEW_MODEL_PATH environment variable; print what you want returned.",
        parameters: {type: "object", properties: {code: {type: "string", description: "Python source code to execute."}}, required: ["code"]}}},
    {type: "function", function: {name: "query_api",
        description: "Call the PerfView REST API of this server. Paths start with /api/; responses use the {status, data|message} envelope.",
        parameters: {type: "object", properties: {
            method: {type: "string", enum: ["GET", "POST"], description: "HTTP method."},
            path: {type: "string", description: "URL path starting with /api/ (may contain {view_id} already resolved)."},
            body: {type: "object", description: "JSON body for POST requests."}}, required: ["method", "path"]}}},
    {type: "function", function: {name: "get_graph_overview",
        description: "Summary of the current model: name, node count, op-type histogram, inputs/outputs and profile availability.",
        parameters: {type: "object", properties: {}}}},
    {type: "function", function: {name: "search_nodes",
        description: "Fuzzy-search graph nodes by name or op type; returns id/name/optype matches.",
        parameters: {type: "object", properties: {
            query: {type: "string", description: "Substring matched case-insensitively against node names and op types."},
            limit: {type: "integer", description: "Maximum matches (default 20)."}}, required: ["query"]}}},
    {type: "function", function: {name: "get_node_details",
        description: "Full details of one node: attributes, input/output tensors and profiling entries.",
        parameters: {type: "object", properties: {node_id: {type: "integer", description: "The node's idd attribute, as returned by search_nodes/get_selection - never derived from a name."}}, required: ["node_id"]}}},
    {type: "function", function: {name: "select_nodes",
        description: "Select nodes on the graph (the user sees the highlight) and scroll to the first one.",
        parameters: {type: "object", properties: {
            node_ids: {type: "array", items: {type: "integer"}, description: "Node idd values from search_nodes/tool results (raw.idd) - ids must never be guessed from node or profile names."},
            clear: {type: "boolean", description: "Replace the current selection (default true) or add to it."}}, required: ["node_ids"]}}},
    {type: "function", function: {name: "get_selection",
        description: "The currently selected nodes: ids, names and the selection's total latency.",
        parameters: {type: "object", properties: {}}}},
    {type: "function", function: {name: "open_panel",
        description: "Open any viewer panel for the user. Panels: search, selection_list, profile (latency table), compare (A/B diff), minimap, model_info (view info & files), issues (comments/proposals list), new_issue (comment editor for the current selection), node_info (one node's details; pass node_id, defaults to the current node), health_check, tree_view (module tree), perf_agent (sessions panel), new_session (agent launch window), subgraph_editor.",
        parameters: {type: "object", properties: {
            panel: {type: "string",
                enum: ["search", "selection_list", "profile", "compare", "minimap", "model_info", "help",
                       "issues", "new_issue", "node_info", "health_check", "tree_view",
                       "perf_agent", "new_session", "subgraph_editor"],
                description: "The panel to open."},
            node_id: {type: "integer", description: "For node_info: the 1-based node id (defaults to the current/selected node)."}},
            required: ["panel"]}}},
    {type: "function", function: {name: "get_profile_summary",
        description: "Top-N slowest layers by average latency (with compared-profile values when available).",
        parameters: {type: "object", properties: {top_n: {type: "integer", description: "How many layers (default 10)."}}}}},
    {type: "function", function: {name: "get_slowest_nodes",
        description: "The slowest graph NODES by total average latency in one call: id, name, optype, ms and share of the model total. Use this (not repeated searches) for every 'slowest / most expensive op' question; pass optype to rank only one op type.",
        parameters: {type: "object", properties: {
            top_n: {type: "integer", description: "How many nodes (default 10)."},
            optype: {type: "string", description: "Optional: restrict the ranking to this op type."}}}}},
    {type: "function", function: {name: "get_node_neighbors",
        description: "Related nodes of one node in one call: upstream producers and/or downstream consumers up to a depth, each with optype and latency. Use this for every 'connected / feeding / following nodes' question instead of walking manually.",
        parameters: {type: "object", properties: {
            node_id: {type: "integer", description: "1-based node id to start from."},
            direction: {type: "string", enum: ["upstream", "downstream", "both"], description: "Which side to walk (default both)."},
            depth: {type: "integer", description: "How many hops (default 1, max 10)."}}, required: ["node_id"]}}},
    {type: "function", function: {name: "run_profiling",
        description: "Start the TensorRT profiling pipeline on the current selection (or given DSL code) using one of the SAVED platform scripts listed in the live context - never ask the user for board credentials when a saved platform exists. Returns the tab name to poll via query_api POST /api/views/{view_id}/profiling/status with {name}.",
        parameters: {type: "object", properties: {
            platform: {type: "string", description: "Saved platform script name (defaults to the user's current platform)."},
            tab_name: {type: "string", description: "Subgraph tab to run in (default chat_profiling)."},
            code: {type: "string", description: "Optional DSL code; defaults to the code generated from the current selection."}}}}},
    {type: "function", function: {name: "run_perf_agent",
        description: "Launch the AI perf-optimization agent with the user's SAVED per-mode configuration and the global LLM Settings (readiness is listed in the live context). Confirm with the user before launching - it occupies the board and spends LLM tokens. Scope 'selection' optimizes the selected nodes, 'model' the whole model. Returns the task_id; progress arrives in the Perf Agent Sessions panel automatically.",
        parameters: {type: "object", properties: {
            scope: {type: "string", enum: ["selection", "model"], description: "What to optimize (default: selection when nodes are selected, else model)."},
            mode: {type: "string", enum: ["native", "remote"], description: "Run mode: native = agent on the board (recommended: better stability and performance), remote = agent on this server. Default: the launch window's saved selection."}}}}},
    {type: "function", function: {name: "load_skill",
        description: "Load the full instructions of a skill before working in its area. Available: subgraph-extraction, profiling, perf-agent, issues, python-analysis, page-javascript-api, api-reference.",
        parameters: {type: "object", properties: {name: {type: "string", description: "Skill name."}}, required: ["name"]}}},
];

// Live transcript charts: {chart, holder, option} - option is the pristine
// parsed fence body so a theme switch can rebuild the chart.
const chat_chart_instances = [];

/**
 * Turn every unprocessed ```chart code fence in the transcript into a live
 * echarts chart. The fence body is an echarts option as pure JSON (an
 * optional top-level "height" in px is extracted first). Fences that do not
 * parse yet (still streaming) are left as code and retried on the next pass;
 * invalid options after completion simply stay visible as code.
 * @param {string} theme - "light" or "dark" (picks the echarts theme).
 * @returns {void}
 */
export function render_chat_charts(theme){
    const transcript = document.getElementById("chat-agent-transcript");
    if(transcript == null) return;
    if(window.echarts == null){
        // A tagged chart with no echarts is a permanent failure - say so
        // instead of silently leaving a code block.
        for(const block of transcript.querySelectorAll("code.language-chart:not([data-chart-note])")){
            block.setAttribute("data-chart-note", "1");
            block.setAttribute("title", "Chart not rendered: echarts is not loaded on this page.");
        }
        return;
    }
    for(const block of transcript.querySelectorAll("pre > code")){
        const tagged = block.classList.contains("language-chart");
        let option;
        try{
            option = JSON.parse(block.textContent);
        }catch(err){
            continue;
        }
        if(option == null || typeof option != "object") continue;
        // Untagged/mis-tagged fences still render when the JSON is clearly
        // an echarts option (models sometimes emit ```json instead).
        const looks_like_chart = Array.isArray(option.series) && option.series.length > 0
            && option.series[0] != null && typeof option.series[0].type == "string";
        if(!tagged && !looks_like_chart) continue;
        const height = parseInt(option.height) > 0 ? parseInt(option.height) : 260;
        delete option.height;
        const holder = document.createElement("div");
        holder.className = "chat-chart";
        holder.style.height = height + "px";
        const pre = block.closest("pre") || block;
        pre.parentNode.replaceChild(holder, pre);
        try{
            const pristine = JSON.parse(JSON.stringify(option));
            const chart = window.echarts.init(holder, theme == "dark" ? "dark" : null);
            if(theme == "dark") option.backgroundColor = option.backgroundColor || "transparent";
            chart.setOption(option);
            chat_chart_instances.push({chart: chart, holder: holder, option: pristine});
        }catch(err){
            holder.textContent = "(chart failed: " + err.message + ")";
        }
    }
}

/**
 * Rebuild every transcript chart for a theme change: echarts bakes the
 * theme in at init time, so a light/dark switch must dispose and re-init
 * each instance from its pristine option.
 * @param {string} theme - "light" or "dark".
 * @returns {void}
 */
export function retheme_chat_charts(theme){
    if(window.echarts == null) return;
    for(const entry of chat_chart_instances){
        try{
            entry.chart.dispose();
            const option = JSON.parse(JSON.stringify(entry.option));
            entry.chart = window.echarts.init(entry.holder, theme == "dark" ? "dark" : null);
            if(theme == "dark") option.backgroundColor = option.backgroundColor || "transparent";
            entry.chart.setOption(option);
        }catch(err){ /* a detached holder just keeps its last rendering */ }
    }
}

/**
 * Execute a pv:// interaction hyperlink emitted by the assistant. The link
 * scheme is documented in the system prompt; clicks are delegated from the
 * chat transcript. Unknown actions and errors surface as toasts.
 * @param {ONNXRender} app - The render/application instance.
 * @param {string} href - The link, e.g. "pv://node?id=12".
 * @returns {Promise<void>} Resolves when the interaction ran.
 */
export async function execute_pv_link(app, href){
    const pv = window.pv;
    const rest = href.slice("pv://".length);
    const q = rest.indexOf("?");
    const action = q < 0 ? rest : rest.slice(0, q);
    const params = new URLSearchParams(q < 0 ? "" : rest.slice(q + 1));
    const int_list = (value)=>{return String(value || "").split(",").map((x)=>{return parseInt(x.trim());}).filter((x)=>{return !isNaN(x);});};
    switch(action){
        case "node": {
            const id = parseInt(params.get("id"));
            if(!(id in app.node_mapping)) throw new Error("Unknown node id: " + params.get("id"));
            pv.select([id], true);
            app.viewer_ui.show_node(app.node_mapping[id]);
            return;
        }
        case "select": {
            const ids = int_list(params.get("ids"));
            if(ids.length == 0) throw new Error("select needs ids=1,2,3");
            pv.select(ids, params.get("add") != "1");
            return;
        }
        case "panel": {
            if(!pv.open_panel(params.get("name"))) throw new Error("Unknown panel: " + params.get("name"));
            return;
        }
        case "editor": {
            await pv.open_subgraph_editor(params.get("tab") || null, params.get("view") || null);
            return;
        }
        case "open": {
            const url = params.get("url") || "";
            if(!url.startsWith("/")) throw new Error("open links must use same-origin paths starting with /");
            window.open(url, "_blank");
            return;
        }
        case "copy": {
            app.viewer_ui.copy_content(params.get("text") || "", "Copied.");
            return;
        }
        case "js": {
            // Everything after "code=" is the payload: the code may contain
            // '&' and '='. URLSearchParams is NOT used - it decodes '+' as a
            // space (form rules), silently corrupting arithmetic in
            // half-encoded links the model sometimes produces. Percent
            // decoding is best-effort: a raw '%' in the code falls back to
            // running the string as-is.
            const marker = "code=";
            const at = rest.indexOf(marker);
            let code = at < 0 ? "" : rest.slice(at + marker.length);
            try{ code = decodeURIComponent(code); }catch(err){ /* run the raw string */ }
            if(code === "") throw new Error("js links need code=URL-ENCODED-JS");
            const runner = new (Object.getPrototypeOf(async function(){}).constructor)("pv", code);
            const result = await runner(pv);
            // A js link must FEEL like it did something: when the snippet
            // returns a value, surface it as a toast.
            if(result !== undefined){
                let text;
                try{ text = typeof result === "string" ? result : JSON.stringify(result); }
                catch(err){ text = String(result); }
                pv.toast(String(text).slice(0, 300));
            }
            return;
        }
        default:
            throw new Error("Unknown pv:// action: " + action);
    }
}

/**
 * Live context appended to the system prompt on every request: the view id
 * (needed for query_api paths), model summary, profiling availability and
 * the current selection. Rebuilt per request so it never goes stale.
 * @param {ONNXRender} app - The render/application instance.
 * @returns {string} A compact markdown context block.
 */
function chat_runtime_context(app){
    try{
        const summary = window.pv.graph_summary();
        const op_count = Object.values(summary.optypes).reduce((a, b)=>{return a + b;}, 0);
        const profiles = app.graph != null && app.graph.profile != null ? Object.keys(app.graph.profile) : [];
        const lines = [
            "",
            "Current context (live):",
            "- view_id: " + app.view_id + " (API base: /api/views/" + app.view_id + "/...)",
            "- model: " + summary.name + " | " + op_count + " op nodes, " +
                summary.inputs.length + " inputs, " + summary.outputs.length + " outputs",
            "- profiling data: " + (summary.has_profile ? ("available (" + profiles.join(", ") + ")") : "NOT available (latencies are 0)"),
            "- kernel match data: " + (app.viewer_ui.with_kernel_match_report ? "available" : "not available"),
            "- current selection: " + app.selected_nodes.length + " nodes",
            (function(){
                const saved = window.pv.profiling_platforms();
                return saved.platforms.length > 0
                    ? "- saved profiling platforms: " + saved.platforms.join(", ") + " (current: " + saved.current + ") - run_profiling uses them by name"
                    : "- saved profiling platforms: none configured (the user must add one in the Subgraph Editor before profiling)";
            })(),
            (function(){
                const saved = window.pv.perf_agent_settings();
                if(saved.configured)
                    return "- perf agent: READY in mode '" + saved.mode + "'" + (saved.mode == "native" ? " (recommended)" : "")
                         + " - " + saved.user + "@" + saved.host + ", workspace " + saved.workspace + ", LLM " + saved.llm_model
                         + (saved.mode == "native" && saved.remote_ready ? "; the remote configuration is also ready (run_perf_agent mode:'remote')" : "")
                         + (saved.mode == "remote" && saved.native_ready ? "; the native configuration is also ready (run_perf_agent mode:'native', recommended)" : "")
                         + " - run_perf_agent launches after user confirmation";
                if(!saved.llm_configured)
                    return "- perf agent: NOT ready - the global LLM Settings are missing (open them for the user: run_js pv.ui.llm_open_settings(null))";
                return "- perf agent: NOT ready - the " + saved.mode + " configuration is incomplete ("
                     + (saved[saved.mode + "_error"] || "unknown") + "); open the launch window: run_js pv.ui.agent_open_new_session()";
            })(),
            "- GET /api/meta/routes lists every API endpoint with a summary.",
        ];
        return lines.join("\n");
    }catch(err){
        return "";
    }
}

/**
 * Repair an OpenAI message sequence so every tool message is a response to
 * a directly preceding assistant tool_calls entry: orphan tool messages are
 * dropped and unanswered tool calls get a "cancelled by user" result. This
 * guards against sessions corrupted by crashes or out-of-order persistence.
 * @param {Array<Object>} messages - Conversation messages (no system).
 * @returns {Array<Object>} A valid message sequence (new array).
 */
export function sanitize_chat_messages(messages){
    // Pass 1: drop tool messages that do not answer the assistant message
    // directly above their tool block.
    const kept = [];
    for(const message of messages){
        if(message.role == "tool"){
            let k = kept.length - 1;
            while(k >= 0 && kept[k].role == "tool") k -= 1;
            const owner = (k >= 0 && kept[k].role == "assistant" && Array.isArray(kept[k].tool_calls)) ? kept[k] : null;
            if(owner == null || !owner.tool_calls.some((tc)=>{return tc.id == message.tool_call_id;})) continue;
            kept.push(message);
        }else{
            kept.push(message);
        }
    }
    // Pass 2: every assistant tool_call must have a tool result right after.
    const out = [];
    for(let i = 0; i < kept.length; ++i){
        const message = kept[i];
        out.push(message);
        if(message.role == "assistant" && Array.isArray(message.tool_calls) && message.tool_calls.length > 0){
            const answered = new Set();
            let j = i + 1;
            while(j < kept.length && kept[j].role == "tool"){
                answered.add(kept[j].tool_call_id);
                out.push(kept[j]);
                j += 1;
            }
            for(const call of message.tool_calls){
                if(!answered.has(call.id))
                    out.push({role: "tool", tool_call_id: call.id, content: "cancelled by user"});
            }
            i = j - 1;
        }
    }
    return out;
}

/**
 * Serialize the chat editor's DOM (or a cloned fragment of it) into the
 * message text: node chips become <selected_node_ids>1,2,3</selected_node_ids>
 * tags, <br> and block boundaries become newlines, everything else keeps
 * its plain text.
 * @param {Node} root - The editor element or a DocumentFragment of it.
 * @returns {string} The serialized message text.
 */
export function serialize_chat_editor(root){
    let out = "";
    const walk = (node)=>{
        for(const child of node.childNodes){
            if(child.nodeType === 3){
                out += child.textContent.replace(/\u00A0/g, " ");
                continue;
            }
            if(child.nodeType !== 1) continue;
            if(child.classList != null && child.classList.contains("chat-node-chip")){
                out += "<selected_node_ids>" + (child.getAttribute("data-node-ids") || "") + "</selected_node_ids>";
                continue;
            }
            if(child.tagName === "BR"){
                out += "\n";
                continue;
            }
            const is_block = child.tagName === "DIV" || child.tagName === "P";
            if(is_block && out !== "" && !out.endsWith("\n")) out += "\n";
            walk(child);
        }
    };
    walk(root);
    return out;
}

/**
 * Build the atomic node-chip element used inside the chat editor. The chip
 * is contenteditable=false, so the caret can never enter it and the
 * browser treats it as one deletable unit; clicking its body re-selects
 * the nodes on the graph, the small x removes it.
 * @param {ONNXRender} app - The render/application instance.
 * @param {Array<number>} ids - 1-based node ids the chip carries.
 * @param {?function(): void} on_change - Called after the chip removes itself.
 * @returns {HTMLElement} The chip element.
 */
export function make_node_chip(app, ids, on_change){
    const chip = document.createElement("span");
    chip.className = "chat-node-chip";
    chip.contentEditable = "false";
    chip.setAttribute("data-node-ids", ids.join(","));
    chip.setAttribute("title", "nodes: " + ids.join(", "));
    const label = document.createElement("span");
    label.className = "chat-node-chip-label";
    label.textContent = "[" + ids.length + " node" + (ids.length == 1 ? "" : "s") + "]";
    chip.appendChild(label);
    const close = document.createElement("i");
    close.className = "el-icon-close chat-node-chip-close";
    chip.appendChild(close);
    close.addEventListener("click", (e)=>{
        e.preventDefault();
        e.stopPropagation();
        chip.remove();
        if(on_change != null) on_change();
    });
    label.addEventListener("click", (e)=>{
        e.preventDefault();
        e.stopPropagation();
        if(window.pv != null) window.pv.select(ids, true);
    });
    return chip;
}

/**
 * Insert serialized message text (plain text potentially containing
 * <selected_node_ids> tags) at a range inside the chat editor: tags become
 * chips, newlines become <br>, the rest becomes text nodes. Used by paste.
 * @param {ONNXRender} app - The render/application instance.
 * @param {Range} range - Collapsed DOM range to insert at (its contents are replaced).
 * @param {string} text - Serialized text to insert.
 * @param {?function(): void} on_change - Passed to created chips.
 * @returns {?Node} The last inserted node (for caret placement), or null.
 */
export function insert_serialized_at_range(app, range, text, on_change){
    range.deleteContents();
    const parts = String(text).split(/<selected_node_ids>([\d,\s]*)<\/selected_node_ids>/g);
    const nodes = [];
    for(let index = 0; index < parts.length; ++index){
        if(index % 2 === 1){
            const ids = parts[index].split(",").map((x)=>{return parseInt(x.trim());}).filter((x)=>{return !isNaN(x);});
            if(ids.length > 0) nodes.push(make_node_chip(app, ids, on_change));
            continue;
        }
        const lines = parts[index].split("\n");
        for(let line = 0; line < lines.length; ++line){
            if(line > 0) nodes.push(document.createElement("br"));
            if(lines[line] !== "") nodes.push(document.createTextNode(lines[line]));
        }
    }
    let last = null;
    for(const node of nodes){
        range.insertNode(node);
        range.setStartAfter(node);
        range.collapse(true);
        last = node;
    }
    return last;
}

/**
 * Escape text for HTML interpolation.
 * @param {string} text - Raw text.
 * @returns {string} Escaped HTML.
 */
function escape_html(text){
    return String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

/**
 * Render a USER message for the transcript: plain text escaped, with
 * <selected_node_ids> tags shown as node chips (click re-selects via the
 * panel's delegated handler).
 * @param {string} content - The stored message content.
 * @returns {string} HTML for v-html.
 */
export function render_user_message_html(content){
    const parts = String(content || "").split(/<selected_node_ids>([\d,\s]*)<\/selected_node_ids>/g);
    let html = "";
    for(let index = 0; index < parts.length; ++index){
        if(index % 2 === 1){
            const ids = parts[index].split(",").map((x)=>{return x.trim();}).filter((x)=>{return x !== "";});
            html += '<span class="chat-node-chip chat-node-chip-sent" data-node-ids="' + escape_html(ids.join(",")) + '">' +
                    '[' + ids.length + ' node' + (ids.length == 1 ? '' : 's') + ']</span>';
        }else{
            html += escape_html(parts[index]);
        }
    }
    return html;
}

/**
 * Generate an RFC4122-v4 UUID string.
 * @returns {string} A random UUID.
 */
function chat_uuid(){
    if(window.crypto && window.crypto.randomUUID) return window.crypto.randomUUID();
    return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c)=>{
        const r = Math.random() * 16 | 0;
        return (c == "x" ? r : (r & 0x3 | 0x8)).toString(16);
    });
}

/**
 * Install the stable `pv` page API used by the run_js tool.
 * @param {ONNXRender} app - The render/application instance.
 * @returns {Object} The pv object (also assigned to window.pv).
 */
function install_pv_api(app){
    const pv = {
        render: app,
        get ui(){ return app.viewer_ui; },
        /**
         * Summary of the current model for the agent.
         * @returns {Object} {name, node_count, optypes, inputs, outputs, has_profile}.
         */
        graph_summary(){
            const optypes = {};
            const inputs = [], outputs = [];
            for(const node of app.nodes){
                if(node.type == "operation") optypes[node.raw.optype] = (optypes[node.raw.optype] || 0) + 1;
                else if(node.type == "input") inputs.push(node.raw.name);
                else if(node.type == "output") outputs.push(node.raw.name);
            }
            return {name: document.title, node_count: app.nodes.length, optypes: optypes,
                    inputs: inputs, outputs: outputs, has_profile: !!app.viewer_ui.with_profile_report};
        },
        /**
         * Fuzzy-search nodes by name or op type.
         * @param {string} query - Case-insensitive substring.
         * @param {number} [limit=20] - Maximum matches.
         * @returns {Array<Object>} [{id, name, optype}].
         */
        find_nodes(query, limit=20){
            const needle = String(query || "").toLowerCase();
            const found = [];
            for(const node of app.nodes){
                const name = String(node.raw.name || "");
                const optype = String(node.raw.optype || "");
                let hit = name.toLowerCase().includes(needle) || optype.toLowerCase().includes(needle);
                if(!hit){
                    // Engine layer / tactic names count as node metadata.
                    for(const profile of node.raw.profiles || []){
                        if(String(profile.Name || "").toLowerCase().includes(needle)){ hit = true; break; }
                    }
                }
                if(hit){
                    found.push({id: node.raw.idd, name: name, optype: optype, ms: pv.node_ms(node)});
                    if(found.length >= limit) break;
                }
            }
            return found;
        },
        /**
         * Full details of one node.
         * @param {number} id - 1-based node id.
         * @returns {?Object} Node details, or null for unknown ids.
         */
        node_info(id){
            if(!(id in app.node_mapping)) return null;
            const raw = app.node_mapping[id].raw;
            return {
                id: raw.idd, name: raw.name, optype: raw.optype, domain: raw.domain || null,
                attrs: (raw.attrs || []).map((attr)=>{return {name: attr.name, value: attr.value};}),
                inputs: raw.input || [], outputs: raw.output || [],
                profiles: (raw.profiles || []).map((p)=>{return {name: p.Name, average_ms: p.Profile ? p.Profile.averageMs : null};}),
                profiles_compared: (raw.profiles_compared || []).map((p)=>{return {name: p.Name, average_ms: p.Profile ? p.Profile.averageMs : null};}),
            };
        },
        /**
         * The current selection with its latency summary.
         * @returns {Object} {ids, names, total_latency_ms, compared_latency_ms}.
         */
        get_selection(){
            const summary = app.viewer_ui.selected_nodes_summary.selected;
            return {ids: app.selected_nodes.map((n)=>{return n.raw.idd;}),
                    names: app.selected_nodes.map((n)=>{return n.raw.name;}),
                    total_latency_ms: summary.major_latency, compared_latency_ms: summary.compared_latency};
        },
        /**
         * Select nodes (visible to the user) and scroll to the first.
         * @param {Array<number>} ids - 1-based node ids.
         * @param {boolean} [clear=true] - Replace (true) or extend the selection.
         * @returns {Object} The resulting selection summary.
         */
        select(ids, clear=true){
            const list = (ids || []).filter((id)=>{return id in app.node_mapping;});
            if(list.length > 0){
                app.select_nodes_list({clear: clear, current_node_id: list[0]}, list);
                app.scroll_to(list[0], "smooth", "center");
            }else if(clear){
                app.select_nodes({clear: true});
            }
            return pv.get_selection();
        },
        /**
         * Clear the node selection.
         * @returns {Object} The (empty) selection summary.
         */
        clear_selection(){
            app.select_nodes({clear: true});
            return pv.get_selection();
        },
        /**
         * Scroll a node into view.
         * @param {number} id - 1-based node id.
         * @returns {boolean} True when the node exists.
         */
        scroll_to(id){
            if(!(id in app.node_mapping)) return false;
            app.scroll_to(id, "smooth", "center");
            return true;
        },
        /**
         * Open a viewer panel by its logical name. Every panel the viewer
         * offers is reachable here (the chat agent's open_panel tool and
         * pv://panel links share this catalogue): search, selection_list,
         * profile, compare, minimap, model_info, help, issues, new_issue,
         * node_info, health_check, tree_view, perf_agent, new_session and
         * subgraph_editor.
         * @param {string} name - The logical panel name (see above).
         * @param {?number} [node_id=null] - For node_info: the 1-based node
         *     id to show (defaults to the current/first selected node).
         * @returns {boolean} True when the panel name was known, false otherwise.
         * @throws {Error} When the panel needs data the view lacks: node_info
         *     without an existing node, profile without profiling data,
         *     compare without A/B kernel-match data.
         */
        open_panel(name, node_id=null){
            const ui = app.viewer_ui;
            const actions = {
                search: ()=>{ui.open_search_plane();},
                selection_list: ()=>{ui.select_list_dlg.show = true;},
                // Like the toolbar (which hides these buttons), the latency
                // tables exist only when the view carries their data.
                profile: ()=>{
                    if(!ui.with_profile_report) throw new Error("this view has no profiling data, so there is no profile table.");
                    ui.open_profile_view_plane();
                },
                compare: ()=>{
                    if(!ui.with_kernel_match_report) throw new Error("this view has no A/B kernel-match data, so there is no compare table.");
                    ui.open_compare_view_plane();
                },
                minimap: ()=>{ui.bird_eye_view.show = true; if(app.bev != null) app.bev.refresh();},
                model_info: ()=>{ui.viewinfo_view_plane.show = true;},
                help: ()=>{ui.viewinfo_view_plane.show = true;},
                issues: ()=>{
                    // The toolbar handler toggles: only call it when the
                    // plane is hidden or parked, so "open" is idempotent.
                    if(!ui.issuelist_view_plane.show || ui.issuelist_view_plane.y_pos_bottom_mode)
                        ui.issuelist_view_plane_to_bottom();
                },
                new_issue: ()=>{ui.new_issue_click();},
                node_info: ()=>{
                    const id = node_id != null ? node_id : (app.selected_nodes[0] || {raw: {}}).raw.idd;
                    if(!(id in app.node_mapping)) throw new Error("node_info needs an existing node_id (none selected).");
                    ui.show_node_info_dlg(app.node_mapping[id]);
                },
                health_check: ()=>{
                    if(!ui.health_check_dlg.show || ui.health_check_plane.y_pos_bottom_mode)
                        ui.open_health_check_view();
                },
                tree_view: ()=>{
                    if(!ui.tree_view_dlg.show || ui.tree_view_plane.y_pos_bottom_mode)
                        ui.open_tree_view();
                },
                perf_agent: ()=>{
                    if(!ui.agent_sessions_plane.show)
                        ui.agent_perf_optimization_click();
                },
                new_session: ()=>{ui.agent_open_new_session();},
                subgraph_editor: ()=>{pv.open_subgraph_editor();},
            };
            if(!(name in actions)) return false;
            actions[name]();
            return true;
        },
        /**
         * Total average latency of one node: the sum of its unique profile
         * entries (an engine layer shared by several nodes counts once per
         * node here).
         * @param {Object} node - Layouted graph node.
         * @returns {number} Milliseconds (0 without profiling data).
         */
        node_ms(node){
            const seen = {};
            let total = 0;
            for(const profile of node.raw.profiles || []){
                if(profile.Name in seen || profile.Profile == null) continue;
                seen[profile.Name] = true;
                total += profile.Profile.averageMs;
            }
            return total;
        },
        /**
         * Top-N slowest layers by average latency, with the graph nodes each
         * layer maps to.
         * @param {number} [n=10] - How many layers.
         * @returns {Array<Object>} [{name, ms, compared_ms, node_ids}] sorted descending.
         */
        profile_top(n=10){
            const seen = {};
            const rows = [];
            for(const node of app.nodes){
                for(const profile of node.raw.profiles || []){
                    if(profile.Profile == null) continue;
                    if(profile.Name in seen){
                        seen[profile.Name].node_ids.push(node.raw.idd);
                        continue;
                    }
                    const row = {name: profile.Name, ms: profile.Profile.averageMs, compared_ms: null, node_ids: [node.raw.idd]};
                    seen[profile.Name] = row;
                    rows.push(row);
                }
                for(const profile of node.raw.profiles_compared || []){
                    const row = seen[profile.Name];
                    if(row != null && profile.Profile != null) row.compared_ms = profile.Profile.averageMs;
                }
            }
            rows.sort((a, b)=>{return b.ms - a.ms;});
            return rows.slice(0, n);
        },
        /**
         * The slowest graph nodes by total average latency.
         * @param {number} [n=10] - How many nodes.
         * @param {?string} [optype=null] - Restrict to one op type.
         * @returns {Array<Object>} [{id, name, optype, ms, share_pct}] sorted descending.
         */
        slowest_nodes(n=10, optype=null){
            const rows = [];
            let total = 0;
            for(const node of app.nodes){
                if(node.type != "operation") continue;
                const ms = pv.node_ms(node);
                total += ms;
                if(optype != null && node.raw.optype != optype) continue;
                rows.push({id: node.raw.idd, name: node.raw.name, optype: node.raw.optype, ms: ms});
            }
            rows.sort((a, b)=>{return b.ms - a.ms;});
            const top = rows.slice(0, n);
            for(const row of top) row.share_pct = total > 0 ? Math.round(row.ms / total * 1000) / 10 : 0;
            return top;
        },
        /**
         * Tensor-name adjacency: related nodes of one node up to a depth.
         * @param {number} id - 1-based node id to start from.
         * @param {string} [direction="both"] - "upstream" | "downstream" | "both".
         * @param {number} [depth=1] - Hops to walk (capped at 10).
         * @returns {Array<Object>} [{id, name, optype, ms, depth, relation}] (capped at 100).
         */
        neighbors(id, direction="both", depth=1){
            if(!(id in app.node_mapping)) return [];
            if(pv._producers == null){
                // Build the tensor adjacency once: tensor name -> nodes.
                pv._producers = {};
                pv._consumers = {};
                for(const node of app.nodes){
                    for(const out of node.raw.output || []){
                        (pv._producers[out] = pv._producers[out] || []).push(node);
                    }
                    for(const inp of node.raw.input || []){
                        (pv._consumers[inp] = pv._consumers[inp] || []).push(node);
                    }
                }
            }
            depth = Math.min(Math.max(depth || 1, 1), 10);
            const results = [];
            const visited = {};
            visited[id] = true;
            const walk = (relation)=>{
                let frontier = [app.node_mapping[id]];
                for(let level = 1; level <= depth && frontier.length > 0; ++level){
                    const next = [];
                    for(const node of frontier){
                        const tensors = relation == "upstream" ? (node.raw.input || []) : (node.raw.output || []);
                        const mapping = relation == "upstream" ? pv._producers : pv._consumers;
                        for(const tensor of tensors){
                            for(const other of mapping[tensor] || []){
                                if(visited[other.raw.idd]) continue;
                                visited[other.raw.idd] = true;
                                results.push({id: other.raw.idd, name: other.raw.name, optype: other.raw.optype,
                                              ms: pv.node_ms(other), depth: level, relation: relation});
                                next.push(other);
                                if(results.length >= 100) return;
                            }
                        }
                    }
                    frontier = next;
                }
            };
            if(direction == "upstream" || direction == "both") walk("upstream");
            if(direction == "downstream" || direction == "both") walk("downstream");
            return results;
        },
        /**
         * Open the Subgraph Editor and optionally switch its code tab and
         * its right-side view tab (the "ONNX View" or a profiling result
         * file such as profile.json / console.log / a Trex svg).
         * @param {?string} [tab=null] - Code tab name to switch to (e.g. "chat_profiling").
         * @param {?string} [view=null] - Right-side tab: "ONNX View" or a
         *     profiling file name from that tab's result list.
         * @returns {Promise<Object>} {open, tab, view, files} - files is the
         *     current tab's profiling result list.
         */
        async open_subgraph_editor(tab=null, view=null){
            const ui = app.viewer_ui;
            if(!ui.subgraph_preview_dlg.show)
                ui.show_subgraph_preview(app.selected_nodes.length > 0 ? app.get_subgraph_codelines_python() : []);
            await new Promise((resolve)=>{setTimeout(resolve, 400);});
            if(tab != null){
                const known = ui.subgraph_preview_dlg.code_tabs.some((t)=>{return t.name == tab;});
                if(!known)
                    throw new Error("Unknown subgraph tab '" + tab + "'. Available: " +
                                    ui.subgraph_preview_dlg.code_tabs.map((t)=>{return t.name;}).join(", "));
                ui.subgraph_preview_dlg_code_tab_click(tab);
                // Give the tab switch time to load its profiling file list.
                await new Promise((resolve)=>{setTimeout(resolve, 400);});
            }
            if(view != null)
                ui.subgraph_preview_dlg.current_profiling_tab = view;
            return {open: true,
                    tab: ui.subgraph_preview_dlg.current_code_tab.name,
                    view: ui.subgraph_preview_dlg.current_profiling_tab,
                    files: (ui.subgraph_preview_dlg.current_code_tab.profiling_list || []).map((f)=>{return f.name || f;})};
        },
        /**
         * Readiness report of the perf-agent launch setup. Secrets are
         * reported by PRESENCE only - passwords and the LLM key never leave
         * localStorage through this call.
         * @returns {Object} {llm_configured, mode (the saved active slot),
         *     native_ready, remote_ready, native_error?, remote_error?,
         *     configured (active slot ready AND llm configured); when
         *     configured also host, port, user, workspace, llm_model,
         *     llm_base_url, has_password, has_llm_key}.
         */
        perf_agent_settings(){
            const ui = app.viewer_ui;
            const report = {llm_configured: ui.llm_load_settings() != null,
                            mode: "native", configured: false,
                            native_ready: false, remote_ready: false};
            let settings = {};
            try{ settings = JSON.parse(localStorage.getItem(pv_storage_key("agent_perf_optimization_settings")) || "null") || {}; }catch(err){ settings = {}; }
            report.mode = settings.config_mode == "remote" ? "remote" : "native";
            for(const mode of ["native", "remote"]){
                const slot = mode == "remote" ? settings.configuration_remote : settings.configuration_native;
                try{
                    const error = ui.agent_configuration_error(JSON.parse(slot), mode);
                    report[mode + "_ready"] = error == null;
                    if(error != null) report[mode + "_error"] = error;
                }catch(err){
                    report[mode + "_error"] = slot == null ? "not saved yet (the launch window was never opened)" : "not valid JSON";
                }
            }
            if(report.llm_configured && report[report.mode + "_ready"]){
                try{
                    const slot = report.mode == "remote" ? settings.configuration_remote : settings.configuration_native;
                    const payload = ui.agent_build_submit_payload(slot, report.mode);
                    report.configured = true;
                    report.host = payload.host;
                    report.port = payload.port;
                    report.user = payload.user;
                    report.workspace = payload.agent_installation_folder;
                    report.llm_model = payload.llm_model;
                    report.llm_base_url = payload.llm_base_url;
                    report.has_password = !!payload.password;
                    report.has_llm_key = !!payload.llm_key;
                }catch(err){ /* stays configured: false */ }
            }
            return report;
        },
        /**
         * Launch the perf-optimization agent with the saved per-mode
         * configuration and the global LLM Settings (never asking for or
         * exposing the secrets). Opens the Perf Agent Sessions panel and
         * follows the new session live (its web UI opens once running).
         * @param {?string} [scope=null] - "selection" | "model"; defaults to
         *     the selection when nodes are selected, else the whole model.
         * @param {?string} [mode=null] - "native" | "remote" run mode;
         *     defaults to the launch window's saved selection. Native is
         *     recommended (better stability and performance).
         * @returns {Promise<Object>} {task_id, mode, host, workspace, node_count}.
         */
        async run_perf_agent(scope=null, mode=null){
            const ui = app.viewer_ui;
            if(ui.llm_load_settings() == null)
                throw new Error("The global LLM Settings are not configured. Open them for the user: run_js `pv.ui.llm_open_settings(null)` - never collect keys in chat.");
            let settings = {};
            try{ settings = JSON.parse(localStorage.getItem(pv_storage_key("agent_perf_optimization_settings")) || "null") || {}; }catch(err){ settings = {}; }
            if(mode == null) mode = settings.config_mode == "remote" ? "remote" : "native";
            if(mode != "native" && mode != "remote")
                throw new Error("mode must be 'native' or 'remote'.");
            const slot = mode == "remote" ? settings.configuration_remote : settings.configuration_native;
            let config = null;
            try{ config = JSON.parse(slot); }catch(err){
                throw new Error("The " + mode + " configuration is not saved in this browser. Open the launch window for the user: run_js `pv.ui.agent_open_new_session()`.");
            }
            const config_error = ui.agent_configuration_error(config, mode);
            if(config_error != null)
                throw new Error("The " + mode + " configuration is not ready: " + config_error + " Open the launch window for the user: run_js `pv.ui.agent_open_new_session()`.");
            const launch = ui.agent_build_submit_payload(slot, mode);
            if(scope == null) scope = app.selected_nodes.length > 0 ? "selection" : "model";
            const select_node_ids = scope == "selection" ? app.selected_nodes.map((node)=>{return node.raw.idd;}) : [];
            if(scope == "selection" && select_node_ids.length == 0)
                throw new Error("Scope is 'selection' but nothing is selected - select nodes first or use scope 'model'.");
            const payload = Object.assign({select_node_ids: select_node_ids}, launch);
            const data = await chat_api("/api/views/" + app.view_id + "/agent/tasks/submit", payload);
            ui.agent_sessions_plane.show = true;
            ui.refresh_agent_perf_optimization_tasks();
            ui.follow_agent_task(data.task_id);
            return {task_id: data.task_id, mode: mode, host: launch.host,
                    workspace: launch.agent_installation_folder, node_count: select_node_ids.length};
        },
        /**
         * Download URL for a subgraph of the model: the server extracts the
         * given 1-based node ids (default: the current selection) into a
         * standalone .onnx and streams it as an attachment. Zero-cost way to
         * hand the user a cropped model - no python needed.
         * @param {?Array<number>} [ids=null] - Node ids; null uses the selection.
         * @returns {string} A same-origin URL for pv://open links.
         */
        subgraph_url(ids=null){
            const list = ids != null ? ids : app.selected_nodes.map((node)=>{return node.raw.idd;});
            if(list.length == 0)
                throw new Error("No nodes given and nothing is selected - select the target nodes first.");
            return "/subgraph/" + app.view_id + "?layerids=" + list.join(",");
        },
        /**
         * The profiling platform scripts saved in this browser (the Subgraph
         * Editor's untouched example template is never one of them).
         * @returns {Object} {current: ?string, platforms: [names]} (empty when unconfigured).
         */
        profiling_platforms(){
            const config = load_saved_profiling_platforms();
            return {current: config.current_platform,
                    platforms: config.platforms.map((p)=>{return p.name;})};
        },
        /**
         * Start the profiling pipeline using a saved platform script by NAME
         * (the script itself already contains the device connection - it is
         * never parsed or exposed). The DSL code defaults to the current
         * selection's generated subgraph code; the tab is created/updated so
         * the run and its result files are visible in the Subgraph Editor.
         * @param {?string} [platform=null] - Saved platform name (default: the current one).
         * @param {?string} [tab_name=null] - Subgraph tab name (default "chat_profiling").
         * @param {?string} [code=null] - DSL code (default: generated from the selection).
         * @returns {Promise<Object>} {started, tab, platform, poll} or
         *     {started: false, reason} when a pipeline is already running.
         */
        async run_profiling(platform=null, tab_name=null, code=null){
            const config = load_saved_profiling_platforms();
            const platforms = config.platforms;
            if(platforms.length == 0)
                throw new Error("No profiling platform scripts are configured in this browser. Ask the user to add one in the Subgraph Editor (U key -> Profiling tab).");
            const name = platform || config.current_platform;
            const entry = platforms.find((p)=>{return p.name == name;});
            if(entry == null)
                throw new Error("Unknown platform '" + name + "'. Available: " + platforms.map((p)=>{return p.name;}).join(", "));
            if(code == null){
                if(app.selected_nodes.length == 0)
                    throw new Error("Nothing is selected and no code was given - select the target nodes first.");
                code = app.get_subgraph_codelines_python().join("\n");
            }
            tab_name = tab_name || "chat_profiling";
            await chat_api("/api/views/" + app.view_id + "/subgraph/tabs/create", {code: code, name: tab_name});
            const data = await chat_api("/api/views/" + app.view_id + "/profiling/run",
                                        {code: code, name: tab_name, profiling_script: entry.code, force: false});
            if(data != null && data.flag == "exist_profiling_pipeline")
                return {started: false, reason: "A profiling pipeline is already running for this tab; ask the user before forcing.", tab: tab_name};
            return {started: true, tab: tab_name, platform: name,
                    poll: "POST /api/views/" + app.view_id + "/profiling/status with {\"name\": \"" + tab_name + "\"}"};
        },
        /**
         * Show a toast to the user.
         * @param {string} message - Toast text.
         * @returns {boolean} Always true.
         */
        toast(message){
            app.viewer_ui.$message({message: String(message), center: true, showClose: true});
            return true;
        },
    };
    window.pv = pv;
    return pv;
}

/**
 * POST a JSON body to a PerfView endpoint and unwrap the envelope.
 * @param {string} path - URL path.
 * @param {?Object} body - JSON body (null posts an empty object).
 * @returns {Promise<Object>} The envelope's data payload.
 * @throws {Error} When the envelope status is not ok.
 */
async function chat_api(path, body){
    const response = await fetch(path, {method: "POST",
        headers: {"Content-Type": "application/json;charset=UTF-8"},
        body: JSON.stringify(body || {})});
    const envelope = await response.json();
    if(envelope.status != "ok") throw new Error(envelope.message || ("Request failed: " + path));
    return envelope.data;
}

// Retry policy mirrored from the perf agent's LLM client (perf_agent/llm.py):
// up to CHAT_MAX_REQUEST_RETRIES attempts, retrying 5xx responses, the
// retryable statuses below and transport errors, with a linear
// attempt-number backoff. A request that already delivered stream deltas is
// never retried (the text is on screen; a retry would duplicate it).
const CHAT_MAX_REQUEST_RETRIES = 5;
const CHAT_RETRYABLE_STATUS_CODES = {408: true, 429: true};

/**
 * Sleep between retry attempts, honoring the Stop button: an abort during
 * the backoff rejects immediately with an AbortError, like fetch does.
 * @param {number} ms - Backoff duration in milliseconds.
 * @param {?AbortSignal} signal - The run's abort signal.
 * @returns {Promise<void>} Resolves after the delay.
 * @throws {Error} AbortError-named error when the signal aborts.
 */
function chat_retry_sleep(ms, signal){
    return new Promise((resolve, reject)=>{
        /**
         * Abort listener: cancel the timer and reject the way fetch does.
         * @returns {void}
         */
        const on_abort = ()=>{
            clearTimeout(timer);
            const error = new Error("The retry backoff was aborted.");
            error.name = "AbortError";
            reject(error);
        };
        const timer = setTimeout(()=>{
            if(signal != null) signal.removeEventListener("abort", on_abort);
            resolve();
        }, ms);
        if(signal != null){
            if(signal.aborted){ on_abort(); return; }
            signal.addEventListener("abort", on_abort, {once: true});
        }
    });
}

/**
 * Stream one chat completion from an OpenAI-compatible endpoint, retrying
 * transient failures (HTTP 5xx / 408 / 429 and network errors) up to
 * CHAT_MAX_REQUEST_RETRIES attempts with a linear backoff - the same policy
 * as the perf agent's LLM client. Retries stop once any delta was delivered.
 * @param {Object} config - {base_url, key, model} from localStorage.
 * @param {Array<Object>} messages - Full OpenAI message array (with system).
 * @param {Array<Object>} tools - Tool schemas.
 * @param {function(string): void} on_delta - Called with each content delta.
 * @param {AbortSignal} signal - Abort signal for the Stop button.
 * @param {?function(string): void} on_retry - Called with a human-readable
 *     notice before each retry attempt (optional).
 * @returns {Promise<Object>} {content, tool_calls} of the finished message.
 * @throws {Error} On non-retryable HTTP errors, on retryable errors once
 *     the attempts are exhausted, and AbortError on user stop.
 */
async function chat_stream(config, messages, tools, on_delta, signal, on_retry){
    const base = config.base_url.replace(/\/+$/, "");
    let delivered = false;
    let last_error = null;
    for(let attempt = 1; attempt <= CHAT_MAX_REQUEST_RETRIES; attempt += 1){
        try{
            return await chat_stream_once(base, config, messages, tools, (delta)=>{
                delivered = true;
                on_delta(delta);
            }, signal);
        }catch(err){
            if(err.name == "AbortError") throw err;
            const retryable = err.chat_retryable === true || err.chat_retryable === undefined;
            if(delivered || !retryable || attempt >= CHAT_MAX_REQUEST_RETRIES) throw err;
            last_error = err;
            if(on_retry != null)
                on_retry(err.message + " - retrying in " + attempt + "s (attempt " + attempt + "/" + (CHAT_MAX_REQUEST_RETRIES - 1) + ")...");
            await chat_retry_sleep(attempt * 1000, signal);
        }
    }
    throw last_error;
}

/**
 * One chat-completion streaming attempt (no retries).
 * @param {string} base - The endpoint base URL without a trailing slash.
 * @param {Object} config - {base_url, key, model} from localStorage.
 * @param {Array<Object>} messages - Full OpenAI message array (with system).
 * @param {Array<Object>} tools - Tool schemas.
 * @param {function(string): void} on_delta - Called with each content delta.
 * @param {AbortSignal} signal - Abort signal for the Stop button.
 * @returns {Promise<Object>} {content, tool_calls} of the finished message.
 * @throws {Error} On HTTP errors (with the response body's text); the error
 *     carries chat_retryable=true for 5xx/408/429 and false otherwise
 *     (transport errors from fetch have no flag and count as retryable).
 */
async function chat_stream_once(base, config, messages, tools, on_delta, signal){
    const response = await fetch(base + "/chat/completions", {
        method: "POST", signal: signal,
        headers: {"Content-Type": "application/json", "Authorization": "Bearer " + config.key},
        body: JSON.stringify({model: config.model, messages: messages, tools: tools,
                              tool_choice: "auto", stream: true}),
    });
    if(!response.ok){
        const text = await response.text();
        const error = new Error("LLM request failed (HTTP " + response.status + "): " + text.slice(0, 400));
        error.chat_retryable = (response.status >= 500 && response.status < 600)
            || CHAT_RETRYABLE_STATUS_CODES[response.status] === true;
        throw error;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let content = "";
    const tool_calls = [];
    while(true){
        const {done, value} = await reader.read();
        if(done) break;
        buffer += decoder.decode(value, {stream: true});
        const lines = buffer.split("\n");
        buffer = lines.pop();
        for(const line of lines){
            const trimmed = line.trim();
            if(!trimmed.startsWith("data:")) continue;
            const payload = trimmed.slice(5).trim();
            if(payload == "[DONE]") continue;
            let chunk;
            try{ chunk = JSON.parse(payload); }catch(err){ continue; }
            const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta;
            if(delta == null) continue;
            if(delta.content){
                content += delta.content;
                on_delta(delta.content);
            }
            for(const tc of delta.tool_calls || []){
                const index = tc.index || 0;
                if(tool_calls[index] == null)
                    tool_calls[index] = {id: tc.id || ("call_" + index), type: "function",
                                         function: {name: "", arguments: ""}};
                if(tc.id) tool_calls[index].id = tc.id;
                if(tc.function && tc.function.name) tool_calls[index].function.name += tc.function.name;
                if(tc.function && tc.function.arguments) tool_calls[index].function.arguments += tc.function.arguments;
            }
        }
    }
    return {content: content, tool_calls: tool_calls.filter((tc)=>{return tc != null;})};
}

// Every tool result enters the conversation through chat_cap_tool_result:
// one oversized result (a run_js returning the whole graph, a huge API
// response) would otherwise be persisted and re-sent with every later
// request, overflowing the model context for the rest of the session.
// run_python's server-side cap (PYTHON_TOOL_MAX_OUTPUT) uses the same size.
const CHAT_TOOL_RESULT_MAX_CHARS = 20000;
// query_api: any request is abandoned after this long (a stalled server
// must not freeze the agent); an event stream (text/event-stream, e.g.
// .../agent/tasks/{id}/events) never ends, so only its first moments are
// sampled and the connection is closed.
const CHAT_QUERY_API_TIMEOUT_MS = 60000;
const CHAT_QUERY_API_STREAM_SAMPLE_MS = 3000;

/**
 * Bound a tool result to CHAT_TOOL_RESULT_MAX_CHARS characters, telling the
 * model how much was cut so it can ask for a narrower value.
 * @param {string} text - The full tool result.
 * @returns {string} The result, truncated with a trailing note when too long.
 */
function chat_cap_tool_result(text){
    if(text.length <= CHAT_TOOL_RESULT_MAX_CHARS) return text;
    return text.slice(0, CHAT_TOOL_RESULT_MAX_CHARS)
        + "\n... (result truncated: showing " + CHAT_TOOL_RESULT_MAX_CHARS + " of "
        + text.length + " characters - return a smaller value, e.g. a summary, a count or a slice)";
}

/**
 * Perform a query_api request and read its body with bounds: at most
 * CHAT_TOOL_RESULT_MAX_CHARS + 1 characters are read (enough for
 * chat_cap_tool_result to detect truncation), event streams are sampled for
 * CHAT_QUERY_API_STREAM_SAMPLE_MS and closed, and the whole request is
 * abandoned after CHAT_QUERY_API_TIMEOUT_MS.
 * @param {string} path - Same-origin /api/ path.
 * @param {Object} init - fetch() options (method, headers, body).
 * @returns {Promise<string>} The (possibly partial) response text; a sampled
 *     stream carries a trailing note explaining that it was not followed.
 * @throws {Error} When the request fails or times out before any body arrives.
 */
async function chat_query_api_text(path, init){
    const controller = new AbortController();
    let stop_reason = null;
    const timeout = setTimeout(()=>{ stop_reason = "timeout"; controller.abort(); }, CHAT_QUERY_API_TIMEOUT_MS);
    let sample_timer = null;
    let text = "";
    let is_stream = false;
    try{
        const response = await fetch(path, Object.assign({}, init, {signal: controller.signal}));
        is_stream = (response.headers.get("content-type") || "").indexOf("text/event-stream") >= 0;
        if(is_stream)
            sample_timer = setTimeout(()=>{ stop_reason = "stream"; controller.abort(); }, CHAT_QUERY_API_STREAM_SAMPLE_MS);
        if(response.body != null){
            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            while(text.length <= CHAT_TOOL_RESULT_MAX_CHARS){
                const {done, value} = await reader.read();
                if(done) break;
                text += decoder.decode(value, {stream: true});
            }
            // Enough read: release the connection instead of draining it.
            if(text.length > CHAT_TOOL_RESULT_MAX_CHARS) reader.cancel().catch(()=>{});
        }
    }catch(err){
        if(err.name != "AbortError") throw err;
        if(stop_reason == "timeout" && text == "")
            throw new Error("query_api " + init.method + " " + path + " timed out after " + (CHAT_QUERY_API_TIMEOUT_MS / 1000) + "s.");
    }finally{
        clearTimeout(timeout);
        clearTimeout(sample_timer);
    }
    if(is_stream)
        text += "\n... (event stream: sampled for " + (CHAT_QUERY_API_STREAM_SAMPLE_MS / 1000)
              + "s, then closed - query_api does not follow streams; poll the matching status endpoint instead)";
    else if(stop_reason == "timeout")
        text += "\n... (response incomplete: timed out after " + (CHAT_QUERY_API_TIMEOUT_MS / 1000) + "s)";
    return text;
}

/**
 * Execute one tool call against the page or the backend.
 * @param {ONNXRender} app - The render/application instance.
 * @param {string} name - Tool name.
 * @param {Object} args - Parsed tool arguments.
 * @returns {Promise<string>} The tool result as a string (JSON when structured).
 */
async function chat_execute_tool(app, name, args){
    const pv = window.pv;
    const as_json = (value)=>{ try{ return JSON.stringify(value); }catch(err){ return String(value); } };
    switch(name){
        case "run_js": {
            const runner = new (Object.getPrototypeOf(async function(){}).constructor)("pv", args.code);
            const result = await runner(pv);
            return result === undefined ? "(no return value)" : as_json(result);
        }
        case "run_python": {
            const data = await chat_api("/api/views/" + app.view_id + "/chat/tools/run-python", {code: args.code});
            // The system prompt promises the result carries the published
            // artifact (its url is the permanent download link). It goes
            // BEFORE the output so the result cap (chat_cap_tool_result) can
            // only ever cut output, never the link.
            let result = "exit_code=" + data.exit_code + "\n";
            if(data.artifact != null)
                result += "artifact: " + as_json(data.artifact) + "\n";
            return result + (data.output || "(no output)");
        }
        case "query_api": {
            const path = String(args.path || "");
            if(!path.startsWith("/api/")) throw new Error("query_api paths must start with /api/.");
            if(args.method == "GET")
                return await chat_query_api_text(path, {method: "GET"});
            return await chat_query_api_text(path, {method: "POST",
                headers: {"Content-Type": "application/json;charset=UTF-8"},
                body: JSON.stringify(args.body || {})});
        }
        case "get_graph_overview": return as_json(pv.graph_summary());
        case "search_nodes": return as_json(pv.find_nodes(args.query, args.limit || 20));
        case "get_node_details": return as_json(pv.node_info(args.node_id));
        case "select_nodes": return as_json(pv.select(args.node_ids, args.clear !== false));
        case "get_selection": return as_json(pv.get_selection());
        case "open_panel": return as_json({opened: pv.open_panel(args.panel, args.node_id != null ? args.node_id : null)});
        case "get_profile_summary": return as_json(pv.profile_top(args.top_n || 10));
        case "get_slowest_nodes": return as_json(pv.slowest_nodes(args.top_n || 10, args.optype || null));
        case "get_node_neighbors": return as_json(pv.neighbors(args.node_id, args.direction || "both", args.depth || 1));
        case "run_profiling": return as_json(await pv.run_profiling(args.platform || null, args.tab_name || null, args.code || null));
        case "run_perf_agent": return as_json(await pv.run_perf_agent(args.scope || null, args.mode || null));
        case "load_skill": {
            if(!CHAT_SKILL_NAMES.includes(args.name)) throw new Error("Unknown skill: " + args.name);
            const response = await fetch("/static/chat/skills/" + args.name + ".md");
            if(!response.ok) throw new Error("Failed to load skill: " + args.name);
            return await response.text();
        }
        default: throw new Error("Unknown tool: " + name);
    }
}

// Segments the math lifter must never scan: fenced code (``` / ~~~; an
// unterminated fence runs to the end while streaming), inline code spans
// (single or double backticks), and link/image destinations for the schemes
// the chat emits (absolute http(s), app-internal pv:// and server-relative
// /... paths). One capture group wraps the whole alternation so split()
// yields [text, protected, text, ...] with protected parts at odd indices.
const CHAT_MATH_PROTECTED_RE = /(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|``[\s\S]*?``|`[^`]*`|\]\((?:https?:|pv:|\/)[^)\n]*\))/g;

// Rendered-markdown memo: the transcript re-renders every message on every
// streamed chunk, so settled messages must not be re-parsed each time. The
// map is cleared wholesale when it outgrows the cap (streaming prefixes
// churn keys; settled messages re-enter on the next render).
const CHAT_MARKDOWN_CACHE_LIMIT = 256;
const chat_markdown_cache = new Map();

/**
 * Render one lifted formula to KaTeX HTML, falling back to the escaped
 * literal source (delimiters restored, newlines kept as <br>) when KaTeX
 * itself throws a hard error (throwOnError:false already downgrades plain
 * LaTeX mistakes to red text instead of throwing).
 * @param {string} body - LaTeX source between the dollar delimiters.
 * @param {boolean} display - True for $$...$$ display mode.
 * @returns {string} HTML fragment.
 */
function render_chat_math(body, display){
    try{
        return window.katex.renderToString(body, {displayMode: display, throwOnError: false});
    }catch(err){
        const wrap = display ? "$$" : "$";
        return escape_html(wrap + body + wrap).replace(/\n/g, "<br>");
    }
}

/**
 * Render assistant markdown to HTML via marked, with $$...$$ display math
 * and $...$ inline math rendered by KaTeX. Formulas are lifted out BEFORE
 * markdown parsing (underscores, backslashes etc. inside LaTeX would be
 * eaten as emphasis/escapes) and substituted back as rendered HTML, using
 * placeholders salted with a per-render random mark so message text that
 * merely looks like a placeholder can never be substituted. Code (fenced
 * and inline spans) and link destinations are never scanned for math. One
 * left-to-right scan pairs delimiters the way KaTeX's auto-render does:
 * display math first, then a lone $$ is consumed as literal text (a
 * still-streaming display formula stays literal instead of flickering
 * through inline parses), then inline math. An inline candidate must hug
 * its dollars (no space after the opening or before the closing one,
 * enforced inside the pattern so a rejected candidate like "$5 vs $"
 * cannot swallow a later formula's opening dollar) and must not be
 * followed by a digit, so currency like "$5 and $10" stays literal.
 * Unmatched delimiters (still streaming) and KaTeX errors keep the literal
 * source. Plain-escaped fallback when marked is unavailable.
 * @param {string} source - Markdown source.
 * @returns {string} HTML string for v-html.
 */
function render_chat_markdown(source){
    const formulas = [];
    const mark = "KATEX" + Math.random().toString(36).slice(2, 10) + "N";
    const lift = (html)=>{ formulas.push(html); return "%%" + mark + (formulas.length - 1) + "%%"; };
    if(window.katex != null && window.katex.renderToString != null){
        source = source.split(CHAT_MATH_PROTECTED_RE).map((segment, index)=>{
            if(index % 2 == 1) return segment;
            return segment.replace(
                /\$\$([\s\S]+?)\$\$|\$\$|\$(?!\s)((?:\\.|[^$\\\n])*?(?:\\.|[^$\\\s\n]))\$(?!\d)/g,
                (whole, display_body, inline_body)=>{
                    if(display_body == null && inline_body == null) return whole;
                    return lift(render_chat_math(display_body != null ? display_body : inline_body,
                                                 display_body != null));
                });
        }).join("");
    }
    let html;
    try{
        if(window.marked && window.marked.parse){
            html = window.marked.parse(source);
        }else{
            throw new Error("marked unavailable");
        }
    }catch(err){
        html = escape_html(source).replace(/\n/g, "<br>");
    }
    return sanitize_html(html.replace(new RegExp("%%" + mark + "(\\d+)%%", "g"), (whole, index)=>{
        const rendered = formulas[parseInt(index)];
        return rendered != null ? rendered : whole;
    }));
}

/**
 * Factory that builds the Vue methods for the Chat Agent panel: config,
 * sessions, the streaming agent loop with tool execution, message
 * persistence and panel resizing.
 * @param {ONNXRender} app - Render/application instance (view_id, nodes, viewer_ui).
 * @returns {Object} Map of method names to functions, spread into the Vue component's methods.
 */
// Last pointer-up coordinates (for placing the selection menu).
const chat_last_pointer = {x: 200, y: 200, time: null, on_graph: false};

export function chat_agent_methods(app){
    install_pv_api(app);
    // One delegated listener handles every pv:// interaction link inside the
    // chat panel (assistant markdown renders them as normal anchors).
    document.addEventListener("click", (e)=>{
        if(e.target == null || e.target.closest == null) return;
        // Node chips inside SENT messages re-select their nodes.
        const sent_chip = e.target.closest(".chat-node-chip-sent");
        if(sent_chip != null && sent_chip.closest(".chat-agent-plane") != null){
            const ids = (sent_chip.getAttribute("data-node-ids") || "").split(",")
                .map((x)=>{return parseInt(x.trim());}).filter((x)=>{return !isNaN(x);});
            if(ids.length > 0 && window.pv != null) window.pv.select(ids, true);
            return;
        }
        const anchor = e.target.closest("a[href^='pv://']");
        if(anchor == null || anchor.closest(".chat-agent-plane") == null) return;
        e.preventDefault();
        execute_pv_link(app, anchor.getAttribute("href")).catch((err)=>{
            // The most common generated-code mistake: promise-style calls on
            // the synchronous pv API - name the actual fix in the toast.
            const hint = /\.then is not a function/.test(err.message)
                ? " (pv.* calls are synchronous - use their return value directly instead of .then)"
                : "";
            app.viewer_ui.$message({message: "Link action failed: " + err.message + hint, center: true, showClose: true, type: "error"});
        });
    });
    // Track the pointer (capture phase, so gesture handlers cannot swallow
    // it): the floating menu appears where the selection finished. Any
    // pointerdown OUTSIDE the menu dismisses it - context-menu semantics;
    // a selection change re-shows it via chat_update_selection_menu.
    const track = (e)=>{
        chat_last_pointer.x = e.clientX;
        chat_last_pointer.y = e.clientY;
        chat_last_pointer.time = performance.now();
        // The menu is offered ONLY for gestures made on the ONNX graph
        // itself: clicks inside chat messages (pv:// links, sent chips) also
        // change the selection but must not surface the button.
        chat_last_pointer.on_graph = e.target != null && app.screen != null &&
            app.screen.parentElement != null && app.screen.parentElement.contains(e.target);
    };
    document.addEventListener("pointerdown", (e)=>{
        track(e);
        const menu = app.viewer_ui != null ? app.viewer_ui.chat_selection_menu : null;
        if(menu != null && menu.show && (e.target == null || e.target.closest == null ||
                                         e.target.closest(".chat-selection-menu") == null))
            menu.show = false;
    }, true);
    document.addEventListener("pointerup", track, true);
    return {
        /**
         * Chat Agent dock button: opens the panel, or the configuration
         * dialog first when no config is stored in this browser.
         */
        chat_agent_click(){
            if(this.chat_agent.show){
                this.chat_agent.show = false;
                this.chat_update_selection_menu();
                return;
            }
            if(this.llm_load_settings() == null){
                // First use anywhere: capture the global LLM settings, then
                // continue into the chat panel.
                this.llm_open_settings(()=>{this.chat_open_panel();});
                return;
            }
            this.chat_open_panel();
        },
        /**
         * Read the GLOBAL LLM settings (shared by the chat agent and the
         * perf agent) from localStorage.
         * @returns {?Object} {base_url, key, model}, or null when
         *     unset/invalid.
         */
        llm_load_settings(){
            try{
                const config = JSON.parse(localStorage.getItem(pv_storage_key(LLM_SETTINGS_STORAGE_KEY)) || "null");
                if(config != null && config.base_url && config.key && config.model) return config;
            }catch(err){ /* corrupted storage falls through to null */ }
            return null;
        },
        /**
         * Open the global LLM Settings window, prefilled with the stored
         * values.
         * @param {?function(): void} after - Called once after the settings
         *     are saved (e.g. continue opening a panel); null for none.
         * @returns {undefined} No return value (the continuation is delivered
         *     via _llm_settings_after, not a promise).
         */
        llm_open_settings(after){
            const config = this.llm_load_settings() || {base_url: "", key: "", model: ""};
            this.llm_settings_dlg.base_url = config.base_url;
            this.llm_settings_dlg.key = config.key;
            this.llm_settings_dlg.model = config.model;
            this.llm_settings_dlg.show = true;
            this._llm_settings_after = after || null;
        },
        /**
         * Confirm the LLM Settings window: validates, stores the settings
         * in localStorage ONLY (never sent to the server), closes the
         * window and runs the pending continuation (if any).
         * @returns {undefined} No return value; the pending continuation is
         *     the only completion signal.
         */
        llm_settings_confirm(){
            const dlg = this.llm_settings_dlg;
            if(dlg.base_url.trim() == "" || dlg.key.trim() == "" || dlg.model.trim() == ""){
                this.$message({message: "Base URL, API key and model are all required.", center: true, showClose: true, type: "error"});
                return;
            }
            localStorage.setItem(pv_storage_key(LLM_SETTINGS_STORAGE_KEY), JSON.stringify({
                base_url: dlg.base_url.trim(), key: dlg.key.trim(), model: dlg.model.trim()}));
            dlg.show = false;
            const after = this._llm_settings_after;
            this._llm_settings_after = null;
            if(after != null) after();
        },
        /**
         * Open the Chat Agent settings window (Show Prompt / LLM Settings).
         * @returns {undefined} No return value.
         */
        chat_open_settings(){
            this.chat_agent.settings_dlg.show_prompt = false;
            this.chat_agent.settings_dlg.show = true;
            this.chat_ensure_system_prompt();
        },
        /**
         * Make sure the system prompt is loaded (fetched once from the
         * static assets) so Show Prompt and the LLM share one copy. The
         * prompt is the assistant's instructions followed by the TensorRT
         * optimization knowledge (curated from the Perf Agent's knowledge
         * base). A missing asset (404/500 error page) must NOT be stored as
         * the prompt, so each response status is checked before reading the
         * body.
         * @returns {undefined} No return value.
         */
        chat_ensure_system_prompt(){
            if(this.chat_agent.system_prompt != null) return;
            const load = (path)=>{
                return fetch(path).then((response)=>{
                    if(!response.ok) throw new Error("Failed to load " + path + ": " + response.status);
                    return response.text();
                });
            };
            Promise.all([load("/static/chat/system_prompt.md"), load("/static/chat/optimization_knowledge.md")])
                .then((parts)=>{this.chat_agent.system_prompt = parts.join("");})
                .catch(()=>{this.chat_agent.system_prompt = "You are the PerfView ONNX assistant.";});
        },
        /**
         * Re-theme the transcript charts (called by set_theme on switches).
         */
        chat_retheme_charts(){
            retheme_chat_charts(this.global_theme);
        },
        /**
         * Wheel handler of the sessions strip: vertical wheel deltas scroll
         * the strip horizontally (its scrollbar is hidden).
         * @param {WheelEvent} e - The wheel event on the strip.
         */
        chat_sessions_wheel(e){
            e.currentTarget.scrollLeft += (e.deltaY !== 0 ? e.deltaY : e.deltaX);
        },
        /**
         * Focus the chat input box (after the DOM updates).
         */
        chat_focus_input(){
            this.$nextTick(()=>{
                const input = document.getElementById("chat-agent-input");
                if(input != null) input.focus();
            });
        },
        /**
         * Open the chat panel: loads the system prompt and the view's
         * sessions, creating the first session when none exists; the input
         * box receives the focus.
         */
        chat_open_panel(){
            this.chat_agent.show = true;
            this.chat_focus_input();
            this.chat_update_selection_menu();
            this.chat_ensure_system_prompt();
            chat_api("/api/views/" + app.view_id + "/chat/sessions").then((data)=>{
                this.chat_agent.sessions = data.sessions;
                if(data.sessions.length == 0){
                    this.chat_new_session();
                }else if(this.chat_agent.current_session == null){
                    this.chat_switch_session(data.sessions[0].session_id);
                }
            }).catch((err)=>{
                this.$message({message: "Failed to load chat sessions: " + err.message, center: true, showClose: true, type: "error"});
            });
        },
        /**
         * Create a new chat session (UUID id) and switch to it.
         */
        chat_new_session(){
            const session_id = chat_uuid();
            chat_api("/api/views/" + app.view_id + "/chat/sessions/create",
                     {session_id: session_id, title: "New chat"}).then((session)=>{
                this.chat_agent.sessions.unshift(session);
                this.chat_agent.current_session = session_id;
                this.chat_agent.messages = [];
            }).catch((err)=>{
                this.$message({message: "Failed to create the chat session: " + err.message, center: true, showClose: true, type: "error"});
            });
        },
        /**
         * Switch the panel to another session and load its messages.
         * @param {string} session_id - Target session UUID.
         */
        chat_switch_session(session_id){
            this.chat_agent.current_session = session_id;
            // Returning to the session a run is working in: reattach its
            // LIVE message array instead of re-fetching a stale copy.
            if(this._chat_run != null && this._chat_run.session_id == session_id){
                this.chat_agent.messages = this._chat_run.messages;
                this.chat_scroll_to_bottom(true);
                return;
            }
            this.chat_agent.messages = [];
            chat_api("/api/views/" + app.view_id + "/chat/sessions/" + session_id + "/messages").then((data)=>{
                if(this.chat_agent.current_session == session_id)
                    this.chat_agent.messages = sanitize_chat_messages(data.messages);
                this.$nextTick(()=>{this.chat_scroll_to_bottom(true);});
            }).catch((err)=>{
                this.$message({message: "Failed to load the session: " + err.message, center: true, showClose: true, type: "error"});
            });
        },
        /**
         * Delete a session (confirmation first) and its messages.
         * @param {Object} session - Session record from the rail.
         */
        chat_delete_session(session){
            this.$confirm("Delete this chat session and all of its messages?", "Delete Session",
                          {confirmButtonText: "Delete", cancelButtonText: "Cancel", type: "warning"}).then(()=>{
                if(this._chat_run != null && this._chat_run.session_id == session.session_id)
                    this.chat_stop();
                chat_api("/api/views/" + app.view_id + "/chat/sessions/" + session.session_id + "/delete").then(()=>{
                    this.chat_agent.sessions = this.chat_agent.sessions.filter((s)=>{return s.session_id != session.session_id;});
                    if(this.chat_agent.current_session == session.session_id){
                        this.chat_agent.current_session = null;
                        this.chat_agent.messages = [];
                        if(this.chat_agent.sessions.length > 0)
                            this.chat_switch_session(this.chat_agent.sessions[0].session_id);
                        else
                            this.chat_new_session();
                    }
                }).catch((err)=>{
                    this.$message({message: "Failed to delete the session: " + err.message, center: true, showClose: true, type: "error"});
                });
            }).catch(()=>{});
        },
        /**
         * Persist one message to a session on the server. Appends are
         * SERIALIZED through a promise chain: concurrent posts could land
         * out of order in the database, corrupting the assistant/tool
         * message sequence on reload.
         * @param {Object} message - OpenAI-style message object.
         * @param {?string} session_id - Target session (defaults to the current one).
         * @returns {Promise<void>} Resolves when stored (errors are toasted).
         */
        chat_persist(message, session_id=null){
            const sid = session_id != null ? session_id : this.chat_agent.current_session;
            this._chat_persist_chain = (this._chat_persist_chain || Promise.resolve()).then(()=>{
                return chat_api("/api/views/" + app.view_id + "/chat/sessions/" + sid + "/messages/append",
                                {message: message});
            }).catch((err)=>{
                this.$message({message: "Failed to store the message: " + err.message, center: true, showClose: true, type: "warning"});
            });
            return this._chat_persist_chain;
        },
        /**
         * Send the input box content. When the agent is idle this starts the
         * streaming loop; when a run is in flight IN THIS SESSION it
         * interrupts it (the executing tool finishes, pending tool calls are
         * cancelled, the new message is inserted and the loop continues).
         * While a run works in ANOTHER session, sending here is rejected
         * with a hint - one run at a time. Several messages sent during one
         * run queue up and are inserted in send order.
         * @returns {Promise<undefined>} Resolves once the message is queued or
         *     the run it started has ended.
         */
        async chat_send(){
            this.chat_editor_sync();
            const text = this.chat_agent.input.trim();
            if(text == "") return;
            const config = this.llm_load_settings();
            if(config == null){ this.llm_open_settings(null); return; }
            if(this.chat_agent.current_session == null) return;

            if(this.chat_agent.streaming){
                if(this._chat_run == null || this._chat_run.session_id != this.chat_agent.current_session){
                    this.$message({message: "The agent is still working in another session - stop it or wait.", center: true, showClose: true, type: "warning"});
                    return;
                }
                this.chat_editor_clear();
                // Queue the message behind any earlier queued ones: they are
                // inserted, in send order, at the next message boundary
                // (OpenAI requires tool results to directly follow their
                // assistant message, so they cannot go in mid-block).
                this.chat_agent.pending_user_texts.push(text);
                this._chat_interrupt = true;
                if(this.chat_agent.abort_controller != null)
                    this.chat_agent.abort_controller.abort();
                this.chat_scroll_to_bottom(true);
                return;
            }
            this.chat_editor_clear();
            await this.chat_run_loop(config, [text]);
        },
        /**
         * Consume a pending interrupt inside the run loop: inserts every
         * queued user message, in send order, at this (safe) message boundary.
         * @param {Object} run - The run context {session_id, messages, push}.
         * @returns {boolean} True when an interrupt was pending.
         */
        chat_consume_interrupt(run){
            if(!this._chat_interrupt) return false;
            this._chat_interrupt = false;
            for(const text of this.chat_agent.pending_user_texts.splice(0)){
                run.push({role: "user", content: text});
                this.chat_maybe_title(text);
            }
            return true;
        },
        /**
         * The streaming agent loop, bound to the session it started in: the
         * user may switch sessions freely while it runs (updates keep going
         * to the captured message array and are persisted under the captured
         * session id). Streams a reply, executes its tool calls, repeats
         * until the model answers without tools. Interrupts (a new user
         * message in this session) reset the round budget and continue; the
         * Stop button ends the loop.
         * @param {Object} config - {base_url, key, model} from localStorage.
         * @param {Array<string>} user_texts - The user message(s) starting this
         *     run, in send order.
         * @returns {Promise<undefined>} Resolves when the run (and any run
         *     continuing a late-queued message) has ended.
         */
        async chat_run_loop(config, user_texts){
            const session_id = this.chat_agent.current_session;
            const messages = this.chat_agent.messages;
            const run = {
                session_id: session_id,
                messages: messages,
                /**
                 * Append a message to the run's session and persist it.
                 * @param {Object} message - OpenAI-style message object.
                 */
                push: (message)=>{
                    messages.push(message);
                    this.chat_persist(message, session_id);
                    // A user message is always a deliberate send - snap back
                    // to the bottom; agent/tool messages respect the sticky
                    // flag so reading history is never hijacked.
                    if(this.chat_agent.current_session == session_id)
                        this.chat_scroll_to_bottom(message.role === "user");
                },
            };
            this._chat_run = run;
            this.chat_agent.run_session = session_id;
            this.chat_agent.streaming = true;
            this._chat_interrupt = false;
            this._chat_stop = false;
            this.chat_agent.stream_text = "";
            for(const text of user_texts){
                run.push({role: "user", content: text});
                this.chat_maybe_title(text);
            }
            try{
                let rounds = 0;
                while(rounds < CHAT_MAX_TOOL_ROUNDS){
                    rounds += 1;
                    this.chat_agent.abort_controller = new AbortController();
                    let reply = null;
                    try{
                        const payload = [{role: "system", content: (this.chat_agent.system_prompt || "") + chat_runtime_context(app)},
                                         ...sanitize_chat_messages(messages.filter((m)=>{return m.role != "notice";}))];
                        reply = await chat_stream(config, payload, CHAT_TOOLS, (delta)=>{
                            this.chat_agent.stream_text += delta;
                            if(this.chat_agent.current_session == session_id) this.chat_scroll_to_bottom();
                        }, this.chat_agent.abort_controller.signal, (notice)=>{
                            // Retries are part of the conversation record: a
                            // display-only notice row (never sent to the LLM)
                            // shows the user the next attempt is coming.
                            run.push({role: "notice", content: notice});
                        });
                    }catch(err){
                        if(err.name != "AbortError") throw err;
                        // Aborted stream: keep the partial text, then either
                        // continue with the interrupting message or stop.
                        if(this.chat_agent.stream_text != "")
                            run.push({role: "assistant", content: this.chat_agent.stream_text});
                        this.chat_agent.stream_text = "";
                        if(this.chat_consume_interrupt(run)){ rounds = 0; continue; }
                        break;
                    }

                    const assistant_message = {role: "assistant", content: reply.content || ""};
                    if(reply.tool_calls.length > 0) assistant_message.tool_calls = reply.tool_calls;
                    this.chat_agent.stream_text = "";
                    run.push(assistant_message);
                    if(reply.tool_calls.length == 0){
                        if(this.chat_consume_interrupt(run)){ rounds = 0; continue; }
                        break;
                    }

                    for(const call of reply.tool_calls){
                        let result;
                        if(this._chat_interrupt || this._chat_stop){
                            // The user interrupted/stopped: pending calls are
                            // not executed - the tool result says so.
                            result = "cancelled by user";
                        }else{
                            try{
                                let args = {};
                                try{ args = JSON.parse(call.function.arguments || "{}"); }catch(err){ args = {}; }
                                result = await chat_execute_tool(app, call.function.name, args);
                            }catch(err){
                                result = "Tool error: " + err.message;
                            }
                        }
                        run.push({role: "tool", tool_call_id: call.id, content: chat_cap_tool_result(String(result))});
                    }
                    if(this._chat_stop) break;
                    if(this.chat_consume_interrupt(run)) rounds = 0;
                }
            }catch(err){
                run.push({role: "assistant", content: "(request failed: " + err.message + ")"});
            }finally{
                this.chat_agent.streaming = false;
                this.chat_agent.stream_text = "";
                this.chat_agent.abort_controller = null;
                this.chat_agent.run_session = null;
                this._chat_run = null;
                if(this.chat_agent.current_session == session_id) this.chat_scroll_to_bottom();
            }
            // An interrupt that landed during teardown still continues.
            if(this._chat_interrupt){
                this._chat_interrupt = false;
                const pending = this.chat_agent.pending_user_texts.splice(0);
                if(pending.length > 0 && this.chat_agent.current_session == session_id)
                    await this.chat_run_loop(config, pending);
            }
        },
        /**
         * Stop the run: aborts the in-flight LLM stream and cancels every
         * not-yet-executed tool call ("cancelled by user").
         */
        chat_stop(){
            this._chat_stop = true;
            if(this.chat_agent.abort_controller != null)
                this.chat_agent.abort_controller.abort();
        },
        /**
         * Auto-title a fresh session from its first user message.
         * @param {string} text - The first user message.
         */
        chat_maybe_title(text){
            const session = this.chat_agent.sessions.find((s)=>{return s.session_id == this.chat_agent.current_session;});
            if(session == null || session.title != "New chat") return;
            const title = text.slice(0, 40) + (text.length > 40 ? "..." : "");
            session.title = title;
            chat_api("/api/views/" + app.view_id + "/chat/sessions/" + session.session_id + "/rename",
                     {title: title}).catch(()=>{});
        },
        /**
         * Memoized transcript markdown renderer. The template calls this for
         * every message on every streamed chunk, so settled messages are
         * served from a module-level cache and only new text reaches
         * render_chat_markdown (which documents the math/markdown pipeline).
         * @param {string} text - Markdown source.
         * @returns {string} HTML string for v-html.
         */
        chat_markdown(text){
            const source = String(text || "");
            const cached = chat_markdown_cache.get(source);
            if(cached != null) return cached;
            const html = render_chat_markdown(source);
            if(chat_markdown_cache.size >= CHAT_MARKDOWN_CACHE_LIMIT)
                chat_markdown_cache.clear();
            chat_markdown_cache.set(source, html);
            return html;
        },
        /**
         * One-line label of an assistant message's tool calls for the chips.
         * @param {Object} call - Tool call object.
         * @returns {string} "name(arguments...)" truncated.
         */
        chat_tool_label(call){
            const args = String(call.function.arguments || "");
            return call.function.name + "(" + (args.length > 60 ? args.slice(0, 60) + "..." : args) + ")";
        },
        /**
         * Hover detail of a tool call: the actual code for run_js/run_python,
         * pretty-printed JSON arguments for everything else (raw string when
         * the arguments do not parse).
         * @param {Object} call - Tool call object.
         * @returns {string} Multi-line detail text.
         */
        chat_tool_detail(call){
            const raw = String(call.function.arguments || "");
            let args = null;
            try{ args = JSON.parse(raw); }catch(err){ args = null; }
            if(args != null && (call.function.name == "run_js" || call.function.name == "run_python")
               && typeof args.code == "string")
                return args.code;
            if(args != null){
                try{ return JSON.stringify(args, null, 2); }catch(err){ /* fall through */ }
            }
            return raw;
        },
        /**
         * Show the floating tool-call tooltip above the hovered chip
         * (fixed-positioned so the transcript's scroll clipping cannot cut
         * it off).
         * @param {Object} call - Tool call object of the chip.
         * @param {MouseEvent} e - The mouseenter event.
         */
        chat_tool_tip_show(call, e){
            const rect = e.currentTarget.getBoundingClientRect();
            this.chat_agent.tool_tip.text = this.chat_tool_detail(call);
            this.chat_agent.tool_tip.x = Math.max(8, Math.min(rect.left, window.innerWidth - 520));
            this.chat_agent.tool_tip.y = rect.top - 8;
            this.chat_agent.tool_tip.show = true;
        },
        /**
         * Hide the floating tool-call tooltip.
         */
        chat_tool_tip_hide(){
            this.chat_agent.tool_tip.show = false;
        },
        /**
         * Open the tool-call detail dialog for a chip: the tool name, its
         * formatted code/arguments and the matching execution result (the
         * tool message answering this call's id in the current session).
         * @param {Object} call - Tool call object of the chip.
         */
        chat_tool_call_click(call){
            const dlg = this.chat_agent.tool_call_dlg;
            dlg.name = call.function.name;
            dlg.call_id = call.id;
            dlg.is_code = call.function.name == "run_js" || call.function.name == "run_python";
            // Trim blank edge lines and strip the common indentation so the
            // code sits flush in the pre block.
            const lines = String(this.chat_tool_detail(call)).replace(/^\s*\n/, "").replace(/\s+$/, "").split("\n");
            let indent = Infinity;
            for(const line of lines){
                if(line.trim() == "") continue;
                indent = Math.min(indent, line.match(/^\s*/)[0].length);
            }
            dlg.args_text = lines.map((line)=>{return line.slice(indent === Infinity ? 0 : indent);}).join("\n");
            const result = this.chat_agent.messages.find((message)=>{
                return message.role == "tool" && message.tool_call_id == call.id;
            });
            let result_text = result != null ? String(result.content || "") : "(no result recorded)";
            // Structured results read better pretty-printed.
            try{
                const parsed = JSON.parse(result_text);
                if(parsed != null && typeof parsed == "object")
                    result_text = JSON.stringify(parsed, null, 2);
            }catch(err){ /* not JSON - show as-is */ }
            dlg.result_text = result_text.trim();
            this.chat_agent.tool_tip.show = false;
            dlg.show = true;
        },
        /**
         * Whether a message should be rendered in the transcript (tool
         * results and empty assistant tool-call shells are shown as chips).
         * @param {Object} message - OpenAI-style message.
         * @returns {boolean} True to render as a bubble.
         */
        chat_is_bubble(message){
            return (message.role == "user") ||
                   (message.role == "assistant" && String(message.content || "").trim() != "");
        },
        /**
         * Scroll the transcript to the bottom (after the DOM updates) and
         * materialize any new chart fences; a ResizeObserver keeps the
         * charts fitted when the panel is resized.
         *
         * STICKY behavior: auto-scroll only while the user is already within
         * a small band of the bottom. Scrolling up to read history turns the
         * following off (tracked by a scroll listener); dragging back to the
         * bottom turns it on again.
         * @param {boolean} [force=false] - Jump to the bottom regardless and
         *     re-enable following (used when switching sessions or sending).
         */
        chat_scroll_to_bottom(force){
            if(force === true) this._chat_stick_to_bottom = true;
            this.$nextTick(()=>{
                const el = document.getElementById("chat-agent-transcript");
                if(el == null) return;
                if(this._chat_scroll_hooked == null){
                    this._chat_scroll_hooked = true;
                    this._chat_stick_to_bottom = true;
                    // Fires for BOTH user scrolls and our own scrollTop
                    // writes; the latter land at the bottom, so the flag
                    // naturally stays true while following.
                    el.addEventListener("scroll", ()=>{
                        const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
                        this._chat_stick_to_bottom = distance < 30;
                    });
                }
                render_chat_charts(this.global_theme);
                if(this._chat_stick_to_bottom === false) return;
                el.scrollTop = el.scrollHeight;
                if(this._chat_chart_observer == null && window.ResizeObserver != null){
                    this._chat_chart_observer = new ResizeObserver(()=>{
                        for(const entry of chat_chart_instances){
                            try{ entry.chart.resize(); }catch(err){ /* disposed charts are skipped */ }
                        }
                    });
                    this._chat_chart_observer.observe(el);
                }
            });
        },
        /**
         * Render a user message (or the pending bubble) with node chips.
         * @param {string} content - The message content.
         * @returns {string} HTML for v-html.
         */
        chat_user_html(content){
            return render_user_message_html(content);
        },
        /**
         * The chat editor element (contenteditable div).
         * @returns {?HTMLElement} The editor, or null before mount.
         */
        chat_editor_el(){
            return document.getElementById("chat-agent-input");
        },
        /**
         * Mirror the editor's serialized content into chat_agent.input
         * (drives the send button state and the send flow).
         */
        chat_editor_sync(){
            const editor = this.chat_editor_el();
            this.chat_agent.input = editor != null ? serialize_chat_editor(editor) : "";
        },
        /**
         * Clear the editor and its mirror.
         */
        chat_editor_clear(){
            const editor = this.chat_editor_el();
            if(editor != null) editor.innerHTML = "";
            this.chat_agent.input = "";
        },
        /**
         * A collapsed caret range INSIDE the editor: the current selection
         * when it lives there, else a caret at the editor's end.
         * @returns {?Range} The range, or null before mount.
         */
        chat_editor_caret(){
            const editor = this.chat_editor_el();
            if(editor == null) return null;
            const selection = window.getSelection();
            if(selection != null && selection.rangeCount > 0){
                const range = selection.getRangeAt(0);
                if(editor.contains(range.startContainer)) return range;
            }
            const range = document.createRange();
            range.selectNodeContents(editor);
            range.collapse(false);
            return range;
        },
        /**
         * Place the browser caret at (after) the given range position.
         * @param {Range} range - Collapsed range to activate.
         */
        chat_editor_set_caret(range){
            const selection = window.getSelection();
            selection.removeAllRanges();
            selection.addRange(range);
        },
        /**
         * Insert a node chip for the given ids at the caret, followed by a
         * space, and focus the editor.
         * @param {Array<number>} ids - 1-based node ids.
         */
        chat_editor_insert_chip(ids){
            const editor = this.chat_editor_el();
            if(editor == null) return;
            editor.focus();
            const range = this.chat_editor_caret();
            range.deleteContents();
            const chip = make_node_chip(app, ids, ()=>{this.chat_editor_sync();});
            range.insertNode(chip);
            const space = document.createTextNode("\u00A0");
            chip.after(space);
            range.setStartAfter(space);
            range.collapse(true);
            this.chat_editor_set_caret(range);
            this.chat_editor_sync();
        },
        /**
         * Backspace/Delete next to a chip removes the WHOLE chip (never a
         * half): finds the atomic neighbor of a collapsed caret and takes
         * over the deletion.
         * @param {KeyboardEvent} e - The keydown event.
         * @returns {boolean} True when the event was fully handled.
         */
        chat_editor_handle_atomic_delete(e){
            if(e.key !== "Backspace" && e.key !== "Delete") return false;
            const editor = this.chat_editor_el();
            const selection = window.getSelection();
            if(editor == null || selection == null || selection.rangeCount === 0 || !selection.isCollapsed) return false;
            const range = selection.getRangeAt(0);
            if(!editor.contains(range.startContainer)) return false;
            const backward = e.key === "Backspace";
            let neighbor = null;
            const container = range.startContainer;
            if(container.nodeType === 3){
                const inside = backward ? range.startOffset > 0 : range.startOffset < container.textContent.length;
                if(inside) return false;
                neighbor = backward ? container.previousSibling : container.nextSibling;
            }else{
                neighbor = backward ? container.childNodes[range.startOffset - 1] : container.childNodes[range.startOffset];
            }
            if(neighbor == null || neighbor.nodeType !== 1 || !neighbor.classList.contains("chat-node-chip")) return false;
            e.preventDefault();
            neighbor.remove();
            this.chat_editor_sync();
            return true;
        },
        /**
         * Copy/cut inside the editor writes the SERIALIZED selection to the
         * clipboard (chips become their tags), so pasting back rebuilds the
         * chips and pasting elsewhere yields meaningful text.
         * @param {ClipboardEvent} e - The copy or cut event.
         * @param {boolean} is_cut - True to also delete the selection.
         */
        chat_editor_copy(e, is_cut=false){
            const editor = this.chat_editor_el();
            const selection = window.getSelection();
            if(editor == null || selection == null || selection.rangeCount === 0 || selection.isCollapsed) return;
            const range = selection.getRangeAt(0);
            if(!editor.contains(range.commonAncestorContainer)) return;
            e.preventDefault();
            e.clipboardData.setData("text/plain", serialize_chat_editor(range.cloneContents()));
            if(is_cut){
                range.deleteContents();
                this.chat_editor_sync();
            }
        },
        /**
         * Cut handler: serialized copy plus deletion.
         * @param {ClipboardEvent} e - The cut event.
         */
        chat_editor_cut(e){
            this.chat_editor_copy(e, true);
        },
        /**
         * Paste handler: always plain text; <selected_node_ids> tags in the
         * pasted text turn back into chips.
         * @param {ClipboardEvent} e - The paste event.
         */
        chat_editor_paste(e){
            e.preventDefault();
            const text = e.clipboardData != null ? e.clipboardData.getData("text/plain") : "";
            if(text === "") return;
            const range = this.chat_editor_caret();
            if(range == null) return;
            insert_serialized_at_range(app, range, text, ()=>{this.chat_editor_sync();});
            this.chat_editor_set_caret(range);
            this.chat_editor_sync();
        },
        /**
         * Selection changed on the graph: show the floating "add to current
         * session" menu near the last pointer position while nodes are
         * selected, hide it when the selection empties.
         */
        /**
         * Show the "Add to current session" menu at an explicit position -
         * used by the node RIGHT-CLICK gesture. Unlike the passive
         * selection-end popup, this works even while the chat panel is
         * closed (adding the chip opens the panel first).
         * @param {number} x - Pointer clientX.
         * @param {number} y - Pointer clientY.
         */
        chat_show_selection_menu(x, y){
            const menu = this.chat_selection_menu;
            if(app.selected_nodes.length === 0){
                menu.show = false;
                return;
            }
            const element = document.getElementById("chat-selection-menu");
            if(element != null && element.parentElement !== document.body)
                document.body.appendChild(element);
            menu.count = app.selected_nodes.length;
            menu.x = Math.max(8, Math.min(x + 6, window.innerWidth - 240));
            menu.y = Math.max(8, Math.min(y + 6, window.innerHeight - 48));
            menu.show = true;
        },
        chat_update_selection_menu(){
            const menu = this.chat_selection_menu;
            // Only offered while the chat panel is open and nodes are selected.
            if(!this.chat_agent.show || app.selected_nodes.length === 0){
                menu.show = false;
                return;
            }
            // Only a MOUSE gesture made ON THE GRAPH pops the menu:
            // selections driven by hotkeys, the chat agent's select tool or
            // clicks inside the chat messages (pv:// links, sent chips) must
            // not surface it.
            if(!chat_last_pointer.on_graph ||
               chat_last_pointer.time == null || performance.now() - chat_last_pointer.time > 800){
                menu.show = false;
                return;
            }
            // position:fixed breaks under transformed ancestors - the menu
            // must live directly under <body>.
            const element = document.getElementById("chat-selection-menu");
            if(element != null && element.parentElement !== document.body)
                document.body.appendChild(element);
            menu.count = app.selected_nodes.length;
            menu.x = Math.max(8, Math.min(chat_last_pointer.x + 20, window.innerWidth - 240));
            menu.y = Math.max(8, Math.min(chat_last_pointer.y + 20, window.innerHeight - 48));
            menu.show = true;
        },
        /**
         * Floating menu action: insert the current selection as a chip at
         * the chat input's caret, opening the panel first when needed.
         */
        chat_add_selection_to_session(){
            const ids = app.selected_nodes.map((node)=>{return node.raw.idd;});
            if(ids.length === 0) return;
            this.chat_selection_menu.show = false;
            // The right-click menu works while the panel is closed - open it
            // so the inserted chip is actually visible.
            if(!this.chat_agent.show) this.chat_agent_click();
            this.$nextTick(()=>{this.chat_editor_insert_chip(ids);});
        },
        /**
         * Track the start of an IME composition on the chat input.
         */
        chat_composition_start(){
            this._chat_composing = true;
        },
        /**
         * Track the end of an IME composition; the timestamp guards against
         * Safari, where compositionend fires BEFORE the confirming Enter's
         * keydown (which then reports isComposing = false).
         */
        chat_composition_end(){
            this._chat_composing = false;
            this._chat_composition_ended_at = Date.now();
        },
        /**
         * Enter sends, Shift+Enter inserts a newline. An Enter that confirms
         * an IME composition must NOT send - detected via isComposing, the
         * legacy keyCode 229, or a compositionend within the last 100ms
         * (Safari's event order).
         * @param {KeyboardEvent} e - Keydown event of the input textarea.
         */
        chat_input_keydown(e){
            if(e.isComposing || e.keyCode == 229 || this._chat_composing) return;
            if(this._chat_composition_ended_at != null && Date.now() - this._chat_composition_ended_at < 100) return;
            if(this.chat_editor_handle_atomic_delete(e)) return;
            if(e.key == "Enter" && !e.shiftKey){
                e.preventDefault();
                this.chat_send();
                return;
            }
            if(e.key == "Enter" && e.shiftKey){
                // Deterministic soft line break in the contenteditable.
                e.preventDefault();
                const range = this.chat_editor_caret();
                if(range == null) return;
                range.deleteContents();
                const br = document.createElement("br");
                range.insertNode(br);
                range.setStartAfter(br);
                range.collapse(true);
                this.chat_editor_set_caret(range);
                this.chat_editor_sync();
            }
        },
    };
}
