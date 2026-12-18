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

// The subgraph code editor, profiling pipelines and platforms.
// Vue methods factory: `app` is the ONNXRender instance; `this` is the Vue vm.

// The example platform the Profiling dialog shows while this browser has no
// platform of its own. It is a TEMPLATE with placeholder credentials
// (192.168.0.100, nvidia/nvidia): it lives in memory only and is never
// persisted as a saved platform until the user edits its script - otherwise
// consumers of the saved platforms (the Chat Agent's run_profiling) would
// treat the placeholder board as a real one.
const PROFILING_PLATFORM_TEMPLATE = Object.freeze({
    name: "example",
    code: [
        "# WORKDIR /tmp/__profiling_{TIME_NOW}",
        "# HOSTIP 192.168.0.100",
        "# HOSTUSER nvidia",
        "# HOSTPASSWD nvidia",
        "# TREX_VIEW outputs/layer_info.json outputs/profile.json",
        "# SETNAME example",
        "",
        "export LD_LIBRARY_PATH=/path/to/TensorRT/lib:${LD_LIBRARY_PATH}",
        "",
        "/path/to/TensorRT/bin/trtexec --onnx=inputs/model.onnx --profilingVerbosity=detailed --useCudaGraph --stronglyTyped --separateProfileRun \\",
        "    --exportLayerInfo=outputs/layer_info.json --verbose --exportProfile=outputs/profile.json"
    ].join("\n"),
});

/**
 * Whether a platform entry is the untouched example template (placeholder
 * credentials) rather than a platform the user configured.
 * @param {{code: string}} platform - Platform entry (name + script code).
 * @returns {boolean} True when its script is exactly the template script.
 */
function is_profiling_platform_template(platform){
    return platform != null && platform.code == PROFILING_PLATFORM_TEMPLATE.code;
}

/**
 * The profiling platforms SAVED in this browser - the single reader of the
 * "profiling_script.config" localStorage entry. Untouched example templates
 * (including ones persisted by older builds) are never reported, so every
 * consumer sees only platforms the user actually configured.
 * @returns {{current_platform: ?string, platforms: Array<{name: string, code: string}>}}
 *     The saved platforms; current_platform names one of them (null when none).
 */
export function load_saved_profiling_platforms(){
    let config = null;
    try{
        config = JSON.parse(localStorage.getItem(pv_storage_key("profiling_script.config")) || "null");
    }catch(err){
        config = null;
    }
    const platforms = (config != null && Array.isArray(config.platforms) ? config.platforms : [])
        .filter((p)=>p != null && typeof p.name == "string" && typeof p.code == "string"
                     && !is_profiling_platform_template(p))
        .map((p)=>{return {name: p.name, code: p.code};});
    let current = config != null ? config.current_platform : null;
    if(!platforms.some((p)=>p.name == current))
        current = platforms.length > 0 ? platforms[0].name : null;
    return {current_platform: current, platforms: platforms};
}

/**
 * Persist the profiling platforms - the single writer of the
 * "profiling_script.config" localStorage entry. Untouched example templates
 * are dropped; with nothing left the entry is removed entirely.
 * @param {?string} current_name - Name of the platform selected in the editor.
 * @param {Array<{name: string, code: string}>} platforms - All platform entries shown in the editor.
 * @returns {void}
 */
function store_saved_profiling_platforms(current_name, platforms){
    const saved = platforms.filter((p)=>!is_profiling_platform_template(p))
                           .map((p)=>{return {name: p.name, code: p.code};});
    const key = pv_storage_key("profiling_script.config");
    if(saved.length == 0){
        localStorage.removeItem(key);
        return;
    }
    const current = saved.some((p)=>p.name == current_name) ? current_name : saved[0].name;
    localStorage.setItem(key, JSON.stringify({current_platform: current, platforms: saved}));
}

/**
 * Factory that builds the Vue methods for the subgraph code editor panel:
 * Monaco editing, subgraph preview rendering, and profiling pipeline/platform management.
 * @param {ONNXRender} app - The ONNXRender instance (provides view_id, layout and display helpers).
 * @returns {Object} Map of method names to functions to merge into the Vue component's methods.
 */
export function subgraph_editor_methods(app){
    return {
            /**
             * Download button of the extract-subgraph dialog: opens the extracted subgraph's file URL in a new browser tab.
             */
            download_selected_subgraph(){
                window.open(this.extract_subgraph_dlg.file_url, "_blank");
            },
            /**
             * Copy-URL button of the extract-subgraph dialog: copies the absolute URL of the extracted subgraph file to the clipboard.
             */
            copy_selected_subgraph_url(){
                this.copy_content(location.origin + this.extract_subgraph_dlg.file_url, "The subgraph URL has been copied.");
            },
            /**
             * Copy-wget button of the extract-subgraph dialog: copies the prepared wget command to the clipboard.
             */
            copy_selected_subgraph_wget_cmd(){
                this.copy_content(this.extract_subgraph_dlg.wget_cmd, "The wget CMD has been copied.");
            },
            /**
             * Menu action: POSTs to /api/views/<view_id>/subgraphs/extract under a fullscreen
             * loading overlay; on success opens the returned file URL in a new tab, otherwise shows an error message.
             */
            extract_subgraphs_basedon_layerinfo(){
                const _this = this;
                this.loadingInstance = window.ELEMENT.Loading.service({ fullscreen: true, text: "Extracting subgraphs for view " + app.view_id + ". This process may take several tens of seconds. Please wait." });

                var xhr = new XMLHttpRequest();
                xhr.open('POST', '/api/views/' + app.view_id + '/subgraphs/extract', true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                /**
                 * XHR load handler: closes the loading overlay, then opens the extracted file URL
                 * in a new tab on success or shows an error message on failure.
                 * @param {ProgressEvent} e - XHR load event (unused).
                 */
                xhr.onload = function (e) {
                    _this.loadingInstance.close();
                    if (xhr.status == 200) {
                        const resp = JSON.parse(xhr.responseText);
                        if(resp.status != "ok"){
                            _this.$message({
                                message: 'Failed to run extract subgraphs, error: ' + resp.message,
                                center: true,
                                type: "error"
                            });
                            return;
                        }
                        window.open(resp.data.file_url, "_blank");
                    }else{
                        _this.$message({
                            message: 'Failed to run extract subgraphs, error: ' + xhr.responseText,
                            center: true,
                            type: "error"
                        });
                    }
                };
                /**
                 * XHR error handler: closes the loading overlay.
                 * @param {ProgressEvent} e - XHR error event (unused).
                 */
                xhr.onerror = function (e){
                    _this.loadingInstance.close();
                };
                xhr.send();
            },
            /**
             * Clears the current preview selection: removes the highlight CSS classes from selected
             * nodes and edges, clears the Monaco editor decorations, and empties both selection arrays.
             */
            subgraph_preview_clean_focused(){
                for(const node of this.subgraph_preview_dlg.selected_nodes)
                    node.element.classList.remove("g-node-focused-highlight");
                
                for(const edge of this.subgraph_preview_dlg.selected_edges)
                    edge.line_element.classList.remove("g-node-link-highlight");
                
                if(this.subgraph_preview_dlg.editor_decorations)
                    this.subgraph_preview_dlg.editor_decorations.clear();

                this.subgraph_preview_dlg.selected_nodes = [];
                this.subgraph_preview_dlg.selected_edges = [];
            },
            /**
             * Highlights the code mapped to the currently selected preview nodes (delegates to subgraph_preview_highlight_selected_code).
             */
            subgraph_preview_highlight_selected_nodes_code() {
                this.subgraph_preview_highlight_selected_code();
            },
            /**
             * Highlights the code mapped to the currently selected preview edges (delegates to subgraph_preview_highlight_selected_code).
             */
            subgraph_preview_highlight_selected_edges_code() {
                this.subgraph_preview_highlight_selected_code();
            },
            /**
             * Collects the code ranges mapped to the currently selected nodes (by idd) and edges (by name)
             * from subgraph_preview_code_metas, sets Monaco inline decorations for them, and reveals the
             * first range. Sets _subgraph_sync_lock until the next animation frame to suppress cursor-sync feedback.
             */
            subgraph_preview_highlight_selected_code() {
                if (this.subgraph_preview_dlg.editor == null) return;
                if (this.subgraph_preview_code_metas == null) return;
                const all_ranges = [];

                const nodes = this.subgraph_preview_dlg.selected_nodes || [];
                for (const node of nodes) {
                    const idd = node.raw ? node.raw.idd : null;
                    if (idd == null) continue;
                    if (this.subgraph_preview_code_metas.nodes_code_mapping &&
                        this.subgraph_preview_code_metas.nodes_code_mapping[idd] != null) {
                        all_ranges.push(this.subgraph_preview_code_metas.nodes_code_mapping[idd]);
                    }
                }

                const edges = this.subgraph_preview_dlg.selected_edges || [];
                for (const edge of edges) {
                    if (edge.name != null && this.subgraph_preview_code_metas.vars_code_mapping[edge.name] != null) {
                        const ranges = this.subgraph_preview_code_metas.vars_code_mapping[edge.name];
                        for (const r of ranges) {
                            all_ranges.push(r);
                        }
                    }
                }

                this._subgraph_sync_lock = true;
                this.subgraph_preview_dlg.editor_decorations.clear();
                if (all_ranges.length > 0) {
                    const highlight_ranges = all_ranges.map(r => ({
                        range: new monaco.Range(r[0] + 1, r[1] + 1, r[2] + 1, r[3] + 1),
                        options: { isWholeLine: false, inlineClassName: 'highlight-code-line' }
                    }));
                    this.subgraph_preview_dlg.editor_decorations.set(highlight_ranges);
                    this.subgraph_preview_dlg.editor.revealLineInCenter(all_ranges[0][0] + 1);
                }
                const _this = this;
                requestAnimationFrame(() => { _this._subgraph_sync_lock = false; });
            },
            /**
             * Applies Monaco inline highlight decorations for the given code ranges and reveals the first one.
             * Sets _subgraph_sync_lock until the next animation frame to suppress cursor-sync feedback.
             * @param {?Array<Array<number>>} code_ranges - Iterable of 0-based [startLine, startCol, endLine, endCol] ranges; non-iterable values are treated as empty.
             */
            subgraph_preview_highlight_code(code_ranges) {
                if (this.subgraph_preview_dlg.editor == null) return;
                if (code_ranges == null || typeof code_ranges[Symbol.iterator] !== 'function') {
                    code_ranges = [];
                }
                this._subgraph_sync_lock = true;
                var highlight_ranges = [];
                for (const range of code_ranges) {
                    highlight_ranges.push({
                        range: new monaco.Range(range[0] + 1, range[1] + 1, range[2] + 1, range[3] + 1),
                        options: {
                            isWholeLine: false,
                            inlineClassName: 'highlight-code-line'
                        }
                    });
                }
                this.subgraph_preview_dlg.editor_decorations.set(highlight_ranges);
                if (code_ranges.length > 0) {
                    this.subgraph_preview_dlg.editor.revealLineInCenter(code_ranges[0][0] + 1);
                }
                const _this = this;
                requestAnimationFrame(() => { _this._subgraph_sync_lock = false; });
            },
            /**
             * Highlights the preview nodes/edges whose mapped code ranges overlap the given editor selection
             * and smooth-scrolls the preview to the first match; clears any previous highlight first.
             * @param {Array<number>} code_range - 1-based Monaco selection [startLine, startCol, endLine, endCol].
             */
            subgraph_preview_highlight_nodes_and_edges(code_range) {
                this.subgraph_preview_clean_focused();
                if (this.subgraph_preview_code_metas == null) return;
                // Edited-but-not-yet-recompiled code: the line mappings are
                // stale and would locate the WRONG node - wait for the
                // compile to finish (it re-locates the cursor itself).
                if (this._subgraph_code_dirty) return;
                const start = code_range[0] * 10000 + code_range[1];
                const end = code_range[2] * 10000 + code_range[3];
                const objs_to_highlight = this.subgraph_preview_code_metas.code_obj_pairs.filter((pair) => {
                    const obj_start = (pair[0][0] + 1) * 10000 + pair[0][1] + 1;
                    const obj_end = (pair[0][2] + 1) * 10000 + pair[0][3] + 1;
                    if (start == end) {
                        return obj_start <= start && obj_end >= end;
                    }
                    else {
                        return Math.min(obj_end, end) > Math.max(obj_start, start);
                    }
                }).map((pair) => {
                    return pair[1];
                });
                const select_nodes = [];
                const select_edges = [];
                for (const obj of objs_to_highlight) {
                    if (obj.type == "node") {
                        if (this.subgraph_preview_nodes_mapping[obj.node_idd] != null)
                            select_nodes.push(this.subgraph_preview_nodes_mapping[obj.node_idd]);
                    } else if (obj.type == "variable") {
                        if (this.subgraph_preview_edges_mapping[obj.name] != null) {
                            for(const mapped_edge of this.subgraph_preview_edges_mapping[obj.name])
                                select_edges.push(mapped_edge);
                        }
                    }
                }

                this.subgraph_preview_dlg.selected_nodes = select_nodes;
                if (select_nodes.length > 0) {
                    for (const node of select_nodes)
                        node.element.classList.add("g-node-focused-highlight");
                    const node = select_nodes[0];
                    this.subgraph_preview_scroll_to_point(node.x, node.y);
                }

                this.subgraph_preview_dlg.selected_edges = select_edges;
                if (select_edges.length > 0) {
                    for (const edge of select_edges)
                        edge.line_element.classList.add("g-node-link-highlight");

                    if (select_nodes.length == 0) {
                        const edge = select_edges[0];
                        this.subgraph_preview_scroll_to_point(edge.x, edge.y);
                    }
                }
            },
            /**
             * Smooth-scroll the preview so a LAYOUT point (node/edge center,
             * before render padding) lands near the viewport center. Accounts
             * for the render padding, the current zoom scale and the svg's
             * centering offset inside the scroll container - the old direct
             * node.x/node.y scroll missed all three and landed off-target.
             * @param {number} layout_x - Layout-space x (node.x / edge.x).
             * @param {number} layout_y - Layout-space y (node.y / edge.y).
             */
            subgraph_preview_scroll_to_point(layout_x, layout_y) {
                const container = this.$refs.subgraph_preview_div;
                const screen = this.$refs.subgraph_preview_dlg_container;
                const content = this._subgraph_preview_content;
                if (container == null || screen == null || content == null) return;
                const zoom = this._subgraph_preview_zoom || 1.0;
                const c_rect = container.getBoundingClientRect();
                const s_rect = screen.getBoundingClientRect();
                // The svg's origin in the container's scroll space (it is
                // horizontally centered when narrower than the pane).
                const origin_x = s_rect.left - c_rect.left + container.scrollLeft;
                const origin_y = s_rect.top - c_rect.top + container.scrollTop;
                const target_x = origin_x + (layout_x + content.px) * zoom;
                const target_y = origin_y + (layout_y + content.py) * zoom;
                container.scrollTo({
                    left: target_x - c_rect.width * 0.5,
                    top: target_y - c_rect.height * 0.35,
                    behavior: "smooth"
                });
            },
            /**
             * Click handler for the profiling result tabs; currently a no-op placeholder.
             * @param {?string} tab_name - Name of the clicked tab (unused).
             */
            /**
             * Close (x) handler for a code tab: after user confirmation, deletes the tab server-side
             * via /api/views/<view_id>/subgraph/tabs/delete, removes it locally (switching the editor to the
             * previous tab if the closed one was current), recompiles, and shows a success message.
             * @param {string} tab_name - Name of the tab being closed.
             */
            /**
             * Make an el-tabs strip scroll horizontally with the mouse wheel:
             * when the tabs overflow, wheel deltas move Element-UI's internal
             * TabNav offset directly (clamped to the scrollable range), so the
             * user is not limited to clicking the tiny prev/next arrows.
             * Hooked once per tabs component (marked on the vm).
             * @param {string} tabs_ref - $refs key of the el-tabs component.
             */
            hook_tabs_wheel_scroll(tabs_ref) {
                if (this._tabs_wheel_hooked == null) this._tabs_wheel_hooked = {};
                if (this._tabs_wheel_hooked[tabs_ref]) return;
                const tabs = this.$refs[tabs_ref];
                if (tabs == null || tabs.$el == null) return;
                const nav_scroll = tabs.$el.querySelector(".el-tabs__nav-scroll");
                if (nav_scroll == null || typeof nav_scroll.addEventListener != "function") return;
                this._tabs_wheel_hooked[tabs_ref] = true;
                nav_scroll.addEventListener("wheel", (e) => {
                    const nav = tabs.$refs.nav;
                    if (nav == null || !nav.scrollable) return;
                    e.preventDefault();
                    const container_width = nav.$refs.navScroll.offsetWidth;
                    const nav_width = nav.$refs.nav.offsetWidth;
                    const max_offset = Math.max(0, nav_width - container_width);
                    const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
                    nav.navOffset = Math.min(Math.max(nav.navOffset + delta, 0), max_offset);
                }, { passive: false });
            },
            /**
             * Tab-strip click handler (el-tabs passes the pane component):
             * switches the editor to the clicked code tab by name.
             * @param {Object} pane - The clicked el-tab-pane component (pane.name is the tab name).
             */
            subgraph_code_tab_bar_click(pane) {
                this.subgraph_preview_dlg_code_tab_click(pane.name);
            },
            subgraph_preview_dlg_code_tab_close(tab_name) {
                this.$confirm('Delete tab [' + tab_name + "]?", 'Warning', {
                    confirmButtonText: 'OK',
                    cancelButtonText: 'Cancel',
                    type: 'warning'
                }).then(() => {
                    this.query("/api/views/" + app.view_id + "/subgraph/tabs/delete", { "name": tab_name }, null, () => {
                        for (let i = 0; i < this.subgraph_preview_dlg.code_tabs.length; ++i) {
                            const tab = this.subgraph_preview_dlg.code_tabs[i];
                            if (tab.name == tab_name) {
                                if (tab_name == this.subgraph_preview_dlg.current_code_tab.name) {
                                    this.subgraph_preview_dlg.current_code_tab = this.subgraph_preview_dlg.code_tabs[i - 1];
                                    if (this.subgraph_preview_dlg.editor != null) {
                                        this.subgraph_preview_dlg.editor.setValue(this.subgraph_preview_dlg.current_code_tab.code);
                                    }
                                }
                                this.subgraph_preview_dlg.code_tabs.splice(i, 1);
                                break;
                            }
                        }
                        this.subgraph_preview_compile_current_code();
                        this.$message({
                            type: 'success',
                            message: 'Delete completed.'
                        });
                    });
                });
            },
            /**
             * Click handler for the code tabs: activates the tab with the given name, loads its code
             * into the Monaco editor, refreshes the profiling content and recompiles. With a null
             * name it only recompiles the current tab's code.
             * @param {?string} tab_name - Name of the clicked tab, or null to recompile only.
             */
            subgraph_preview_dlg_code_tab_click(tab_name = null) {
                if (tab_name == null) {
                    this.subgraph_preview_compile_current_code();
                    return;
                }
                for (const tab of this.subgraph_preview_dlg.code_tabs) {
                    if (tab.name == tab_name) {
                        this.subgraph_preview_dlg.current_code_tab = tab;
                        if (this.subgraph_preview_dlg.editor != null) {
                            this.subgraph_preview_dlg.editor.setValue(this.subgraph_preview_dlg.current_code_tab.code);
                        }
                        // this.subgraph_preview_dlg.current_profiling_tab = "ONNX View";
                        this.refresh_profiling_content();
                        this.subgraph_preview_compile_current_code();
                        break;
                    }
                }
            },
            /**
             * Change handler for the auto-compile checkbox: when enabled, compiles the current code on the next tick.
             */
            subgraph_preview_compile_auto_compile_change(){
                this.$nextTick(()=>{
                    if(this.subgraph_preview_dlg.auto_compile)
                        this.subgraph_preview_compile_current_code();
                });
            },
            /**
             * Compiles the current code tab: splits its code into lines and submits it via setup_subgraph_view.
             * @param {?Function} callback - Invoked when the compile request completes (success or failure).
             */
            subgraph_preview_compile_current_code(callback=null){
                const lines = this.subgraph_preview_dlg.current_code_tab.code.split("\n");
                this.setup_subgraph_view(lines, this.subgraph_preview_dlg.current_code_tab.name, callback);
            },
            /**
             * Renders a compiled graph into the preview SVG: computes attribute display strings, lays the
             * network out via app.network_layout, draws all nodes and edges, resizes the SVG to fit, and
             * stores the code metas plus node/edge lookup maps; resets the node/edge selection.
             * @param {Object} graph - Compiled model graph with a node array (incl. attrs) and optional tensor_info.
             * @param {Object} code_metas - Code-to-object mappings (nodes_code_mapping, vars_code_mapping, code_obj_pairs).
             */
            render_subgraph_view(graph, code_metas){
                for(const node of graph.node){
                    for(const attr of node.attrs){
                        attr.value_show = app.convert_to_display_string(attr, node);
                    }
                }

                const tensor_info_map = {};
                if(graph.tensor_info != null){
                    for(const info of graph.tensor_info){
                        tensor_info_map[info.name] = info;
                    }
                }
                const layout_info = app.network_layout(graph, tensor_info_map, true);
                const screen = this.$refs.subgraph_preview_dlg_container;
                screen.replaceChildren();
                let max_x = 0;
                let max_y = 0;
                const px = 100;
                const py = 100;

                for(const node of layout_info.nodes){
                    node.raw.profiles = [];
                    node.raw.profiles_compared = [];
                    this.draw_node(screen, node, px, py);
                    max_x = Math.max(max_x, node.x + node.width * 0.5);
                    max_y = Math.max(max_y, node.y + node.height * 0.5);
                }

                const content_width = max_x + px * 2 + 100;
                const content_height = max_y + py * 2;
                screen.setAttribute("width", content_width);
                screen.setAttribute("height", content_height);
                // Fixed viewBox + scaled width/height is the same zoom model
                // the main viewer uses; every re-render starts at 1:1.
                screen.setAttribute("viewBox", "0 0 " + content_width + " " + content_height);
                this._subgraph_preview_content = {width: content_width, height: content_height, px: px, py: py};
                this._subgraph_preview_zoom = 1.0;

                this.subgraph_preview_code_metas = code_metas;
                this.subgraph_preview_nodes = layout_info.nodes;
                this.subgraph_preview_edges = layout_info.edges;
                // node_mapping: node_mapping, nodes_by_output: nodes_by_output, nodes_by_input: nodes_by_input
                this.subgraph_preview_nodes_mapping = layout_info.node_mapping;
                this.subgraph_preview_dlg.selected_edges = [];
                this.subgraph_preview_dlg.selected_nodes = [];

                const edge_mapping = {};
                for(const edge of layout_info.edges){
                    this.draw_link(screen, edge, px, py);

                    if(edge_mapping[edge.name] == null){
                        edge_mapping[edge.name] = [];
                    }
                    edge_mapping[edge.name].push(edge);
                }
                this.subgraph_preview_edges_mapping = edge_mapping;
                this._subgraph_code_dirty = false;
                this.$nextTick(()=>{
                    this.subgraph_minimap_render();
                    // Re-locate the cursor with the FRESH mappings so an
                    // edit-recompile lands on the node under the caret.
                    const editor = this.subgraph_preview_dlg.editor;
                    if(editor != null && !this._subgraph_sync_lock){
                        const selection = editor.getSelection();
                        if(selection != null)
                            this.subgraph_preview_highlight_nodes_and_edges(
                                [selection.startLineNumber, selection.startColumn,
                                 selection.endLineNumber, selection.endColumn]);
                    }
                });
            },
            /**
             * Debounced (1s) compile: POSTs the code to /api/views/<view_id>/subgraph/execute and, on success,
             * renders the returned model and shows its console output; on failure shows the error
             * message and traceback in the running-output element.
             * @param {Array<string>} code_lines - Source code split into lines.
             * @param {string} name - Name of the code tab being compiled.
             * @param {?Function} callback - Invoked when the request completes (any outcome).
             */
            setup_subgraph_view(code_lines, name, callback=null){
                this.$refs.subgraph_preview_dlg_running_output.innerHTML = "<span style=\"color:#f00; font-weight: bold\">Waiting...</span>";

                const _this = this;
                /**
                 * Sends the compile request to the backend and dispatches the response
                 * (render on success, error output otherwise); updates the status text first.
                 */
                const compiling = ()=>{
                    this.$refs.subgraph_preview_dlg_running_output.innerHTML = "<span style=\"color:#67c23a; font-weight: bold\">Compiling...</span>";
                    // Sequence the requests: a slow older compile finishing
                    // after a newer one must not overwrite the newer render.
                    _this.subgraph_compile_sequence = (_this.subgraph_compile_sequence || 0) + 1;
                    const request_id = _this.subgraph_compile_sequence;
                    var xhr = new XMLHttpRequest();
                    xhr.open('POST', '/api/views/' + app.view_id + '/subgraph/execute', true);
                    xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                    /**
                     * XHR load handler: renders the compiled model or displays the error/traceback,
                     * then invokes the optional completion callback. Stale responses
                     * (an older request finishing after a newer one) are dropped.
                     * @param {ProgressEvent} e - XHR load event (unused).
                     */
                    xhr.onload = function (e) {
                        if(request_id != _this.subgraph_compile_sequence) return;
                        let resp = null;
                        try { resp = JSON.parse(xhr.responseText); } catch (err) { resp = {status: "failed", message: xhr.statusText + " (" + xhr.status + ")"}; }
                        if(resp.status != "ok"){
                            _this.$refs.subgraph_preview_dlg_running_output.textContent = "Failed to compile graph: " + resp.message;
                            _this.$message({
                                message: 'Failed to compile graph, error: ' + resp.message,
                                center: true,
                                type: "error"
                            });
                            if(callback) callback();
                            return;
                        }
                        if(resp.data.running_status == "success"){
                            _this.$refs.subgraph_preview_dlg_running_output.innerText = resp.data.console_output;
                            _this.render_subgraph_view(resp.data.model, resp.data.code_metas);
                        }else{
                            const output = document.createElement("pre");
                            output.textContent = "Error: " + resp.data.message + "\n\n" + resp.data.traceback + "\n\n" + resp.data.console_output;
                            _this.$refs.subgraph_preview_dlg_running_output.replaceChildren(output);
                        }
                        if(callback) callback();
                    };
                    /**
                     * XHR error handler: shows the network failure in the output
                     * area instead of leaving "Compiling..." up forever.
                     */
                    xhr.onerror = function (){
                        if(request_id != _this.subgraph_compile_sequence) return;
                        _this.$refs.subgraph_preview_dlg_running_output.innerHTML = "<span class=\"text-error\">Network error: the compile request could not reach the server.</span>";
                        if(callback) callback();
                    };
                    xhr.send(JSON.stringify({
                        code: code_lines.join("\n"),
                        load_onnx: this.subgraph_preview_dlg.load_onnx,
                        name: name
                    }));
                };

                if (_this.subgraph_preview_dlg_setup_subgraph_timer != null)
                    clearTimeout(_this.subgraph_preview_dlg_setup_subgraph_timer);

                _this.subgraph_preview_dlg_setup_subgraph_timer = setTimeout(() => {
                    clearTimeout(_this.subgraph_preview_dlg_setup_subgraph_timer);
                    compiling();
                }, 1000);
            },
            /**
             * Opens the currently selected profiling result file of the current code tab in a new tab for download.
             */
            subgraph_preview_download_current_profiling_file(){
                let file_name = this.subgraph_preview_dlg.current_profiling_tab;
                window.open("/api/views/" + app.view_id + "/profiling/files/" + this.subgraph_preview_dlg.current_code_tab.name + "/" + file_name + "?t=" + (new Date()).getTime());
            },
            /**
             * Terminate button handler: switches the terminate buttons to the disabled state, then POSTs
             * the running pipeline name to /api/views/<view_id>/profiling/terminate; on success stores the returned
             * profiling file list on the current tab and closes the status dialog.
             */
            subgraph_preview_terminate_pipeline(){
                this.subgraph_preview_dlg.pipeline_running_status.terminate_show = false;
                this.subgraph_preview_dlg.pipeline_running_status.disabled_terminate_show = true;
                const _this = this;
                var xhr = new XMLHttpRequest();
                xhr.open('POST', '/api/views/' + app.view_id + '/profiling/terminate', true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                /**
                 * XHR load handler: on success stores the returned profiling files and closes the
                 * pipeline status dialog; shows an error message when the backend reports a failure.
                 * @param {ProgressEvent} e - XHR load event (unused).
                 */
                xhr.onload = function (e) {
                    let resp = null;
                    try { resp = JSON.parse(xhr.responseText); } catch (err) { resp = {status: "failed", message: xhr.statusText + " (" + xhr.status + ")"}; }
                    if(resp.status != "ok"){
                        // Re-enable the terminate button so the user can retry.
                        _this.subgraph_preview_dlg.pipeline_running_status.terminate_show = true;
                        _this.subgraph_preview_dlg.pipeline_running_status.disabled_terminate_show = false;
                        _this.$message({
                            message: 'Failed to terminate the pipeline, error: ' + resp.message,
                            center: true,
                            type: "error"
                        });
                        return;
                    }
                    _this.subgraph_preview_dlg.current_code_tab.profiling_list = resp.data.profiling_files;
                    _this.subgraph_preview_close_dialog();
                };
                /**
                 * Network failure: restore the terminate button so the user can retry.
                 */
                xhr.onerror = function (){
                    _this.subgraph_preview_dlg.pipeline_running_status.terminate_show = true;
                    _this.subgraph_preview_dlg.pipeline_running_status.disabled_terminate_show = false;
                    _this.$message({message: 'Network error while terminating the pipeline.', center: true, type: "error"});
                };
                xhr.send(JSON.stringify({
                    name: this.subgraph_preview_dlg.pipeline_running_status.current_running_pipeline_name
                }));
            },
            /**
             * Stops the console-log and status polling timers, then (next tick) refreshes the
             * profiling content and hides the pipeline running-status panel.
             */
            subgraph_preview_close_dialog(){
                if(this.subgraph_preview_dlg.pipeline_running_status.console_log_timer != null){
                    clearTimeout(this.subgraph_preview_dlg.pipeline_running_status.console_log_timer);
                    this.subgraph_preview_dlg.pipeline_running_status.console_log_timer = null;
                }

                if(this.subgraph_preview_dlg.pipeline_running_status.status_update_timer != null){
                    clearTimeout(this.subgraph_preview_dlg.pipeline_running_status.status_update_timer);
                    this.subgraph_preview_dlg.pipeline_running_status.status_update_timer = null;
                }
                this.$nextTick(()=>{
                    this.refresh_profiling_content();
                    this.subgraph_preview_dlg.pipeline_running_status.show = false;
                });
            },
            /**
             * New-platform (+) button handler: shows the platform name input and focuses/selects it on the next tick.
             */
            subgraph_preview_dlg_profiling_script_new_platform(){
                this.subgraph_preview_dlg.profiling_script.platform_input_name_visiable = true;
                this.$nextTick(()=>{
                    this.$refs.subgraph_preview_dlg_profiling_script_platform_input.select();
                    this.$refs.subgraph_preview_dlg_profiling_script_platform_input.focus();
                });
            },
            /**
             * Toggles the platform tabs edit mode and updates each platform's can_close flag accordingly.
             */
            subgraph_preview_dlg_profiling_script_edit_mode(){
                this.subgraph_preview_dlg.profiling_script.platforms_edit_mode = !this.subgraph_preview_dlg.profiling_script.platforms_edit_mode;
                for(const platform of this.subgraph_preview_dlg.profiling_script.platforms){
                    platform.can_close = this.subgraph_preview_dlg.profiling_script.platforms_edit_mode;
                }
            },
            /**
             * Deletes a profiling platform tab; refuses with an error message when it is the last one.
             * If the deleted platform was current, selects the previous one. Persists the platform list.
             * @param {Object} platform - The platform entry to remove (name/code/can_close).
             */
            subgraph_preview_dlg_profiling_script_delete_platform(platform){
                if(this.subgraph_preview_dlg.profiling_script.platforms.length == 1){
                    console.log("Failed to delete platform: " + platform.name);
                    this.$message({
                        message: 'You can not delete it, as at least one tab must be kept.',
                        center: true,
                        type: "error"
                    });
                    return;
                }

                let idx = this.subgraph_preview_dlg.profiling_script.platforms.indexOf(platform);
                this.subgraph_preview_dlg.profiling_script.platforms.splice(idx, 1);
                if(platform.name == this.subgraph_preview_dlg.profiling_script.current_platform.name){
                    idx -= 1;
                    if(idx < 0) idx = 0;
                    this.subgraph_preview_dlg.profiling_script.current_platform = this.subgraph_preview_dlg.profiling_script.platforms[idx];
                }
                this.subgraph_preview_dlg_profiling_script_store_platforms();
            },
            /**
             * Persists the current platform name and all platforms (name + code) to
             * localStorage under the "profiling_script.config" key; the untouched
             * example template is never saved (store_saved_profiling_platforms).
             * @returns {void}
             */
            subgraph_preview_dlg_profiling_script_store_platforms(){
                store_saved_profiling_platforms(this.subgraph_preview_dlg.profiling_script.current_platform.name,
                                                this.subgraph_preview_dlg.profiling_script.platforms);
            },
            /**
             * Makes a platform name unique by appending "1" until it collides with no other platform.
             * @param {string} target_name - Desired platform name.
             * @param {?Object} avoiding_platform - Platform excluded from the collision check (e.g. the one being renamed).
             * @returns {string} A name unique among the profiling platforms.
             */
            subgraph_preview_dlg_profiling_script_code_get_unique_name(target_name, avoiding_platform){
                while(true){
                    let no_repeat_name = true;
                    for(const platform of this.subgraph_preview_dlg.profiling_script.platforms){
                        if(target_name == platform.name && platform != avoiding_platform){
                            target_name = target_name + "1";
                            no_repeat_name = false;
                            break;
                        }
                    }
                    if(no_repeat_name) break;
                }
                return target_name;
            },
            /**
             * Change handler for the profiling script code: applies the first "# SETNAME <name>"
             * directive found in the code as the (uniquified) current platform name, then persists the platforms.
             */
            subgraph_preview_dlg_profiling_script_code_handle_change(){
                for(const line of this.subgraph_preview_dlg.profiling_script.current_platform.code.split("\n")){
                    if(line.startsWith("# SETNAME ")){
                        let target_name = line.substring(10).trim();
                        if(target_name.length > 0){
                            target_name = this.subgraph_preview_dlg_profiling_script_code_get_unique_name(target_name, this.subgraph_preview_dlg.profiling_script.current_platform);
                            this.subgraph_preview_dlg.profiling_script.current_platform.name = target_name;
                            break;
                        }
                    }
                }
                this.subgraph_preview_dlg_profiling_script_store_platforms();
            },
            /**
             * Confirm handler for the new-platform name input: creates a platform with a uniquified
             * name and empty code, selects it, and hides the name input. Blank input only hides the input.
             */
            subgraph_preview_dlg_profiling_script_new_platform_confirm(){
                let target_name = this.subgraph_preview_dlg.profiling_script.platform_input_name.trim();
                if(target_name != "" && target_name.length > 0){
                    this.subgraph_preview_dlg.profiling_script.platform_input_name = "";
                    target_name = this.subgraph_preview_dlg_profiling_script_code_get_unique_name(target_name, null);

                    this.subgraph_preview_dlg.profiling_script.platforms.push({"name": target_name, "code": "", "can_close": this.subgraph_preview_dlg.profiling_script.platforms_edit_mode});
                    this.subgraph_preview_dlg_profiling_script_select_platform(this.subgraph_preview_dlg.profiling_script.platforms[this.subgraph_preview_dlg.profiling_script.platforms.length-1]);
                }
                this.subgraph_preview_dlg.profiling_script.platform_input_name_visiable = false;
            },
            /**
             * Selects a profiling platform tab as current, persists the configuration, and focuses the script textarea.
             * @param {Object} target - The platform entry to activate.
             */
            subgraph_preview_dlg_profiling_script_select_platform(target){
                this.subgraph_preview_dlg.profiling_script.current_platform = target;
                this.subgraph_preview_dlg_profiling_script_store_platforms();

                this.$nextTick(()=>{
                    // this.$refs.subgraph_preview_dlg_input_profiling_script.select();
                    this.$refs.subgraph_preview_dlg_input_profiling_script.focus();
                });
            },
            /**
             * Shows the pipeline running-status panel and starts monitoring the current tab's pipeline:
             * installs a scroll listener that controls console auto-scroll and launches two ~100ms polling
             * loops for pipeline status (/api/views/<id>/profiling/status) and console log
             * (/api/views/<id>/profiling/console-log). Stops the timers and reports via $message on error/terminated
             * or success (also storing the produced profiling files and refreshing the content).
             */
            subgraph_preview_dlg_monitor_profiling_pipeline(){
                this.subgraph_preview_dlg.profiling_script.show = false;
                this.subgraph_preview_dlg_profiling_script_store_platforms();

                const start_time = new Date().getTime();
                this.subgraph_preview_dlg.current_code_tab.profiling_list = [];
                this.subgraph_preview_dlg.current_profiling_tab = "ONNX View";
                // this.loadingInstance = window.ELEMENT.Loading.service({ fullscreen: true });
                this.subgraph_preview_dlg.pipeline_running_status.terminate_show = true;
                this.subgraph_preview_dlg.pipeline_running_status.disabled_terminate_show = false;
                this.subgraph_preview_dlg.pipeline_running_status.success_show = false;
                this.subgraph_preview_dlg.pipeline_running_status.show = true;
                this.subgraph_preview_dlg.pipeline_running_status.finished = false;
                this.subgraph_preview_dlg.pipeline_running_status.current_running_pipeline_name = this.subgraph_preview_dlg.current_code_tab.name;
                this.subgraph_preview_dlg.pipeline_running_status.console_log_allow_auto_scroll = true;

                this.$nextTick(()=>{
                    document.getElementsByClassName("subgraph-pipline-running-status")[0].style["display"] = "block";
                    const elm = this.$refs.subgraph_pipline_running_status_console_log_container;
                    if(this.subgraph_preview_dlg.pipeline_running_status.console_log_scroll_listener != null){
                        elm.removeEventListener("scroll", this.subgraph_preview_dlg.pipeline_running_status.console_log_scroll_listener);
                        this.subgraph_preview_dlg.pipeline_running_status.console_log_scroll_listener = null;
                    }

                    /**
                     * Scroll handler for the console log container: enables auto-scroll only while
                     * the view is within 100px of the bottom of the log.
                     * @param {Event} e - Scroll event (unused).
                     */
                    this.subgraph_preview_dlg.pipeline_running_status.console_log_scroll_listener = (e)=>{
                        const dst_top = elm.firstChild.clientHeight;
                        if(dst_top - (elm.scrollTop + elm.clientHeight) <= 100){
                            this.subgraph_preview_dlg.pipeline_running_status.console_log_allow_auto_scroll = true;
                        }else{
                            this.subgraph_preview_dlg.pipeline_running_status.console_log_allow_auto_scroll = false;
                        }
                    };
                    elm.addEventListener("scroll", this.subgraph_preview_dlg.pipeline_running_status.console_log_scroll_listener);

                    let start_pos = 0;
                    let num_lines = 100;
                    /**
                     * Polls the pipeline status endpoint, updates the status bar text and elapsed-time label,
                     * and either re-schedules itself (~100ms) while running or finalizes on error/terminated/success.
                     * A transient request failure re-arms the poll at 1s instead of killing it,
                     * so a busy server can't silently freeze the status bar mid-run.
                     */
                    const update_state = ()=>{
                        let handled = false;
                        this.query("/api/views/" + app.view_id + "/profiling/status?t=" + (new Date()).getTime(), {"name": this.subgraph_preview_dlg.current_code_tab.name}, null, (resp)=>{
                            handled = true;
                            if(!this.subgraph_preview_dlg.pipeline_running_status.show) return;
                            const elapsed_time = new Date().getTime() - start_time;
                            const shows_message = resp.status + ": " + resp.message;

                            if(this.$refs.subgraph_pipline_running_status_bar_text.innerText != shows_message){
                                this.$refs.subgraph_pipline_running_status_bar_text.innerText = shows_message;
                            }
                            this.$refs.subgraph_pipline_running_status_bar_timer.innerText = " (" + (elapsed_time / 1000).toFixed(2) + " seconds)";
                            if(resp.status == "preparing" || resp.status == "running" || resp.status == "fetching" || resp.status == "postprocessing"){
                                this.subgraph_preview_dlg.pipeline_running_status.status_update_timer = setTimeout(update_state, 100);
                            }else if(resp.status == "error" || resp.status == "terminated"){
                                // finished=true flips the console poller into drain
                                // mode - it owns its own lifecycle and stops itself
                                // at EOF, so the log tail is never cut off here.
                                this.subgraph_preview_dlg.pipeline_running_status.finished = true;
                                this.subgraph_preview_dlg.pipeline_running_status.terminate_show = false;
                                this.subgraph_preview_dlg.pipeline_running_status.success_show = true;
                                clearTimeout(this.subgraph_preview_dlg.pipeline_running_status.status_update_timer);
                                this.subgraph_preview_dlg.pipeline_running_status.status_update_timer = null;
                                // this.subgraph_preview_dlg.pipeline_running_status.show = false;
                                this.$message({message: "Pipeline failed: " + resp.message, center: true, showClose: true, type: "error"});
                            }else if(resp.status == "success"){
                                // finished=true flips the console poller into drain
                                // mode (see the error branch) instead of killing it.
                                this.subgraph_preview_dlg.pipeline_running_status.finished = true;
                                this.subgraph_preview_dlg.pipeline_running_status.terminate_show = false;
                                this.subgraph_preview_dlg.pipeline_running_status.success_show = true;
                                this.subgraph_preview_dlg.current_code_tab.profiling_list = resp.files;
                                clearTimeout(this.subgraph_preview_dlg.pipeline_running_status.status_update_timer);
                                this.subgraph_preview_dlg.pipeline_running_status.status_update_timer = null;
                                this.refresh_profiling_content();
                                this.$message({message: "Profiling completed.", center: true, duration: 1000, showClose: true, type: "success"});
                            }
                        }, ()=>{
                            // Failed poll: retry at a slower pace while the
                            // panel is still up (no error toast per attempt).
                            if(!handled && this.subgraph_preview_dlg.pipeline_running_status.show && !this.subgraph_preview_dlg.pipeline_running_status.finished)
                                this.subgraph_preview_dlg.pipeline_running_status.status_update_timer = setTimeout(update_state, 1000);
                        }, false);
                    };
                    this.subgraph_preview_dlg.pipeline_running_status.status_update_timer = setTimeout(update_state, 100);

                    const log_container = this.$refs.subgraph_pipline_running_status_console_log_container;
                    const log_elm = this.$refs.subgraph_pipline_running_status_console_log;
                    /**
                     * Polls the console log endpoint for new lines starting at start_pos, appends them to the
                     * log element and auto-scrolls when allowed. The poller owns its own lifecycle: while the
                     * pipeline runs it re-schedules at ~100ms (immediately after a full batch, to chew through
                     * backlog); once the status poller marks the run finished it keeps DRAINING until a fetch
                     * returns no new lines (EOF), so output written between the last poll and the pipeline end
                     * always reaches the panel. It stops only at finished+EOF or when the panel is closed.
                     */
                    const update_console_log = ()=>{
                        let handled = false;
                        this.query("/api/views/" + app.view_id + "/profiling/console-log?t=" + (new Date()).getTime(), {"name": this.subgraph_preview_dlg.current_code_tab.name, "start_pos": start_pos, "num_lines": num_lines}, null, (resp)=>{
                            handled = true;
                            const running_status = this.subgraph_preview_dlg.pipeline_running_status;
                            if(running_status.show && !(running_status.finished && resp.lines.length == 0)){
                                // A full batch means there is backlog: fetch the
                                // next page immediately instead of waiting.
                                running_status.console_log_timer = setTimeout(update_console_log, resp.lines.length >= num_lines ? 0 : 100);
                            }else{
                                running_status.console_log_timer = null;
                            }

                            if(resp.lines.length == 0) return;
                            start_pos = resp.current_pos;

                            log_elm.innerText += resp.lines.join("");

                            if(this.subgraph_preview_dlg.pipeline_running_status.console_log_allow_auto_scroll){
                                const dst_top = log_elm.clientHeight - log_container.clientHeight;
                                log_container.scrollTo({
                                    left: log_container.scrollLeft,
                                    top: dst_top,
                                    behavior: "instant"
                                });
                            }
                        }, ()=>{
                            // Failed poll: retry at a slower pace instead of
                            // stopping the log stream permanently - also while
                            // draining after finish, so a transient failure
                            // cannot truncate the tail.
                            if(!handled && this.subgraph_preview_dlg.pipeline_running_status.show)
                                this.subgraph_preview_dlg.pipeline_running_status.console_log_timer = setTimeout(update_console_log, 1000);
                        }, false);
                    };
                    this.subgraph_preview_dlg.pipeline_running_status.console_log_timer = setTimeout(update_console_log, 100);
                });
            },
            /**
             * Run button handler of the profiling script dialog: validates that the current platform's
             * code is non-empty, then POSTs it with the current tab's code to /api/views/<view_id>/profiling/run.
             * If a pipeline is already running, asks for confirmation and retries with force=true.
             * Finally starts pipeline monitoring.
             */
            subgraph_preview_dlg_input_profiling_script_confirm(){
                if(this.subgraph_preview_dlg.profiling_script.current_platform.code == ""){
                    this.$message({
                        message: 'Please input the profiling script code',
                        center: true,
                        type: "error"
                    });
                    this.$refs.subgraph_preview_dlg_input_profiling_script.focus();
                    return;
                }

                const request_params = {
                    "code": this.subgraph_preview_dlg.current_code_tab.code,
                    "name": this.subgraph_preview_dlg.current_code_tab.name,
                    "profiling_script": this.subgraph_preview_dlg.profiling_script.current_platform.code.trim()
                };

                this.loadingInstance = window.ELEMENT.Loading.service({ fullscreen: true, text: "Running the profiling pipeline..." });
                this.query("/api/views/" + app.view_id + "/profiling/run", request_params, null, (resp)=>{
                    this.loadingInstance.close();
                    if(resp.flag == "exist_profiling_pipeline"){
                        this.$confirm("A profiling pipeline is already running. Do you want to terminate it and run the new pipeline?", "Confirm", {
                            confirmButtonText: "Yes",
                            cancelButtonText: "No",
                            type: "warning"
                        }).then(()=>{
                            request_params["force"] = true;
                            this.loadingInstance = window.ELEMENT.Loading.service({ fullscreen: true, text: "Terminating the existing pipeline..." });
                            this.query("/api/views/" + app.view_id + "/profiling/run", request_params, null, (resp)=>{
                                this.subgraph_preview_dlg_monitor_profiling_pipeline();
                            }, (resp)=>{
                                // Always drop the fullscreen overlay, success or not.
                                this.loadingInstance.close();
                            });
                        }, (resp)=>{
                            this.loadingInstance.close();
                        });
                    }else{
                        this.subgraph_preview_dlg_monitor_profiling_pipeline();
                    }
                }, (resp)=>{
                    this.loadingInstance.close();
                });
            },
            /**
             * Confirm handler for the save-as name dialog: validates the entered name, POSTs the current
             * code to /api/views/<view_id>/subgraph/tabs/create, adds a local code tab when saved under a new name
             * (or updates the code of the existing tab with that name), activates that tab, and shows a success message.
             */
            subgraph_preview_dlg_input_name_confirm(){
                const input_name = this.subgraph_preview_dlg.input_name.trim();
                if(input_name.length == 0){
                    this.$message({
                        message: 'Please input a valid name',
                        center: true,
                        type: "error"
                    });

                    this.$nextTick(()=>{
                        this.$refs.subgraph_preview_dlg_input_name.focus();
                        this.$refs.subgraph_preview_dlg_input_name.select();
                    });
                    return;
                }

                const code = this.subgraph_preview_dlg.current_code_tab.code;
                this.query("/api/views/" + app.view_id + "/subgraph/tabs/create", {
                    name: input_name,
                    code: code
                }, ()=>{
                    this.subgraph_preview_dlg.input_name_dialog_show = false;
                }, (resp)=>{
                    // Saving under an existing name (the current tab or another
                    // one) replaces that tab's code; only a new name adds a tab.
                    // A duplicate entry would be activated instead of the saved
                    // one and its recompile would write the old code back.
                    const saved_tab = this.subgraph_preview_dlg.code_tabs.find((tab)=>tab.name == input_name);
                    if(saved_tab != null){
                        saved_tab.code = code;
                    }else{
                        this.subgraph_preview_dlg.code_tabs.push({
                            "name": input_name,
                            "code": code,
                            "profiling_list": [],
                            "update_time": null,
                            "create_time": null
                        });
                    }
                    this.subgraph_preview_dlg_code_tab_click(input_name);
                    this.$message({message: "Code has been saved.", center: true, type: "success"});
                });
            },
            /**
             * Save button handler: opens the name input dialog pre-filled with the current tab's name
             * and focuses/selects the input on the next tick.
             */
            subgraph_preview_current_save(){
                this.subgraph_preview_dlg.input_name = this.subgraph_preview_dlg.current_code_tab.name;
                this.subgraph_preview_dlg.input_name_dialog_show = true;
                this.$nextTick(()=>{
                    this.$refs.subgraph_preview_dlg_input_name.focus();
                    this.$refs.subgraph_preview_dlg_input_name.select();
                });
            },
            /**
             * Loads the saved profiling platforms (load_saved_profiling_platforms) into
             * profiling_script.platforms and current_platform. Without any saved platform the
             * dialog shows the example trtexec template in memory only - it is not persisted
             * until the user edits it, so it never becomes a "saved" platform.
             * @returns {void}
             */
            load_and_set_profiling_script(){
                let profiling_config = load_saved_profiling_platforms();
                if(profiling_config.platforms.length == 0){
                    profiling_config = {
                        "current_platform": PROFILING_PLATFORM_TEMPLATE.name,
                        "platforms": [{"name": PROFILING_PLATFORM_TEMPLATE.name, "code": PROFILING_PLATFORM_TEMPLATE.code}]
                    };
                }

                this.subgraph_preview_dlg.profiling_script.platforms = [];
                for(const platform of profiling_config.platforms){
                    this.subgraph_preview_dlg.profiling_script.platforms.push({
                        "name": platform.name, "code": platform.code, "can_close": false
                    });

                    if(profiling_config.current_platform == platform.name){
                        const last_platform = this.subgraph_preview_dlg.profiling_script.platforms[this.subgraph_preview_dlg.profiling_script.platforms.length - 1];
                        this.subgraph_preview_dlg.profiling_script.current_platform = last_platform;
                    }
                }
            },
            /**
             * Profiling button handler: opens the profiling script dialog with edit mode off and
             * focuses the script textarea on the next tick.
             */
            subgraph_preview_current_profiling(){
                this.subgraph_preview_dlg.profiling_script.platforms_edit_mode = false;
                this.subgraph_preview_dlg.profiling_script.show = true;

                this.$nextTick(()=>{
                    this.$refs.subgraph_preview_dlg_input_profiling_script.focus();
                });
            },
            /**
             * On the next tick, populates each profiling file's tab pane for the current code tab:
             * fetches and inlines plain-text (as <pre>) and SVG content (scaled to 70%), and renders
             * a download link for any other (binary) file type.
             */
            refresh_profiling_content(){
                this.$nextTick(()=>{
                    for(const file of this.subgraph_preview_dlg.current_code_tab.profiling_list){
                        const panes = this.$refs.subgraph_preview_dlg_profiling_tabs.$el.querySelectorAll(".profiling-content-view");
                        const element = Array.from(panes).find((pane) => pane.getAttribute("name") === file.name);
                        if (!element) continue;
                        const file_url = "/api/views/" + app.view_id + "/profiling/files/" + encodeURIComponent(this.subgraph_preview_dlg.current_code_tab.name) + "/" + encodeURIComponent(file.name) + "?t=" + (new Date().getTime());
                        if(file.type == "plain-text" || file.type == "svg"){
                            fetch(file_url, {method: "GET"}).then(async (resp)=>{
                                if(file.type == "plain-text"){
                                    const output = document.createElement("pre");
                                    output.textContent = await resp.text();
                                    element.replaceChildren(output);
                                    element.classList.remove("profiling-content-plain-text");
                                }else if(file.type == "svg"){
                                    element.classList.add("profiling-content-svgview");
                                    element.innerHTML = sanitize_html(await resp.text(), {USE_PROFILES: {svg: true, svgFilters: true}});
                                    const svg = element.querySelector("svg");
                                    if (svg) {
                                        svg.setAttribute("width", svg.width.animVal.value * 0.7);
                                        svg.setAttribute("height", svg.height.animVal.value * 0.7);
                                    }
                                }
                            });
                        }else{
                            const link = document.createElement("a");
                            link.href = file_url;
                            link.target = "_blank";
                            link.rel = "noopener";
                            link.textContent = "Download link";
                            element.replaceChildren("Binary data (", link, ").");
                            element.classList.remove("profiling-content-plain-text");
                        }
                    }
                });
            },
            /**
             * Delete handler for a row of the attached-files table: requests /api/views/<view_id>/profiling/files/remove
             * for the file and stores the updated file list on the current code tab.
             * @param {Object} row - Table row; row.name is the file to remove.
             */
            subgraph_preview_attached_file_remove(row){
                this.query("/api/views/" + app.view_id + "/profiling/files/remove", {
                    profile_name: this.subgraph_preview_dlg.current_code_tab.name,
                    file_name: row.name
                }, null, (resp)=>{
                    this.subgraph_preview_dlg.current_code_tab.attached_files = resp.files;
                });
            },
            /**
             * Upload button handler: opens the hidden file browser and, once a file is chosen, uploads it
             * via XHR to /api/views/<view_id>/profiling/files/upload with progress reporting; on success stores the
             * updated attached-file list, otherwise shows an error message.
             */
            subgraph_preview_attached_file_upload(){
                this.$refs.file_broswer.accept = "*";
                this.$refs.file_broswer.value  = null;
                this.subgraph_preview_dlg.attached_files.progress = 0;
                this.subgraph_preview_dlg.attached_files.progress_show = false;
                this.$refs.file_broswer.click();

                const _this = this;
                /**
                 * Change handler for the hidden file input: uploads the chosen file as FormData with
                 * ProfileName/FileName headers and tracks upload progress.
                 * @param {Event} e - Change event; e.target.files[0] is the file to upload.
                 */
                this.$refs.file_broswer.onchange = (e)=>{
                    this.$refs.file_broswer.onchange = null;
                    this.subgraph_preview_dlg.attached_files.progress_show = true;

                    const file = e.target.files[0];
                    const file_name = file.name;
                    var data = new FormData();
                    data.append('file', e.target.files[0]);
                    
                    var xhr = new XMLHttpRequest();
                    xhr.open('POST', '/api/views/' + app.view_id + '/profiling/files/upload', true);
                    xhr.setRequestHeader("ProfileName", encodeURIComponent(this.subgraph_preview_dlg.current_code_tab.name));
                    xhr.setRequestHeader("FileName", encodeURIComponent(file_name));
                    /**
                     * XHR load handler: hides the progress bar and stores the updated attached-file
                     * list on success, or shows an error message on failure.
                     * @param {ProgressEvent} e - XHR load event (unused).
                     */
                    xhr.onload = function (e) {
                        if (xhr.status === 200) {
                            const resp = JSON.parse(xhr.responseText);
                            if(resp.status != "ok"){
                                _this.subgraph_preview_dlg.attached_files.progress_show = false;
                                _this.$message({
                                    message: 'Failed to upload file: ' + file.name + ", error: " + resp.message,
                                    center: true,
                                    type: "error"
                                });
                                return;
                            }
                            _this.subgraph_preview_dlg.attached_files.progress_show = false;
                            _this.subgraph_preview_dlg.current_code_tab.attached_files = resp.data.files;
                        }else{
                            _this.$message({
                                message: 'Failed to upload file: ' + file.name + ", code = " + xhr.status,
                                center: true,
                                type: "error"
                            });
                        }
                    };
                    /**
                     * Upload progress handler: updates the attached-files progress percentage (0-100).
                     * @param {ProgressEvent} e - Upload progress event with loaded/total byte counts.
                     */
                    xhr.upload.onprogress = function(e){
                        if (e.lengthComputable) {
                            var percent_complete = Math.round((e.loaded / e.total) * 100);  
                            _this.subgraph_preview_dlg.attached_files.progress = percent_complete;
                        } 
                    }
                    xhr.send(data);
                };
            },
            /**
             * Shows the attached-files dialog for the current code tab.
             */
            subgraph_preview_attached_file_list(){
                this.subgraph_preview_dlg.attached_files.show = true;
            },
            /**
             * Keydown handler of the subgraph preview: pressing plain "c" (no Ctrl/Meta/Alt)
             * clears the highlighted node/edge selection.
             * @param {KeyboardEvent} e - The keydown event.
             */
            subgraph_view_keydown(e) {
                if (e.key === 'c' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                    e.preventDefault();
                    e.stopPropagation();
                    this.subgraph_preview_clean_focused();
                } else if (e.key === 'Escape') {
                    // Escape inside the preview clears its selection and must
                    // not bubble to the global handler (which would close the
                    // panels stacked beneath the fullscreen editor).
                    e.preventDefault();
                    e.stopPropagation();
                    this.subgraph_preview_clean_focused();
                }
            },
            /**
             * Pointerdown handler starting a box selection: requires Ctrl/Cmd + left button anywhere
             * on the preview (a node is a valid start point). Initializes the selection
             * rectangle at the cursor, shows it, and captures the pointer.
             * @param {PointerEvent} e - The pointerdown event.
             */
            subgraph_box_select_down(e) {
                // Plain left-press on empty space: drag-to-pan, like the main
                // viewer. Nodes keep their own click behavior.
                if (!(e.ctrlKey || e.metaKey) && e.button === 0) {
                    if (e.target != null && e.target.closest != null && e.target.closest(".g-node") != null) return;
                    const container = this.$refs.subgraph_preview_div;
                    if (container == null) return;
                    e.preventDefault();
                    this._preview_pan = {active: true, x: e.clientX, y: e.clientY,
                                         left: container.scrollLeft, top: container.scrollTop};
                    container.style.cursor = "grabbing";
                    if (e.target.setPointerCapture != null) e.target.setPointerCapture(e.pointerId);
                    return;
                }
                if (!(e.ctrlKey || e.metaKey) || e.button !== 0) return;
                e.preventDefault();
                e.stopPropagation();
                this.$refs.subgraph_preview_div.focus();
                // v1-mirror of the main graph's gesture: snapshot the selected
                // ids for this drag; sweeping the band over them deselects
                // live. Starting on a node is fine - the band's rectangle
                // always contains its anchor.
                const prior_ids = {};
                for (const node of this.subgraph_preview_dlg.selected_nodes)
                    prior_ids[node.raw.idd] = true;
                this._box_select = {
                    active: true, startX: e.clientX, startY: e.clientY, moved: false,
                    floating_nodes: [], prior_ids: prior_ids
                };
                const bbox = this.$refs.subgraph_select_bbox;
                bbox.style.left = e.clientX + 'px';
                bbox.style.top = e.clientY + 'px';
                bbox.style.width = '0px';
                bbox.style.height = '0px';
                bbox.style.display = 'block';
                e.target.setPointerCapture(e.pointerId);
            },
            /**
             * Pointermove handler during box selection: resizes the selection rectangle and, once the
             * pointer has moved more than 3px, runs the main graph's v1 logic - previously-selected
             * nodes in the floating set are spliced out of the selection (sweep-to-deselect), then the
             * floating set is rebuilt from the nodes intersecting the current rectangle and highlighted.
             * @param {PointerEvent} e - The pointermove event.
             */
            subgraph_box_select_move(e) {
                if (this._preview_pan != null && this._preview_pan.active) {
                    if (e.buttons === 0) { this.subgraph_preview_pan_end(e); return; }
                    e.preventDefault();
                    const container = this.$refs.subgraph_preview_div;
                    if (container != null) {
                        container.scrollLeft = this._preview_pan.left - (e.clientX - this._preview_pan.x);
                        container.scrollTop = this._preview_pan.top - (e.clientY - this._preview_pan.y);
                    }
                    return;
                }
                if (!this._box_select || !this._box_select.active) return;
                e.preventDefault();
                e.stopPropagation();
                // Lost pointerup (no buttons pressed anymore): commit the
                // gesture so the selection sticks and the band disappears.
                if (e.buttons == 0) {
                    this.subgraph_box_select_up(e);
                    return;
                }
                // Releasing Cmd/Ctrl mid-drag ends the gesture immediately,
                // committing what the band currently covers.
                if (!(e.metaKey || e.ctrlKey)) {
                    this.subgraph_box_select_up(e);
                    return;
                }
                const sx = this._box_select.startX, sy = this._box_select.startY;
                const cx = e.clientX, cy = e.clientY;
                if (!this._box_select.moved && (Math.abs(cx - sx) > 3 || Math.abs(cy - sy) > 3))
                    this._box_select.moved = true;
                const bbox = this.$refs.subgraph_select_bbox;
                bbox.style.left = Math.min(sx, cx) + 'px';
                bbox.style.top = Math.min(sy, cy) + 'px';
                bbox.style.width = Math.abs(cx - sx) + 'px';
                bbox.style.height = Math.abs(cy - sy) + 'px';

                if (this._box_select.moved) {
                    const bs = this._box_select;
                    const svgEl = this.$refs.subgraph_preview_dlg_container;
                    const svgRect = svgEl.getBoundingClientRect();
                    // node.screen_left/top are 1:1 content coordinates - map
                    // the band into content space under the current zoom.
                    const zoom = this._subgraph_preview_zoom || 1.0;
                    const left = (Math.min(sx, cx) - svgRect.left) / zoom;
                    const top = (Math.min(sy, cy) - svgRect.top) / zoom;
                    const right = left + Math.abs(cx - sx) / zoom;
                    const bottom = top + Math.abs(cy - sy) / zoom;

                    // v1 sweep-to-deselect: previously-selected nodes the
                    // band touched leave the selection right away; the
                    // floating set is rebuilt from scratch below.
                    for (const node of bs.floating_nodes) {
                        if (node.raw.idd in bs.prior_ids) {
                            const idx = this.subgraph_preview_dlg.selected_nodes.indexOf(node);
                            if (idx >= 0) this.subgraph_preview_dlg.selected_nodes.splice(idx, 1);
                            delete bs.prior_ids[node.raw.idd];
                        }
                        node.element.classList.remove("g-node-focused-highlight");
                    }
                    const new_floating = [];
                    for (const node of (this.subgraph_preview_nodes || [])) {
                        const nleft = node.screen_left;
                        const ntop = node.screen_top;
                        const nright = nleft + node.width;
                        const nbottom = ntop + node.height;
                        if (Math.min(right, nright) >= Math.max(left, nleft) &&
                            Math.min(bottom, nbottom) >= Math.max(top, ntop)) {
                            new_floating.push(node);
                            node.element.classList.add("g-node-focused-highlight");
                        }
                    }
                    bs.floating_nodes = new_floating;
                }
            },
            /**
             * Minimap toggle icon: show/hide the preview minimap (redrawn on
             * show so it reflects the latest render).
             */
            subgraph_minimap_toggle(){
                this.subgraph_preview_dlg.minimap_show = !this.subgraph_preview_dlg.minimap_show;
                if(this.subgraph_preview_dlg.minimap_show)
                    this.$nextTick(()=>{this.subgraph_minimap_render();});
            },
            /**
             * Draw the preview minimap base image (same type as the main
             * bird-eye view): every node scaled to fit the canvas, IO nodes
             * in accent blue, cached for cheap refreshes. Also installs the
             * container scroll -> refresh hook once.
             */
            subgraph_minimap_render(){
                const canvas = this.$refs.subgraph_minimap_canvas;
                const content = this._subgraph_preview_content;
                const nodes = this.subgraph_preview_nodes || [];
                if(canvas == null || content == null || nodes.length === 0) return;
                const dpr = window.devicePixelRatio || 1;
                const css_width = canvas.clientWidth || 180;
                const css_height = canvas.clientHeight || 140;
                canvas.width = Math.round(css_width * dpr);
                canvas.height = Math.round(css_height * dpr);
                const padding = 6 * dpr;
                const scale = Math.min((canvas.width - padding * 2) / content.width,
                                       (canvas.height - padding * 2) / content.height);
                const ox = (canvas.width - content.width * scale) * 0.5;
                const oy = (canvas.height - content.height * scale) * 0.5;
                const ctx = canvas.getContext("2d");
                if(ctx == null) return;
                this._subgraph_minimap = {canvas: canvas, ctx: ctx, scale: scale, ox: ox, oy: oy, dpr: dpr};
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                /**
                 * Draw one node rectangle in minimap space.
                 * @param {Object} node - Layouted preview node.
                 * @param {string} fill - Fill style.
                 */
                const draw_rect = (node, fill)=>{
                    ctx.fillStyle = fill;
                    ctx.fillRect(ox + node.screen_left * scale, oy + node.screen_top * scale,
                                 Math.max(node.width * scale, 3 * dpr), Math.max(node.height * scale, 2 * dpr));
                };
                for(const node of nodes){
                    if(node.type == "operation") draw_rect(node, "#8a8f98");
                }
                for(const node of nodes){
                    if(node.type != "operation") draw_rect(node, "#409EFF");
                }
                try{ this._subgraph_minimap.cache = ctx.getImageData(0, 0, canvas.width, canvas.height); }
                catch(err){ this._subgraph_minimap.cache = null; }
                if(!this._subgraph_minimap_hooked){
                    this._subgraph_minimap_hooked = true;
                    const container = this.$refs.subgraph_preview_div;
                    if(container != null){
                        let scheduled = false;
                        container.addEventListener("scroll", ()=>{
                            if(scheduled) return;
                            scheduled = true;
                            requestAnimationFrame(()=>{ scheduled = false; this.subgraph_minimap_refresh(); });
                        }, {passive: true});
                    }
                    this.subgraph_minimap_hook_pointer();
                }
                this.subgraph_minimap_refresh();
            },
            /**
             * Redraw the minimap overlay: cached nodes, selected nodes in the
             * selection red, then the visible-viewport rectangle in the
             * theme's accent color.
             */
            subgraph_minimap_refresh(){
                const mm = this._subgraph_minimap;
                const container = this.$refs.subgraph_preview_div;
                if(mm == null || container == null || !this.subgraph_preview_dlg.minimap_show) return;
                const {ctx, canvas, scale, ox, oy, dpr} = mm;
                if(mm.cache != null) ctx.putImageData(mm.cache, 0, 0);
                else ctx.clearRect(0, 0, canvas.width, canvas.height);
                for(const node of this.subgraph_preview_dlg.selected_nodes){
                    ctx.fillStyle = "#f5222d";
                    ctx.fillRect(ox + node.screen_left * scale, oy + node.screen_top * scale,
                                 Math.max(node.width * scale, 4 * dpr), Math.max(node.height * scale, 3 * dpr));
                }
                const zoom = this._subgraph_preview_zoom || 1.0;
                const view_left = container.scrollLeft / zoom;
                const view_top = container.scrollTop / zoom;
                const view_w = container.clientWidth / zoom;
                const view_h = container.clientHeight / zoom;
                const dark = document.body.classList.contains("onnx-dark-theme");
                // Same light red as the main minimap's viewport frame.
                ctx.strokeStyle = dark ? "#ff9d9d" : "#f56c6c";
                ctx.fillStyle = dark ? "rgba(255, 157, 157, 0.15)" : "rgba(245, 108, 108, 0.10)";
                ctx.lineWidth = 1.5 * dpr;
                ctx.fillRect(ox + view_left * scale, oy + view_top * scale, view_w * scale, view_h * scale);
                ctx.strokeRect(ox + view_left * scale, oy + view_top * scale, view_w * scale, view_h * scale);
            },
            /**
             * Minimap pointer interactions (installed once): dragging pans
             * the preview continuously, a short press jumps to the pressed
             * point - the same gestures as the main bird-eye view.
             */
            subgraph_minimap_hook_pointer(){
                const canvas = this.$refs.subgraph_minimap_canvas;
                if(canvas == null) return;
                let pointer = {down: false, moved: false, x: 0, y: 0};
                /**
                 * Center the preview viewport on a minimap point.
                 * @param {number} px - Pointer x in canvas CSS pixels.
                 * @param {number} py - Pointer y in canvas CSS pixels.
                 */
                const center_on = (px, py)=>{
                    const mm = this._subgraph_minimap;
                    const container = this.$refs.subgraph_preview_div;
                    if(mm == null || container == null) return;
                    const zoom = this._subgraph_preview_zoom || 1.0;
                    const graph_x = (px * mm.dpr - mm.ox) / mm.scale;
                    const graph_y = (py * mm.dpr - mm.oy) / mm.scale;
                    container.scrollLeft = graph_x * zoom - container.clientWidth * 0.5;
                    container.scrollTop = graph_y * zoom - container.clientHeight * 0.5;
                    this.subgraph_minimap_refresh();
                };
                canvas.addEventListener("pointerdown", (e)=>{
                    e.preventDefault();
                    e.stopPropagation();
                    pointer = {down: true, moved: false, x: e.offsetX, y: e.offsetY};
                    canvas.setPointerCapture(e.pointerId);
                });
                canvas.addEventListener("pointermove", (e)=>{
                    if(!pointer.down) return;
                    if(Math.abs(e.offsetX - pointer.x) + Math.abs(e.offsetY - pointer.y) > 4)
                        pointer.moved = true;
                    if(pointer.moved) center_on(e.offsetX, e.offsetY);
                });
                canvas.addEventListener("pointerup", (e)=>{
                    if(!pointer.down) return;
                    pointer.down = false;
                    if(canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
                    if(!pointer.moved) center_on(e.offsetX, e.offsetY);
                });
                canvas.addEventListener("pointercancel", ()=>{ pointer.down = false; });
            },
            /**
             * Ctrl/Cmd + wheel over the ONNX preview: zoom the subgraph
             * around the cursor, mirroring the main viewer's gesture (fixed
             * viewBox, scaled svg size, scroll compensated so the point
             * under the cursor stays put). A plain wheel keeps its native
             * scrolling behavior.
             * @param {WheelEvent} e - The wheel event on the preview pane.
             */
            subgraph_preview_wheel(e){
                if(!(e.ctrlKey || e.metaKey)) return;
                e.preventDefault();
                e.stopPropagation();
                const container = this.$refs.subgraph_preview_div;
                const screen = this.$refs.subgraph_preview_dlg_container;
                const content = this._subgraph_preview_content;
                if(container == null || screen == null || content == null) return;
                const delta_y = e.deltaMode == 1 ? e.deltaY * 33 : e.deltaY;
                const scale_step = /mac/i.test(navigator.platform || "") ? 0.005 : 0.001;
                const old_scale = this._subgraph_preview_zoom || 1.0;
                const next_scale = Math.max(0.1, Math.min(old_scale - scale_step * delta_y, 3.0));
                if(next_scale === old_scale) return;
                const rect = container.getBoundingClientRect();
                const cx = e.clientX - rect.left;
                const cy = e.clientY - rect.top;
                const graph_x = (container.scrollLeft + cx) / old_scale;
                const graph_y = (container.scrollTop + cy) / old_scale;
                this._subgraph_preview_zoom = next_scale;
                screen.setAttribute("width", content.width * next_scale);
                screen.setAttribute("height", content.height * next_scale);
                container.scrollLeft = graph_x * next_scale - cx;
                container.scrollTop = graph_y * next_scale - cy;
                this.subgraph_minimap_refresh();
            },
            /**
             * Pointerup handler ending a box selection: hides the selection rectangle, highlights the
             * selected nodes' code in the editor, and refocuses the preview container.
             * @param {PointerEvent} e - The pointerup event.
             */
            /**
             * Ends a blank-space pan drag: releases capture and restores the
             * cursor.
             * @param {PointerEvent} e - The pointerup/lost-buttons event.
             */
            subgraph_preview_pan_end(e) {
                this._preview_pan = null;
                const container = this.$refs.subgraph_preview_div;
                if (container != null) container.style.cursor = "";
                if (e != null && e.target != null && e.target.hasPointerCapture != null &&
                    e.target.hasPointerCapture(e.pointerId))
                    e.target.releasePointerCapture(e.pointerId);
            },
            subgraph_box_select_up(e) {
                if (this._preview_pan != null && this._preview_pan.active) {
                    this.subgraph_preview_pan_end(e);
                    return;
                }
                if (!this._box_select || !this._box_select.active) return;
                e.preventDefault();
                this._box_select.active = false;
                const bs = this._box_select;
                if (bs.moved) {
                    // v1 commit: add the floating set (deselections already
                    // happened live while dragging).
                    for (const node of bs.floating_nodes) {
                        if (this.subgraph_preview_dlg.selected_nodes.indexOf(node) < 0) {
                            this.subgraph_preview_dlg.selected_nodes.push(node);
                            node.element.classList.add("g-node-focused-highlight");
                        }
                    }
                }
                this.$refs.subgraph_select_bbox.style.display = 'none';
                this.subgraph_preview_highlight_selected_nodes_code();
                this.$refs.subgraph_preview_div.focus();
            },
            /**
             * Open a markdown reference document in the shared reference
             * dialog: fetched once per url (cached), rendered with marked,
             * headings get anchor ids and a clickable table of contents.
             * @param {string} url - URL of the markdown document.
             * @param {string} title - Dialog title.
             * @param {string} sub - One-line dialog description.
             * @param {string} icon - element-ui icon class for the title.
             */
            async open_reference_doc(url, title, sub, icon){
                const dlg = this.dsl_reference_dlg;
                dlg.title = title;
                dlg.sub = sub;
                dlg.icon = icon;
                dlg.show = true;
                if(dlg.cache[url] != null){
                    dlg.html = dlg.cache[url].html;
                    dlg.toc = dlg.cache[url].toc;
                    dlg.active = dlg.toc.length > 0 ? dlg.toc[0].id : "";
                    this.$nextTick(()=>{this.dsl_reference_hook_scrollspy();});
                    return;
                }
                dlg.loading = true;
                dlg.html = "";
                dlg.toc = [];
                try{
                    const response = await fetch(url);
                    if(!response.ok) throw new Error("HTTP " + response.status);
                    const container = document.createElement("div");
                    container.innerHTML = sanitize_html(marked.parse(await response.text()));
                    const toc = [];
                    container.querySelectorAll("h1, h2, h3").forEach((heading, index)=>{
                        const id = "dsl-ref-h" + index;
                        heading.id = id;
                        if(heading.tagName !== "H1")
                            toc.push({id: id, text: heading.textContent, level: heading.tagName === "H2" ? 2 : 3});
                    });
                    dlg.cache[url] = {html: container.innerHTML, toc: toc};
                    dlg.html = container.innerHTML;
                    dlg.toc = toc;
                    dlg.active = toc.length > 0 ? toc[0].id : "";
                    this.$nextTick(()=>{this.dsl_reference_hook_scrollspy();});
                }catch(err){
                    dlg.html = "<p>Failed to load the reference: " + err.message + "</p>";
                }finally{
                    dlg.loading = false;
                }
            },
            /**
             * Toolbar "Syntax" button: the subgraph DSL reference document.
             */
            dsl_reference_click(){
                return this.open_reference_doc("/static/onnx/dsl_reference.md",
                    "Subgraph DSL Reference",
                    "The python-based syntax the code tabs compile into ONNX models.",
                    "el-icon-notebook-2");
            },
            /**
             * "?" on the New Session dialog's Agent Configuration section:
             * the per-field configuration reference with a full example.
             */
            agent_config_reference_click(){
                return this.open_reference_doc("/static/onnx/agent_config_reference.md",
                    "Agent Configuration Reference",
                    "Every field of the perf agent's profiling configuration JSON.",
                    "el-icon-question");
            },
            /**
             * Reference dialog TOC click: scroll the content pane to a heading.
             * The pane is position:relative, so heading offsetTop values are
             * already pane-relative.
             * @param {string} id - Anchor id assigned by open_reference_doc.
             */
            dsl_reference_nav(id){
                this.dsl_reference_dlg.active = id;
                const content = document.getElementById("dsl-ref-content");
                const target = document.getElementById(id);
                if(content == null || target == null) return;
                content.scrollTo({top: Math.max(0, target.offsetTop - 6), behavior: "smooth"});
            },
            /**
             * Install the reference-pane scroll-spy ONCE as a document-level
             * capture listener (scroll does not bubble, but capture receives
             * it from any element) - immune to the pane being recreated when
             * the dialog's loading branch toggles.
             */
            dsl_reference_hook_scrollspy(){
                if(this._dsl_scrollspy_installed) return;
                this._dsl_scrollspy_installed = true;
                document.addEventListener("scroll", (e)=>{
                    if(e.target != null && e.target.id === "dsl-ref-content")
                        this.dsl_reference_scrollspy(e.target);
                }, true);
            },
            /**
             * Compute the active TOC entry from the pane's scroll position:
             * the LAST heading at or above the reading line (40px below the
             * top) wins; hitting the bottom activates the last entry so short
             * final sections are reachable.
             * @param {Element} content - The scrolling content pane.
             */
            dsl_reference_scrollspy(content){
                const dlg = this.dsl_reference_dlg;
                if(dlg.toc.length === 0) return;
                if(content.scrollTop + content.clientHeight >= content.scrollHeight - 4){
                    dlg.active = dlg.toc[dlg.toc.length - 1].id;
                    return;
                }
                let active = dlg.toc[0].id;
                for(const entry of dlg.toc){
                    const heading = document.getElementById(entry.id);
                    if(heading == null) continue;
                    if(heading.offsetTop <= content.scrollTop + 40) active = entry.id;
                    else break;
                }
                dlg.active = active;
            },
            /**
             * Bottom-dock Profiling button: opens the subgraph preview
             * exactly like the 'u' hotkey (selection code + compile +
             * profiling actions); clicking again while open closes it.
             */
            profiling_button_click(){
                if(this.subgraph_preview_dlg.show){
                    this.subgraph_preview_dlg.show = false;
                    return;
                }
                app.show_subgraph_preview();
            },
            /**
             * Opens the subgraph preview dialog for the given code: lazily creates the Monaco editor
             * (wiring content-change recompilation, cursor-selection node highlighting, and a
             * "Compile Code" context action) or reuses it - switching to the "current" tab before it
             * receives the new code, so a saved tab is never overwritten - then loads the saved code
             * tabs from /api/views/<view_id>/subgraph/metas and activates the "current" tab.
             * @param {Array<string>} code_lines - Source code lines shown in the editor.
             */
            show_subgraph_preview(code_lines) {
                const _this = this;
                this.load_and_set_profiling_script();
                this.loadingInstance = window.ELEMENT.Loading.service({ fullscreen: true });
                this.subgraph_preview_dlg.show = true;
                if (_this.subgraph_preview_dlg.editor == null) {
                    require.config({ paths: { vs: '/static/depends/monaco/min/vs' } });
                    require(['vs/editor/editor.main'], function () {
                        _this.subgraph_preview_dlg.editor = monaco.editor.create(document.getElementById('monaco-editor-container'), {
                            value: code_lines.join("\n"),
                            language: 'python',
                            automaticLayout: true,
                            theme: _this.global_theme == "dark" ? "vs-dark" : "vs"
                        });
                        _this.subgraph_preview_dlg.editor_decorations = _this.subgraph_preview_dlg.editor.createDecorationsCollection([]);
                        _this.subgraph_preview_dlg.editor.onDidChangeModelContent(function (e) {
                            // Until the recompile lands, line numbers no
                            // longer match the rendered graph - suppress
                            // code-click locating meanwhile.
                            _this._subgraph_code_dirty = true;
                            _this.subgraph_preview_dlg.editor_decorations.clear();
                            _this.subgraph_preview_dlg.current_code_tab.code = _this.subgraph_preview_dlg.editor.getValue();
                            _this.$nextTick(() => {
                                _this.subgraph_preview_clean_focused();

                                if(_this.subgraph_preview_dlg.auto_compile)
                                    _this.subgraph_preview_compile_current_code();
                            });
                        });
                        _this.subgraph_preview_dlg.editor.onDidChangeCursorSelection(function (e) {
                            if (_this._subgraph_sync_lock) return;
                            _this.subgraph_preview_dlg.editor_decorations.clear();
                            const selection = _this.subgraph_preview_dlg.editor.getSelection();
                            _this.subgraph_preview_highlight_nodes_and_edges([selection.startLineNumber, selection.startColumn, selection.endLineNumber, selection.endColumn]);
                        });
                        _this.subgraph_preview_dlg.editor.addAction({
                            id: 'compile-code',
                            label: 'Compile Code',
                            keybindings: [],
                            contextMenuGroupId: '2_modification',
                            contextMenuOrder: 2,
                            run: function() {
                                _this.subgraph_preview_compile_current_code();
                            }
                        });
                    });
                } else {
                    // The editor still holds the tab that was active when it was
                    // closed. Activate "current" before replacing the text: the
                    // change listener writes the editor content into the active
                    // tab, and auto-compile would then save the new selection's
                    // code over that saved tab on the server.
                    const current_tab = this.subgraph_preview_dlg.code_tabs.find((tab)=>tab.name == "current");
                    if(current_tab != null){
                        current_tab.code = code_lines.join("\n");
                        this.subgraph_preview_dlg.current_code_tab = current_tab;
                    }else{
                        this.subgraph_preview_dlg.current_code_tab = {"name": "current", "code": code_lines.join("\n"), "profiling_list": []};
                    }
                    this.subgraph_preview_dlg.editor.setValue(code_lines.join("\n"));
                    if(window.monaco != null)
                        window.monaco.editor.setTheme(this.global_theme == "dark" ? "vs-dark" : "vs");
                }

                this.$nextTick(()=>{
                    this.hook_tabs_wheel_scroll("subgraph_code_tabs");
                    this.hook_tabs_wheel_scroll("subgraph_preview_dlg_profiling_tabs");
                });
                this.query("/api/views/" + app.view_id + "/subgraph/metas", null, null, (resp)=>{
                    const tabs = [];
                    let have_current_code = false;
                    for(const key in resp.meta){
                        const content = resp.meta[key];
                        if(key == "current"){
                            content.code = code_lines.join("\n");
                            have_current_code = true;
                        }

                        let profiling_list = content.profiling_files == null ? [] : content.profiling_files;
                        if(key == "current"){
                            // clean current files.
                            profiling_list = [];
                        }

                        tabs.push({
                            "name": key, "code": content.code, 
                            "create_time": content.create_time, 
                            "profiling_list": profiling_list, 
                            "update_time": content.update_time,
                            "attached_files": content.attached_files
                        });
                    }

                    if(!have_current_code){
                        tabs.push({
                            "name": "current", 
                            "code": code_lines.join("\n"), 
                            "create_time": new Date().toISOString(),
                            "profiling_list": [],
                            "update_time": new Date().toISOString(),
                            "attached_files": []
                        });
                    }

                    tabs.sort((a, b)=>{return (a.name == "current" ? 0 : 1) - (b.name == "current" ? 0 : 1);});
                    this.subgraph_preview_dlg.code_tabs = tabs;
                    this.subgraph_preview_dlg_code_tab_click("current");
                }, ()=>{this.loadingInstance.close();});
            },
    };
}
