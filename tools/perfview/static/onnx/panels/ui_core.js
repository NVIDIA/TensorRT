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

// Core UI plumbing: requests, panel dragging, selection dialog, keyboard glue.
// Vue methods factory: `app` is the ONNXRender instance; `this` is the Vue vm.
import { node_color_formater } from "../constants.js";
import { WindowManager } from "./window_manager.js";

/**
 * Factory that builds the core UI Vue methods: server queries, panel dragging,
 * selection/info dialogs, table ordering, and subgraph-preview SVG drawing.
 * @param {ONNXRender} app - Render/application instance (graph data, node lookups, selection).
 * @returns {Object} Map of method names to functions, spread into the Vue component's methods.
 */
export function ui_core_methods(app){
    return {
            /**
             * Attaches pointerup/pointerdown/pointermove listeners to a panel card's
             * header so the floating panel can be dragged around by its header.
             * @param {string} name - $refs key of the panel component; also the name of the plane state object on the vm (this[name]).
             */
            hook_plane_move(name){
                const viewinfo_header = this.$refs[name].$el.getElementsByClassName("el-card__header")[0];
                viewinfo_header.addEventListener("pointerup", (e)=>{this.view_move_pointer_event(viewinfo_header, e, this[name], this.$refs[name].$el)});
                viewinfo_header.addEventListener("pointerdown", (e)=>{this.view_move_pointer_event(viewinfo_header, e, this[name], this.$refs[name].$el)});
                viewinfo_header.addEventListener("pointermove", (e)=>{this.view_move_pointer_event(viewinfo_header, e, this[name], this.$refs[name].$el)});
                viewinfo_header.addEventListener("pointercancel", (e)=>{this.view_move_pointer_event(viewinfo_header, e, this[name], this.$refs[name].$el)});
                this.setup_plane_corner_resize(this.$refs[name].$el);
            },
            /**
             * Attaches a top-left resize handle to a floating panel: dragging
             * it adjusts width/height while keeping the bottom-right corner
             * fixed (the native CSS resize handle covers the bottom-right).
             * Minimum sizes come from the panel's computed min-width /
             * min-height (falling back to 200x120 px).
             * @param {Element} container - The panel's root (.view-plane) element.
             */
            setup_plane_corner_resize(container){
                const handle = document.createElement("div");
                handle.className = "plane-resize-nw";
                container.appendChild(handle);
                let start = null;
                handle.addEventListener("pointerdown", (e)=>{
                    if(e.button != 0) return;
                    e.preventDefault();
                    e.stopPropagation();
                    handle.setPointerCapture(e.pointerId);
                    const rect = container.getBoundingClientRect();
                    start = {x: e.clientX, y: e.clientY,
                             left: rect.left, top: rect.top,
                             width: rect.width, height: rect.height};
                });
                handle.addEventListener("pointermove", (e)=>{
                    if(start == null) return;
                    e.preventDefault();
                    e.stopPropagation();
                    const style = window.getComputedStyle(container);
                    const min_width  = Math.max(parseFloat(style.minWidth)  || 0, 200);
                    const min_height = Math.max(parseFloat(style.minHeight) || 0, 120);
                    // The bottom-right corner stays fixed: shrink/grow toward
                    // the pointer, clamped to the minimum size and the
                    // viewport's top-left edge.
                    const right = start.left + start.width;
                    const bottom = start.top + start.height;
                    const width  = Math.min(Math.max(right - (start.left + (e.clientX - start.x)), min_width), right);
                    const height = Math.min(Math.max(bottom - (start.top + (e.clientY - start.y)), min_height), bottom);
                    container.style["width"]  = width + "px";
                    container.style["height"] = height + "px";
                    container.style["left"]   = (right - width) + "px";
                    container.style["top"]    = (bottom - height) + "px";
                    container.style["right"]  = "auto";
                    container.style["bottom"] = "auto";
                });
                const finish = (e)=>{
                    if(start == null) return;
                    handle.releasePointerCapture(e.pointerId);
                    start = null;
                };
                handle.addEventListener("pointerup", finish);
                handle.addEventListener("pointercancel", finish);
            },
            /**
             * Register every floating plane with the window manager so the
             * panels behave like desktop windows: opening or clicking a panel
             * raises it to the front and takes the focus, and Escape closes
             * (or docks) the focused panel first, then the one below it, in
             * most-recently-used order.
             *
             * Each entry binds the panel's root element, an is_open predicate
             * (visible and not docked to the bottom) and the close action the
             * window manager runs when Escape targets that panel. A Vue
             * watcher on the predicate keeps the manager's stack in sync no
             * matter which code path opens or closes the panel.
             */
            setup_window_manager(){
                this.window_manager = new WindowManager();
                const windows = [
                    ["node_info_plane", ()=>this.node_info_dlg.show, ()=>{this.node_info_dlg.show = false;}],
                    ["tensor_info_plane", ()=>this.tensor_info_dlg.show, ()=>{this.tensor_info_dlg.show = false;}],
                    ["model_info_plane", ()=>this.model_info_dlg.show, ()=>{this.model_info_dlg.show = false;}],
                    ["search_plane", ()=>this.search_plane.show, ()=>{this.search_plane.show = false;}],
                    ["select_list_plane", ()=>this.select_list_dlg.show, ()=>{this.select_list_dlg.show = false;}],
                    ["viewinfo_view_plane", ()=>this.viewinfo_view_plane.show, ()=>{this.viewinfo_view_plane.show = false;}],
                    ["profile_view_plane", ()=>this.profile_view_plane.show && !this.profile_view_plane.y_pos_bottom_mode, ()=>{this.profile_view_plane_to_bottom();}],
                    ["compare_view_plane", ()=>this.compare_view_plane.show && !this.compare_view_plane.y_pos_bottom_mode, ()=>{this.compare_view_plane_to_bottom();}],
                    ["issuelist_view_plane", ()=>this.issuelist_view_plane.show && !this.issuelist_view_plane.y_pos_bottom_mode, ()=>{this.issuelist_view_plane_to_bottom();}],
                    ["health_check_plane", ()=>this.health_check_dlg.show && !this.health_check_plane.y_pos_bottom_mode, ()=>{this.health_check_dlg_to_bottom();}],
                    ["tree_view_plane", ()=>this.tree_view_dlg.show && !this.tree_view_plane.y_pos_bottom_mode, ()=>{this.tree_view_dlg_to_bottom();}],
                    ["agent_sessions_plane", ()=>this.agent_sessions_plane.show, ()=>{this.agent_sessions_plane.show = false;}],
                    ["agent_new_session_plane", ()=>this.agent_perf_optimization_dlg.show, ()=>{this.agent_perf_optimization_dlg.show = false;}],
                    ["agent_session_detail_plane", ()=>this.agent_session_detail_dlg.show, ()=>{this.agent_session_detail_dlg.show = false;}],
                    ["chat_agent_plane", ()=>this.chat_agent.show, ()=>{this.chat_agent.show = false;}],
                    ["bird_eye_view", ()=>this.bird_eye_view.show, ()=>{this.bird_eye_view.show = false;}],
                ];
                for(const [name, is_open, close] of windows){
                    const element = name == "bird_eye_view"
                        ? document.getElementById("bird-eye-view")
                        : this.$refs[name].$el;
                    if(element == null) continue;
                    this.window_manager.register(name, {element: element, is_open: is_open, close: close});
                    this.$watch(is_open, (open)=>{
                        if(open) this.window_manager.opened(name);
                        else this.window_manager.closed(name);
                    }, {immediate: true});
                }
            },
            /**
             * Install document-level drag&drop handlers: dropping an .onnx
             * file anywhere on the viewer uploads it (progress dialog) and
             * jumps to the create page with the model slot pre-attached; a
             * .json file goes to the trex layers slot instead. Internal
             * drags (no Files payload) are ignored.
             */
            setup_drop_upload(){
                document.addEventListener("dragover", (e)=>{
                    if(e.dataTransfer != null && Array.from(e.dataTransfer.types || []).includes("Files"))
                        e.preventDefault();
                });
                document.addEventListener("drop", (e)=>{
                    if(e.dataTransfer == null || e.dataTransfer.files == null || e.dataTransfer.files.length == 0)
                        return;
                    e.preventDefault();
                    const file = e.dataTransfer.files[0];
                    const lower = file.name.toLowerCase();
                    if(!lower.endsWith(".onnx") && !lower.endsWith(".json")){
                        this.$message({message: "Drop an .onnx model or a trex layers .json to create a view from it.", center: true, showClose: true, type: "warning"});
                        return;
                    }
                    if(lower.endsWith(".onnx")){
                        this.drop_upload_start(file, "onnx_model");
                        return;
                    }
                    // A dropped .json must be a trex engine layer dump; check
                    // BEFORE uploading so a wrong file fails instantly.
                    const reader = new FileReader();
                    reader.onload = ()=>{
                        let parsed = null;
                        try{ parsed = JSON.parse(reader.result); }catch(err){ parsed = null; }
                        if(parsed == null || !Array.isArray(parsed.Layers) || parsed.Layers.length == 0){
                            this.$message({message: "\"" + file.name + "\" is not a TensorRT engine layer dump: a trex view needs a JSON object with a non-empty \"Layers\" list.", center: true, showClose: true, duration: 0, type: "error"});
                            return;
                        }
                        this.drop_upload_start(file, "trex_layerinfo");
                    };
                    reader.onerror = ()=>{
                        this.$message({message: "Failed to read the dropped file.", center: true, showClose: true, type: "error"});
                    };
                    reader.readAsText(file);
                });
            },
            /**
             * Upload a dropped file with a progress dialog, then jump to the
             * create page with the uploaded file pre-attached to the right
             * slot.
             * @param {File} file - The dropped file.
             * @param {string} slot - "onnx_model" or "trex_layerinfo".
             */
            drop_upload_start(file, slot){
                const dlg = this.drop_upload_dlg;
                dlg.filename = file.name;
                dlg.progress = 0;
                dlg.status = "uploading";
                dlg.show = true;

                const data = new FormData();
                data.append("file", file);
                const xhr = new XMLHttpRequest();
                xhr.open("POST", "/api/files/upload/multipart", true);
                xhr.setRequestHeader("file_name", encodeURIComponent(file.name));
                xhr.setRequestHeader("folder", encodeURIComponent("default"));
                xhr.setRequestHeader("description", encodeURIComponent("Uploaded by drag & drop from the viewer."));
                xhr.upload.onprogress = (event)=>{
                    if(event.lengthComputable)
                        dlg.progress = Math.round(event.loaded / event.total * 100);
                };
                xhr.onload = ()=>{
                    let resp = null;
                    try{ resp = JSON.parse(xhr.responseText); }catch(err){ resp = null; }
                    if(resp == null || resp.status != "ok"){
                        dlg.status = "error";
                        this.$message({message: "Upload failed: " + (resp != null ? resp.message : "HTTP " + xhr.status), center: true, showClose: true, type: "error"});
                        return;
                    }
                    dlg.progress = 100;
                    dlg.status = "done";
                    const uploaded = resp.data.file;
                    // The upload endpoints key the name as file_name. Open
                    // the create page in a NEW tab so the viewer stays put.
                    const create_url = "/create?attach_file_id=" + uploaded.file_id +
                                       "&attach_slot=" + slot +
                                       "&attach_name=" + encodeURIComponent(uploaded.file_name || file.name);
                    dlg.create_url = create_url;
                    const opened = window.open(create_url, "_blank");
                    if(opened == null){
                        // Popup blocked: keep the dialog open with a real
                        // link button - a user click is a gesture the
                        // browser never blocks.
                        dlg.status = "blocked";
                        return;
                    }
                    dlg.show = false;
                };
                xhr.onerror = ()=>{
                    dlg.status = "error";
                    this.$message({message: "Upload failed: network error.", center: true, showClose: true, type: "error"});
                };
                xhr.send(data);
            },
            /**
             * Pointer event handler implementing drag-to-move for a floating panel:
             * left-button pointerdown captures the pointer and records the start
             * position, pointermove updates the container's left/top (clamped so
             * part of the header always stays reachable inside the viewport),
             * pointerup releases capture. The drag flag is also dropped when the
             * buttons state reports no pressed button (covers pointercancel and
             * capture loss, e.g. a context menu swallowing the pointerup).
             * Events originating inside elements with class "avoid-pointer-event"
             * are ignored.
             * @param {HTMLElement} elm - Header element that captures/releases the pointer.
             * @param {PointerEvent} e - The pointer event being handled.
             * @param {Object} plane - Panel state object storing pointer_down and down_position.
             * @param {HTMLElement} container - Panel root element whose position is updated.
             */
            view_move_pointer_event(elm, e, plane, container){
                if(e.target.closest(".avoid-pointer-event") != null)
                    return;

                e.preventDefault();
                e.stopPropagation();
                if(e.type == "pointerdown"){
                    if(e.button != 0) return;
                    elm.setPointerCapture(e.pointerId);
                    plane.pointer_down = true;
                    plane.down_position = {
                        x: e.x, y: e.y,
                        cx: container.offsetLeft,
                        cy: container.offsetTop
                    };
                }else if(e.type == "pointermove"){
                    if(plane.pointer_down){
                        if(e.buttons == 0){
                            plane.pointer_down = false;
                            return;
                        }
                        const p = plane.down_position;
                        const left = Math.min(Math.max(e.x - p.x + p.cx, 60 - container.offsetWidth), window.innerWidth - 60);
                        const top  = Math.min(Math.max(e.y - p.y + p.cy, 0), window.innerHeight - 40);
                        container.style["left"] = left + "px";
                        container.style["top"]  = top + "px";
                        // Planes anchored via CSS bottom (agent sessions)
                        // would stretch once an inline top is set - release
                        // the bottom anchor when dragging takes over.
                        container.style["bottom"] = "auto";
                    }
                }else if(e.type == "pointerup" || e.type == "pointercancel"){
                    if(plane.pointer_down){
                        elm.releasePointerCapture(e.pointerId);
                        plane.pointer_down = false;
                    }
                }
            },
            /**
             * Copies a string to the clipboard via a one-shot "copy" event listener and
             * document.execCommand('copy'), then shows a success toast.
             * @param {string} content - Text placed on the clipboard.
             * @param {string} tips - Success message shown to the user.
             */
            copy_content(content, tips){
                /**
                 * One-shot copy event handler: writes `content` as text/plain to the
                 * clipboard data and unregisters itself.
                 * @param {ClipboardEvent} event - The intercepted copy event.
                 */
                const handler = (event)=>{
                    event.clipboardData.setData("text/plain", content);
                    event.preventDefault();
                };
                document.addEventListener('copy', handler, true);
                const copied = document.execCommand('copy');
                // Always unregister (execCommand may not dispatch a copy event
                // at all); a leaked capture listener would hijack the user's
                // next real Ctrl+C.
                document.removeEventListener('copy', handler, true);
                if(!copied){
                    this.$message({message: "Copy failed: the browser blocked clipboard access.", center: true, type: "error"});
                    return;
                }
                this.$message({
                    message: tips,
                    center: true,
                    type: "success"
                });
            },
            /**
             * Click handler for the "copy names" action in the select-list dialog:
             * copies the currently selected nodes' raw names as a quoted,
             * bracketed list string (e.g. ["a", "b"]).
             */
            select_list_copy_names(){
                let names = this.select_list_dlg.current_select_nodes.map((x)=>{return "\"" + x.raw_name + "\"";}).join(", ");
                names = "[" + names + "]";
                this.copy_content(names, "Names have been copied!");
            },
            /**
             * Sends a POST XMLHttpRequest with an optional JSON body and dispatches the
             * server's standard {status, data|message} envelope; shows error toasts on failure.
             * @param {string} url - Endpoint to POST to.
             * @param {?Object} body - Request payload, JSON-serialized; null sends an empty body.
             * @param {?Function} pre_callback - Called with the xhr before the response is parsed.
             * @param {?Function} post_callback - Called with resp.data when resp.status == "ok".
             * @param {?Function} final_callback - Called with the xhr last, regardless of outcome.
             * @param {boolean} show_error - Whether to show an error toast on failures (envelope errors on HTTP 200 are always shown).
             */
            query(url, body=null, pre_callback=null, post_callback=null, final_callback=null, show_error=true){
                const _this = this;
                var xhr = new XMLHttpRequest();
                xhr.open('POST', url, true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                /**
                 * Load handler for the request: parses the JSON envelope, invokes
                 * pre/post/final callbacks, and shows error toasts for envelope or HTTP errors.
                 * @param {ProgressEvent} e - The xhr load event.
                 */
                xhr.onload = function (e) {
                    try {
                        if(pre_callback != null) pre_callback(xhr);
                        // The server answers with the standard envelope on every
                        // status code (validation errors are 400, crashes are 500),
                        // so parse it regardless instead of silently dropping errors.
                        let resp = null;
                        try { resp = JSON.parse(xhr.responseText); } catch (err) { resp = null; }
                        if(resp != null && resp.status == "ok"){
                            if(post_callback != null) post_callback(resp.data);
                        }else if(resp != null && resp.status != null && (xhr.status == 200 || show_error)){
                            _this.$message({
                                message: "Failed to query url: " + url + ", error: " + resp.message,
                                center: true,
                                type: "error"
                            });
                        }else if(show_error){
                            _this.$message({
                                message: "Failed to query url: " + url + ", error: " + xhr.statusText + " (" + xhr.status + ")",
                                center: true,
                                type: "error"
                            });
                        }
                    } finally {
                        // Always restore loading overlays/buttons, even if a
                        // pre/post callback threw.
                        if(final_callback != null) final_callback(xhr);
                    }
                };
                /**
                 * Network-level failure handler: optionally shows a toast and
                 * always runs the final callback, so pollers and loading
                 * overlays driven by it are never stranded.
                 * @param {ProgressEvent} e - The xhr error event (unused).
                 */
                xhr.onerror = function (e) {
                    if(show_error){
                        _this.$message({
                            message: "Network error while querying " + url,
                            center: true,
                            type: "error"
                        });
                    }
                    if(final_callback != null) final_callback(xhr);
                };
                xhr.send(body != null ? JSON.stringify(body) : null);
            },
            /**
             * Clears the kept-nodes list of the select-list dialog.
             */
            kept_nodes_clean(){
                this.select_list_dlg.kept_nodes = [];
            },
            /**
             * Adds a node to the select-list dialog's kept-nodes list (deduplicated by idd),
             * using a display name of the form "idd [optype|input|output] name".
             * @param {number|string} node_id - Node idd, used as key into app.node_mapping.
             */
            add_kept_node(node_id){
                for(const item of this.select_list_dlg.kept_nodes){
                    if(item.idd == node_id)
                        return;
                }
                const node = app.node_mapping[node_id];
                let show_name = node.raw.idd + " [" + node.raw.optype + "] " + node.raw.name;
                if(node.type == "input" || node.type == "output"){
                    show_name = node.raw.idd + " [" + node.type + "] " + node.raw.name;
                }
                this.select_list_dlg.kept_nodes.push({
                    name: show_name,
                    idd: node.raw.idd
                });
            },
            /**
             * Returns a new array containing the elements of the input in reverse order.
             * @param {Array<*>} list - Source array (not modified).
             * @returns {Array<*>} Reversed copy of the array.
             */
            inverse_array(list){
                const result = [];
                for(let i = list.length - 1; i >= 0; --i)
                    result.push(list[i]);
                return result;
            },
            /**
             * Cancel/close handler of the filter-by-keywords dialog: in compare_view
             * mode restores the unfiltered compare-view table, then hides the dialog.
             */
            filter_by_keywords_dlg_clean(){
                if(this.filter_by_keywords_dlg.mode == "compare_view"){
                    this.update_compare_view_table_data(app.graph.kernel_match, this.compare_view_plane.current_groups_order);
                }
                this.filter_by_keywords_dlg.show = false;
            },
            /**
             * Confirm handler of the filter-by-keywords dialog: filters compare-view
             * kernel-match groups by matching the (lower-cased) keywords against the
             * selected columns (Tactic Name / TRT Name / OP Name / OP Type) using the
             * chosen match mode, updates the compare-view table, and hides the dialog.
             * @param {Event} e - The confirm click/submit event; default is prevented.
             */
            filter_by_keywords_dlg_confirm(e){
                e.preventDefault();
                e.stopPropagation();
                const keywords = this.filter_by_keywords_dlg.keywords.toLowerCase();
                const subset_groups = [];
                const filter_columns = {};
                for(const keyword of this.filter_by_keywords_dlg.filter_by_what)
                    filter_columns[keyword] = true;

                const match_func_mapping = {
                    /**
                     * Match predicate: 1 if target contains keywords (case-insensitive), else 0.
                     * @param {?string} target - Candidate string; falsy yields 0.
                     * @param {string} keywords - Lower-cased search text.
                     * @returns {number} 1 on match, 0 otherwise.
                     */
                    "Include": (target, keywords)=>{
                        if(!target) return 0;
                        return target.toLowerCase().indexOf(keywords) != -1 ? 1 : 0;
                    },
                    /**
                     * Match predicate: 1 if target does NOT contain keywords (case-insensitive), else 0.
                     * @param {?string} target - Candidate string; falsy yields 0.
                     * @param {string} keywords - Lower-cased search text.
                     * @returns {number} 1 on match, 0 otherwise.
                     */
                    "Exclude": (target, keywords)=>{
                        if(!target) return 0;
                        return target.toLowerCase().indexOf(keywords) == -1 ? 1 : 0;
                    },
                    /**
                     * Match predicate: 1 if target starts with keywords (case-insensitive), else 0.
                     * @param {?string} target - Candidate string; falsy yields 0.
                     * @param {string} keywords - Lower-cased search text.
                     * @returns {number} 1 on match, 0 otherwise.
                     */
                    "Starts With": (target, keywords)=>{
                        if(!target) return 0;
                        return target.toLowerCase().startsWith(keywords) ? 1 : 0;
                    },
                    /**
                     * Match predicate: 1 if target ends with keywords (case-insensitive), else 0.
                     * @param {?string} target - Candidate string; falsy yields 0.
                     * @param {string} keywords - Lower-cased search text.
                     * @returns {number} 1 on match, 0 otherwise.
                     */
                    "Ends With": (target, keywords)=>{
                        if(!target) return 0;
                        return target.toLowerCase().endsWith(keywords) ? 1 : 0;
                    },
                    /**
                     * Match predicate: 1 if target equals keywords (case-insensitive), else 0.
                     * @param {?string} target - Candidate string; falsy yields 0.
                     * @param {string} keywords - Lower-cased search text.
                     * @returns {number} 1 on match, 0 otherwise.
                     */
                    "Equal To": (target, keywords)=>{
                        if(!target) return 0;
                        return target.toLowerCase() == keywords ? 1 : 0;
                    },
                };
                const match_func = match_func_mapping[this.filter_by_keywords_dlg.filter_mode];
                if(this.filter_by_keywords_dlg.mode == "compare_view"){
                    for(let i = 0; i < app.graph.kernel_match.length; ++i){
                        const group = app.graph.kernel_match[i];
                        let num_matched_profile = 0;
                        for(const profile of group.ThorU){
                            if("Tactic Name" in filter_columns){
                                num_matched_profile += match_func(profile.TacticName, keywords);
                            }

                            if("TRT Name" in filter_columns){
                                num_matched_profile += match_func(profile.Name, keywords);
                            }

                            if("OP Name" in filter_columns){
                                for(const name of profile.ONNXNames)
                                    num_matched_profile += match_func(name, keywords);
                            }

                            if("OP Type" in filter_columns){
                                for(const name of profile.ONNXNames){
                                    if(app.node_name_lookup_table[name])
                                        num_matched_profile += match_func(app.node_name_lookup_table[name].raw.optype, keywords);
                                }
                            }
                        }
                        if(num_matched_profile > 0){
                            subset_groups.push(group);
                        }
                    }
                    this.update_compare_view_table_data(subset_groups);
                }
                this.filter_by_keywords_dlg.show = false;
            },
            /**
             * Drop handler on the kept-nodes area: reads the dragged node idd from the
             * dataTransfer ("selected_node_idd") and adds that node to the kept list.
             * @param {DragEvent} e - The drop event.
             */
            kept_nodes_ondrop(e){
                e.preventDefault();
                const node_id = e.dataTransfer.getData("selected_node_idd");
                if(!node_id) return;
                this.add_kept_node(node_id);
            },
            /**
             * Dragover handler on the kept-nodes area: prevents the default so the
             * element accepts drops.
             * @param {DragEvent} e - The dragover event.
             */
            kept_nodes_dragover(e){
                e.preventDefault();
            },
            /**
             * Dragstart handler for a select-list entry: stores the item's idd in the
             * dataTransfer under "selected_node_idd" for the kept-nodes drop target.
             * @param {DragEvent} event - The dragstart event.
             * @param {Object} item - Select-list entry being dragged (uses item.idd).
             */
            select_list_drag_start(event, item){
                event.dataTransfer.setData("selected_node_idd", item.idd);
            },
            /**
             * Selects the given nodes in the main view (without clearing the existing
             * selection) and smooth-scrolls the first one to the viewport center.
             * @param {...(number|string)} node_ids - Node idds; the first becomes the current node.
             */
            scroll_to_nodes(...node_ids){
                const current_node_id = node_ids.length > 0 ? node_ids[0] : null;
                app.select_nodes_list({clear: false, current_node_id: current_node_id}, node_ids);
                app.scroll_to(current_node_id, "smooth", "center");
            },
            /**
             * Opens the node info dialog for the given node (thin wrapper around
             * show_node_info_dlg).
             * @param {Object} node - Graph node object.
             */
            show_node(node){
                this.show_node_info_dlg(node);
                // if(node.type == "input" || node.type == "output"){
                // this.show_model_info_dlg(app.inputs, app.outputs);
                // }else if(node.type == "operation"){
                // this.show_node_info_dlg(node);
                // }
            },
            /**
             * Precomputes row orderings for the compare-view and profile-view tables:
             * default order plus orders sorted by total ThorU latency, ThorU-OrinX latency
             * gap ("issue"), and relative percentage difference for kernel-match groups,
             * and default/max-latency orders for layerinfo (and compared layerinfo) rows.
             * Also sets the with_profile_data / have_logfile flags.
             */
            init_table_order(){
                if(this.with_kernel_match_report){
                    const max_issue_indexs   = [];
                    const max_latency_indexs = [];
                    const default_groups_order = [];
                    const max_percentage_indexs = [];
                    for(let i = 0; i < app.graph.kernel_match.length; ++i){
                        default_groups_order.push(i);

                        const group = app.graph.kernel_match[i];
                        const ThorU = group.ThorU;
                        const OrinX = group.OrinX;
                        const max_num_items = Math.max(ThorU.length, OrinX.length);
                        let ThorU_latency_total = 0;
                        let OrinX_latency_total = 0;
                        for(let j = 0; j < max_num_items; ++j){
                            let thoru_item = ThorU[j];
                            let orinx_item = OrinX[j];
                            ThorU_latency_total += thoru_item && thoru_item.profile ? thoru_item.profile.averageMs : 0;
                            OrinX_latency_total += orinx_item && orinx_item.profile ? orinx_item.profile.averageMs : 0;
                        }
                        max_latency_indexs.push([i, ThorU_latency_total]);
                        // max_issue_indexs.push([i, ThorU_latency_total + (ThorU_latency_total > OrinX_latency_total ? 10000 : 0)]);
                        max_issue_indexs.push([i, ThorU_latency_total - OrinX_latency_total]);
                        max_percentage_indexs.push([i, ThorU_latency_total !== 0 ? (OrinX_latency_total - ThorU_latency_total) / ThorU_latency_total : 0]);
                    }
                
                    this.compare_view_plane.default_groups_order = default_groups_order;
                    max_latency_indexs.sort((a, b)=>{return b[1] - a[1]});
                    max_issue_indexs.sort((a, b)=>{return b[1] - a[1]});
                    max_percentage_indexs.sort((a, b)=>{return a[1] - b[1]});

                    const max_latency_order = [];
                    const max_issue_order   = [];
                    const max_percentage_order = [];
                    for(let i = 0; i < max_latency_indexs.length; ++i){
                        max_latency_order.push(max_latency_indexs[i][0]);
                        max_issue_order.push(max_issue_indexs[i][0]);
                        max_percentage_order.push(max_percentage_indexs[i][0]);
                    }
                    this.compare_view_plane.max_latency_groups_order    = max_latency_order;
                    this.compare_view_plane.max_issue_groups_order      = max_issue_order;
                    this.compare_view_plane.max_percentage_groups_order = max_percentage_order;
                };

                this.with_profile_data = app.graph.layerinfo != null;
                this.have_logfile = app.graph.buildlog_meta != null;
                if(this.with_profile_data){
                    const profile_default_order = [];
                    const profile_latency_indices = [];
                    const profile_latency_order = [];
                    for(let i = 0; i < app.graph.layerinfo.Layers.length; ++i){
                        profile_default_order.push(i);

                        const layer = app.graph.layerinfo.Layers[i];
                        const profile = layer.Profile != null ? layer.Profile : (app.graph.profile != null ? app.graph.profile[layer.Name] : null);
                        profile_latency_indices.push([i, profile ? profile.averageMs : 0]);
                    }
                    profile_latency_indices.sort((a, b)=>{return b[1] - a[1]});

                    for(const item of profile_latency_indices)
                        profile_latency_order.push(item[0]);

                    this.profile_view_plane.default_order = profile_default_order;
                    this.profile_view_plane.current_order = profile_latency_order.slice();
                    this.profile_view_plane.max_latency_order = profile_latency_order;
                }

                if(this.with_kernel_match_report){
                    const profile_default_order_compared = [];
                    const profile_latency_indices_compared = [];
                    const profile_latency_order_compared = [];
                    for(let i = 0; i < app.graph.layerinfo_compared.Layers.length; ++i){
                        profile_default_order_compared.push(i);

                        const layer = app.graph.layerinfo_compared.Layers[i];
                        const profile = layer.Profile != null ? layer.Profile : (app.graph.profile_compared != null ? app.graph.profile_compared[layer.Name] : null);
                        profile_latency_indices_compared.push([i, profile ? profile.averageMs : 0]);
                    }
                    profile_latency_indices_compared.sort((a, b)=>{return b[1] - a[1]});

                    for(const item of profile_latency_indices_compared)
                        profile_latency_order_compared.push(item[0]);

                    this.profile_view_plane.default_order_compared = profile_default_order_compared;
                    this.profile_view_plane.current_order_compared = profile_latency_order_compared.slice();
                    this.profile_view_plane.max_latency_order_compared = profile_latency_order_compared;
                }
            },
            /**
             * Scrolls an Element-UI table so the given row lands near the top (two rows
             * of context above, accounting for expanded row heights) and sets it as the
             * table's current row.
             * @param {Object} table - el-table component instance (uses bodyWrapper, tableData, setCurrentRow).
             * @param {number} row_index - Zero-based index of the target row.
             */
            table_scroll_to(table, row_index){
                const expandedRows = table.bodyWrapper.querySelectorAll(".el-table__expanded-cell");
                const theTableRows = table.bodyWrapper.querySelectorAll(".el-table__body tbody .el-table__row");
                let totalHeight = 0;
                for (let i = 0; i < Math.max(0, row_index - 2); i++) {
                    totalHeight += theTableRows[i].getBoundingClientRect().height;
                    if (expandedRows[i]) {
                        totalHeight += expandedRows[i].getBoundingClientRect().height;
                    }
                }
                table.bodyWrapper.scrollTop = totalHeight;
                table.setCurrentRow(table.tableData[row_index]);
            },
            /**
             * Populates and shows the model info dialog with the model's inputs and
             * outputs; optionally hides the node-info dialog and/or the view-info
             * panel. Each IO entry carries the one-line summary shown in the row's
             * input box ("shape [precision] name") plus the name/shape/precision
             * fields and the expend flag backing the row's expandable detail pane.
             * @param {boolean} close_node_info_dlg - Hide the node info dialog when true.
             * @param {boolean} close_view_info_dlg - Hide the view-info panel when true.
             */
            show_model_info_dlg(close_node_info_dlg=false, close_view_info_dlg=false){
                /**
                 * Build one displayable IO entry from a graph input/output node.
                 * @param {Object} io - Layout instance whose raw tensor is summarized.
                 * @returns {Object} Entry with title, name, shape, precision, node_id, expend.
                 */
                const io_entry = (io)=>{
                    const info = app.format_shape(io.raw, true, "shape_left");
                    return {
                        title: (info ? info + " " : "") + io.raw.name,
                        name: io.raw.name,
                        shape: io.raw.shape ? app.shape_to_string(io.raw.shape) : "unknown",
                        precision: io.raw.dtype || "unknown",
                        node_id: io.raw.idd,
                        expend: false
                    };
                };
                const inputs_processed = app.inputs.map(io_entry);
                const outputs_processed = app.outputs.map(io_entry);

                this.model_info_dlg.input = inputs_processed;
                this.model_info_dlg.output = outputs_processed;
                this.model_info_dlg.show = true;
                if(close_view_info_dlg){
                    this.viewinfo_view_plane.show = false;
                }

                if(close_node_info_dlg){
                    this.node_info_dlg.show = false;
                }
            },
            /**
             * Computes the product of all dimensions of a shape (total element count).
             * @param {?Array<number>} shape - Dimension sizes; falsy yields 0.
             * @returns {number} Product of the dimensions, or 0 when shape is falsy.
             */
            product(shape){
                if(shape){
                    let total_element = 1;
                    for(const d of shape)
                        total_element *= d;
                    return total_element;
                }else{
                    return 0;
                }
            },
            /**
             * Populates and opens the tensor info dialog with the deduplicated producer
             * (from) and consumer (to) node lists of the given tensor edges; the first
             * tensor becomes the dialog's current tensor. No-op when called with none.
             * @param {...Object} tensors - Tensor edge objects with from/to node references and idd.
             */
            show_tensor_info_dlg(...tensors){
                if(tensors.length == 0) return;

                const producers = [];
                const consumers = [];
                for(const tensor of tensors){
                    if(producers.find((x)=>{return x.node_idd == tensor.from.raw.idd}) == null){
                        producers.push({
                            node_idd: tensor.from.raw.idd,
                            node_name: tensor.from.raw.name,
                            node_optype: tensor.from.raw.optype
                        });
                    }
                    if(consumers.find((x)=>{return x.node_idd == tensor.to.raw.idd}) == null){
                        consumers.push({
                            node_idd: tensor.to.raw.idd,
                            node_name: tensor.to.raw.name,
                            node_optype: tensor.to.raw.optype
                        });
                    }
                }
                this.tensor_info_dlg.current_tensor = tensors[0];
                this.tensor_info_dlg.current_tensor_id = tensors[0].idd;
                this.tensor_info_dlg.producers = producers;
                this.tensor_info_dlg.consumers = consumers;
                this.tensor_info_dlg.show = true;
            },
            /**
             * Builds and opens the node info dialog: resolves each input either as an
             * initializer entry (with data preview, metrics, and expanded values for
             * Reshape/Split/Resize/Slice) or a variable entry (with producer node refs),
             * builds output entries with consumer refs, attaches processed profile lists,
             * falling back to node name). Also hides the tensor info dialog.
             * @param {Object} node - Graph node whose details are shown (uses node.raw).
             */
            show_node_info_dlg(node){
                this.tensor_info_dlg.show = false;
                const metadata = app.metadata[node.raw.optype];
                /**
                 * Label for the i-th IO row of the dialog: the ONNX schema
                 * name (with a trailing colon) while the op's metadata covers
                 * index i, blank for variadic rows beyond the schema, and a
                 * generic "<prefix><i>:" when the op has no schema names.
                 * @param {?Array<Object>} schema_list - metadata.inputs or metadata.outputs (null without metadata).
                 * @param {string} prefix - Fallback prefix ("input"/"output").
                 * @param {number} i - IO index on the node.
                 * @returns {string} Display label ("" for unnamed variadic rows).
                 */
                const io_label = (schema_list, prefix, i)=>{
                    if(schema_list == null || schema_list.length == 0) return prefix + i + ":";
                    return i < schema_list.length ? schema_list[i].name + ":" : "";
                };
                let current_inputs_value = [];
                const specific_full_expend = node.raw.optype in {Reshape:1, Split:1, Resize:1, Slice:1};
                for(let i = 0; i < (node.raw.input ? node.raw.input.length : 0); ++i){
                    const label = io_label(metadata ? metadata.inputs : null, "input", i);

                    if(node.raw.input[i] in app.initializer_by_name){
                        const init = app.initializer_by_name[node.raw.input[i]];
                        let expend_value = init.name;
                        if(specific_full_expend){
                            expend_value = "[" + init.data_view.join(", ") + "]";
                        }else if(init.shape.length == 0 || init.shape.length == 1 && init.shape[0] == 1){
                            expend_value = init.data_view[0];
                        }
                        let metrics = null;
                        if(init.metrics){
                            const metrics_array = [];
                            for(const key in init.metrics){
                                metrics_array.push({"name": key, "value": init.metrics[key]})
                            }
                            metrics = metrics_array.map(x=>x.name + ": " + (typeof(x.value) == "string" ? x.value : x.value.toFixed(5))).join("<br/>");
                        }
                        let data_view = init.data_view;
                        if(init.dtype == "float32" || init.dtype == "float16"){
                            if(data_view != null && data_view.length > 0 && typeof(data_view[0]) != "string")
                                data_view = data_view.map((x)=>x.toFixed(5));
                        }

                        current_inputs_value.push({
                            category: "initializer",
                            metrics: metrics,
                            shape: init.shape,
                            dtype: init.dtype,
                            name: init.name,
                            expend: false,
                            total_element: this.product(init.shape),
                            data_view: data_view,
                            title: expend_value,
                            reference_nodes: [],
                            reference_nodes_optype: [],
                            label: label
                        })
                    }else{
                        const node_ids = [];
                        const node_optypes = [];
                        if(node.raw.input[i] in app.nodes_by_output){
                            for(const item of app.nodes_by_output[node.raw.input[i]]){
                                node_ids.push(item.raw.idd);
                                node_optypes.push(item.raw.optype);
                            }
                        }

                        const shape_info = app.tensor_info_map[node.raw.input[i]];
                        current_inputs_value.push({
                            category: "variable",
                            shape: shape_info ? shape_info.shape : [],
                            dtype: shape_info ? shape_info.dtype : "unknow",
                            name: node.raw.input[i],
                            total_element: this.product(shape_info ? shape_info.shape : null),
                            data_view: [],
                            expend: false,
                            title: node.raw.input[i],
                            reference_nodes: node_ids,
                            reference_nodes_optype: node_optypes,
                            label: label
                        })
                    }
                }
                
                let current_outputs_value = [];
                for(let i = 0; i < (node.raw.output ? node.raw.output.length : 0); ++i){
                    const label = io_label(metadata ? metadata.outputs : null, "output", i);

                    const node_ids = [];
                    const node_optypes = [];
                    if(node.raw.output[i] in app.nodes_by_input){
                        for(const item of app.nodes_by_input[node.raw.output[i]]){
                            node_ids.push(item.raw.idd);
                            node_optypes.push(item.raw.optype);
                        }
                    }
                    
                    const shape_info = app.tensor_info_map[node.raw.output[i]];
                    current_outputs_value.push({
                        category: "variable",
                        shape: shape_info ? shape_info.shape : [],
                        dtype: shape_info ? shape_info.dtype : "unknow",
                        total_element: this.product(shape_info ? shape_info.shape : null),
                        name: node.raw.output[i],
                        title: node.raw.output[i],
                        label: label,
                        expend: false,
                        data_view: [],
                        reference_nodes: node_ids,
                        reference_nodes_optype: node_optypes,
                    });
                }

                /**
                 * Copies each profile, adding details_title (pretty-printed JSON of the
                 * profile) and an expend=false flag for the dialog's expand toggle.
                 * @param {Array<Object>} profiles - Raw profile records from the node.
                 * @returns {Array<Object>} New array of augmented profile copies.
                 */
                const process_profiles = (profiles)=>{
                    const result = [];
                    for(const profile of profiles){
                        const new_profile = Object.assign({}, profile);
                        new_profile.details_title = JSON.stringify(profile, null, 2); //"Inputs: " + profile.Inputs.map((x)=>{return x["Format/Datatype"]}).join(",") + "  Outputs: " + profile.Outputs.map((x)=>{return x["Format/Datatype"]}).join(",");
                        new_profile.expend = false;
                        result.push(new_profile);
                    }
                    return result;
                };

                this.node_info_dlg.current_inputs_value  = current_inputs_value;
                this.node_info_dlg.current_outputs_value = current_outputs_value;
                this.node_info_dlg.current_profile_list = process_profiles(node.raw.profiles);
                this.node_info_dlg.current_profile_compared_list = Object.assign([], process_profiles(node.raw.profiles_compared));

                this.node_info_dlg.current_node = node;
                this.node_info_dlg.current_node_id = node.raw.idd;
                this.node_info_dlg.show = true;
            },
            /**
             * Human-readable operator domain for the node info Properties:
             * says where the op comes from even when the exporter left the
             * domain empty (the ONNX default domain).
             * @param {Object} node - Layouted graph node (raw.domain).
             * @returns {string} "ai.onnx (standard)" for the default/standard
             *     domains, or "<domain> (custom)" for plugin/custom ops.
             */
            node_domain_display(node){
                const standard = {"": true, "ai.onnx": true, "ai.onnx.ml": true, "ai.onnx.preview.training": true};
                const domain = (node != null && node.raw != null && node.raw.domain != null) ? node.raw.domain : "";
                if(domain in standard)
                    return (domain === "" ? "ai.onnx" : domain) + " (standard)";
                return domain + " (custom)";
            },
            /**
             * Click handler toggling a tensor entry's expend flag (expands/collapses its
             * data view in the node info dialog).
             * @param {Object} tensor - Input/output entry from the node info dialog.
             */
            expend_node_tensor(tensor){
                tensor.expend = !tensor.expend;
            },
            /**
             * Toolbar handler: builds the subgraph-extraction URL and matching wget
             * command from the currently selected node ids, then shows the
             * extract-subgraph dialog; warns and aborts when nothing is selected.
             */
            download_current_selected_nodes_as_a_model(){
                if(this.app.selected_nodes.length == 0){
                    this.$message({
                        message: 'Please select the node first to create a subgraph.',
                        center: true,
                        type: "warning"
                    });
                    return;
                }
                const file_url = "/subgraph/" + app.view_id + "?layerids=" + this.app.selected_nodes.map((a)=>{return a.raw.idd;}).join(",");
                this.extract_subgraph_dlg.file_url = file_url;
                this.extract_subgraph_dlg.wget_cmd = "wget \"" + location.origin + file_url + "\" -O view" + app.view_id + "_subgraph" + this.app.selected_nodes.length + ".onnx";
                this.extract_subgraph_dlg.show = true;
            },
            /**
             * Toolbar button dispatcher: maps a function-button id (e.g.
             * "open-search-view", "open-compare-view") to its handler and invokes it.
             * @param {string} func - Function button identifier.
             */
            function_button_click(func){
                const funcs = {
                    "open-search-view": this.open_search_plane,
                    "open-bird-eye-view": ()=>{
                        this.bird_eye_view.show = !this.bird_eye_view.show;
                        if(this.bird_eye_view.show) app.bev.refresh();
                    },
                    "open-select-list-view": ()=>{this.select_list_dlg.show = !this.select_list_dlg.show;},
                    "open-profile-view": ()=>{this.open_profile_view_plane();},
                    "open-compare-view": this.open_compare_view_plane,
                    "open-fork-view": this.open_fork_view,
                    "open-issuelist-view": this.issuelist_view_plane_to_bottom,
                    "open-viewinfo-view": ()=>{this.viewinfo_view_plane.show = !this.viewinfo_view_plane.show;},
                    "download-current-selected-nodes-as-a-model": this.download_current_selected_nodes_as_a_model,
                    "open-health-check-view": this.open_health_check_view,
                    "open-tree-view": this.open_tree_view,
                    "extract-subgraphs-basedon-layerinfo": this.extract_subgraphs_basedon_layerinfo,
                };
                funcs[func]();
            },
            /**
             * Selects the nodes whose ONNX names resolve via the lookup table (clearing
             * the previous selection) and smooth-scrolls to the given current node.
             * @param {?(number|string)} current_node_id - Node idd to center on; null skips scrolling.
             * @param {Array<string>} onnx_node_names - ONNX node names to select.
             * @param {string} render_style - Selection render style passed to app.select_nodes (default "major").
             */
            scroll_to_and_select_onnx_nodes_by_name(current_node_id, onnx_node_names, render_style = "major"){
                const select_nodes = [];
                for(const node_name of onnx_node_names){
                    if(node_name in app.node_name_lookup_table)
                        select_nodes.push(app.node_name_lookup_table[node_name].raw.idd);
                }

                app.select_nodes_list({clear: true, render_style: render_style, current_node_id: current_node_id}, select_nodes);
                if(current_node_id != null)
                    app.scroll_to(current_node_id, "smooth", "center");
            },
            /**
             * Smooth-scrolls the main view to center the given tensor; no-op on null.
             * @param {?Object} tensor - Tensor edge object to scroll to.
             */
            scroll_to_tensor(tensor){
                if(tensor != null){
                    app.scroll_to_tensor(tensor, "smooth", "center");
                }
            },
            /**
             * Click handler on a select-list row: previews the node or adds it to the
             * selection, scrolls it to center, and opens its node info dialog.
             * @param {Object} item - Select-list entry (uses item.idd).
             * @param {boolean} preview - True to preview only; false to add to the selection.
             */
            select_list_item_click(item, preview){
                if(preview){
                    app.preview_nodes(item.idd);
                }else{
                    app.select_nodes({clear: false}, item.idd);
                }
                app.scroll_to(item.idd, "smooth", "center");
                this.show_node(app.node_mapping[item.idd]);
            },
            /**
             * Rebuilds the select-list dialog's current-selection entries from node
             * objects, formatting display names as "idd [optype|input|output] name".
             * @param {Array<Object>} selected_nodes - Currently selected graph nodes.
             */
            update_select_dlg(selected_nodes){
                // The chat agent's floating "add to current session" menu
                // follows the selection state.
                if(this.chat_update_selection_menu != null)
                    this.chat_update_selection_menu();
                const nodes = [];
                for(const node of selected_nodes){
                    let show_name = node.raw.idd + " [" + node.raw.optype + "] " + node.raw.name;
                    if(node.type == "input" || node.type == "output"){
                        show_name = node.raw.idd + " [" + node.type + "] " + node.raw.name;
                    }
                    nodes.push({
                        name: show_name,
                        raw_name: node.raw.name,
                        idd: node.raw.idd
                    });
                }
                this.select_list_dlg.current_select_nodes = nodes;
                this.select_list_dlg.display_limit = 300;
            },
            /**
             * Expand the select-list pill view by another batch of entries
             * (the list renders at most display_limit pills at a time).
             */
            select_list_show_more(){
                this.select_list_dlg.display_limit += 300;
            },
            /**
             * Clear the whole graph selection from the select-list toolbar.
             */
            select_list_clear_selection(){
                app.select_nodes({clear: true});
            },
            /**
             * Renders an edge into the subgraph-preview SVG: builds a cubic-bezier path
             * (padding the point list to a multiple of 3, clamping the first point to
             * the source node's width), inserts the visible path plus an invisible
             * duplicate that handles pointerdown clicks via edge_click, and adds an
             * optional "shape [dtype]" label. Mutates edge.line_element and
             * edge.label_text_element.
             * @param {SVGElement} screen - SVG container the elements are inserted into.
             * @param {Object} edge - Edge object with points, from node, shape, dtype, x/y.
             * @param {number} px - X offset (pixels) added to all coordinates.
             * @param {number} py - Y offset (pixels) added to all coordinates.
             */
            draw_link(screen, edge, px, py){
                const points = edge.points;
                const line = document.createElementNS("http://www.w3.org/2000/svg", "path");
        
                if(points.length > 0){
                    if(points[0].x > edge.from.x + edge.from.width * 0.5)
                        points[0].x = edge.from.x + edge.from.width * 0.5;
                    else if(points[0].x < edge.from.x - edge.from.width * 0.5)
                        points[0].x = edge.from.x - edge.from.width * 0.5;
                }
                
                if(points.length % 3 != 0){
                    const num = 3 - (points.length % 3);
                    for(let i = 0; i <  num; ++i){
                        points.push(points[points.length - 1]);
                    }
                }
        
                let line_argument = "M" + (points[0].x + px) + " " + (points[0].y + py);
                let i = 0
                for(; i + 3 <= points.length; i += 3){
                    const a = points[i + 0];
                    const b = points[i + 1];
                    const c = points[i + 2];
                    line_argument += " C" + (a.x + px) + " " + (a.y + py) + " " + (b.x + px) + " " + (b.y + py) + " " + (c.x + px) + " " + (c.y + py);
                }
                
                for(; i < points.length; ++i){
                    const a = points[i];
                    line_argument += " L" + (a.x + px) + " " + (a.y + py);
                }
                line.setAttribute("d", line_argument);
                const copied_line = line.cloneNode(true);
                
                line.classList.add("g-node-link");
                line.setAttribute("marker-end", "url(#arrow)");
                edge.label_text_element = null;
                edge.line_element = line;

                // Same normalization as the main view: symbolic dims render as "?".
                const edge_shape_string = edge.shape != null ? edge.shape.map(x=>(typeof x == 'number' ? x : "?")).join("x") : "";
                const edge_dtype_string = edge.dtype != null ? edge.dtype : "";
                let show_name = null;
                if(edge_shape_string != "" || edge_dtype_string != ""){
                    if(edge_dtype_string != "")
                        show_name = "{shape} [{dtype}]".replaceAll("{shape}", edge_shape_string).replaceAll("{dtype}", edge_dtype_string);
                    else
                        show_name = edge_shape_string;
                }

                if(show_name){
                    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
                    text.setAttribute("transform", "translate(" + (edge.x + px) + "," + (edge.y + py - 10) + ")");
                    text.classList.add("g-node-link-shape");
                    const span = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
                    span.setAttribute("xml:space", "preserve");
                    span.setAttribute("dy", "1em");
                    span.setAttribute("x", "1");
                    span.textContent = show_name;
                    text.appendChild(span);
                    edge.label_text_element = text;
                    screen.insertBefore(text, screen.firstChild);
                }

                copied_line.classList.add("g-node-link-copyed");
                copied_line.addEventListener("pointerdown", (e)=>{
                    e.preventDefault();
                    e.stopPropagation();
                    this.edge_click(edge, e);
                });
        
                screen.insertBefore(copied_line, screen.firstChild);
                screen.insertBefore(line, screen.firstChild);
            },
            /**
             * Click handler for subgraph-preview edges: with ctrl/meta held, toggles the
             * edge in the multi-selection and re-highlights the selected edges' code;
             * otherwise clears focus, highlights the code range mapped to the edge's
             * variable name, and makes this edge the single selection.
             * @param {Object} edge - Edge object (uses name and line_element).
             * @param {PointerEvent} e - Triggering pointer event; may be undefined when called programmatically.
             */
            edge_click(edge, e) {
                if (e && (e.ctrlKey || e.metaKey)) {
                    const idx = this.subgraph_preview_dlg.selected_edges.indexOf(edge);
                    if (idx >= 0) {
                        edge.line_element.classList.remove("g-node-link-highlight");
                        this.subgraph_preview_dlg.selected_edges.splice(idx, 1);
                    } else {
                        this.subgraph_preview_dlg.selected_edges.push(edge);
                        edge.line_element.classList.add("g-node-link-highlight");
                    }
                    this.subgraph_preview_highlight_selected_edges_code();
                    this.$refs.subgraph_preview_div.focus();
                    return;
                }

                this.subgraph_preview_clean_focused();
                if (this.subgraph_preview_code_metas != null) {
                    var ranges;
                    if (this.subgraph_preview_code_metas.vars_code_mapping[edge.name] != null) {
                        ranges = this.subgraph_preview_code_metas.vars_code_mapping[edge.name];
                    }
                    this.subgraph_preview_highlight_code(ranges);
                }

                this.subgraph_preview_dlg.selected_edges = [edge];
                for(const edge of this.subgraph_preview_dlg.selected_edges)
                    edge.line_element.classList.add("g-node-link-highlight");
            },
            /**
             * Renders a node into the subgraph-preview SVG as a rounded rect with a title
             * (I/O tensors get simplified titles; operators get an optype fill color),
             * stores screen position and element on the node, and attaches a pointerdown
             * handler implementing selection: I/O nodes delegate to edge_click, right
             * click focuses without clearing, ctrl/meta toggles multi-selection, plain
             * click selects the node and highlights its mapped code range.
             * @param {SVGElement} screen - SVG container the node group is appended to.
             * @param {Object} node - Preview node with raw data, type, x/y, width/height.
             * @param {number} px - X offset (pixels) added to node coordinates.
             * @param {number} py - Y offset (pixels) added to node coordinates.
             */
            draw_node(screen, node, px, py){
                const raw = node.raw;
                const title = document.createElementNS("http://www.w3.org/2000/svg", "text");
                const isIOTensor = node.type == "input" || node.type == "output";
                const className  = isIOTensor ? "io-tensor-node" : "operator-node";
                title.textContent = isIOTensor ? app.simplify_title(raw.name) : raw.name;
                title.setAttribute("x", 5);
                title.setAttribute("y", 19);
                title.classList.add("g-node-title");
        
                let left = node.x - node.width  * 0.5 + px;
                let top  = node.y - node.height * 0.5 + 1 + py;
        
                const body = document.createElementNS("http://www.w3.org/2000/svg", "g");
                body.setAttribute("transform", "translate(" + left + "," + top + ")");
                node.screen_left = left;
                node.screen_top = top;
                body.classList.add("g-node");
                body.classList.add(className);
                const background = document.createElementNS("http://www.w3.org/2000/svg", "rect");
                background.setAttribute("x", 0);
                background.setAttribute("y", 0);
                background.setAttribute("rx", 5);
                background.classList.add("g-node-background");
                background.setAttribute("width",  node.width);
                background.setAttribute("height", node.height);
        
                if(!isIOTensor){
                    if(raw.optype in node_color_formater){
                        background.style["fill"] = node_color_formater[raw.optype].fill;
                    }
                    // background.style["fill"] = raw.optype in node_color_formater ? node_color_formater[raw.optype].fill : "#000";
                }
        
                node.element = body;
                body.appendChild(background);
                body.appendChild(title);
                screen.appendChild(body);
        
                body.addEventListener("pointerdown", (e)=>{
                    e.preventDefault();
                    e.stopPropagation();

                    if(node.type == "input"){
                        this.edge_click(node.outputs[0]);
                        this.subgraph_preview_dlg.selected_nodes = [node];
                        for(const n of this.subgraph_preview_dlg.selected_nodes)
                            n.element.classList.add("g-node-focused-highlight");
                        return;
                    }else if(node.type == "output"){
                        this.edge_click(node.inputs[0]);
                        this.subgraph_preview_dlg.selected_nodes = [node];
                        for(const n of this.subgraph_preview_dlg.selected_nodes)
                            n.element.classList.add("g-node-focused-highlight");
                        return;
                    }

                    if (e.button === 2) {
                        if (this.subgraph_preview_dlg.selected_nodes.indexOf(node) >= 0)
                            return;
                        this.subgraph_preview_clean_focused();
                        this.subgraph_preview_dlg.selected_nodes = [node];
                        node.element.classList.add("g-node-focused-highlight");
                        this.subgraph_preview_highlight_selected_nodes_code();
                        return;
                    }

                    if (e.ctrlKey || e.metaKey) {
                        const idx = this.subgraph_preview_dlg.selected_nodes.indexOf(node);
                        if (idx >= 0) {
                            node.element.classList.remove("g-node-focused-highlight");
                            this.subgraph_preview_dlg.selected_nodes.splice(idx, 1);
                        } else {
                            node.element.classList.add("g-node-focused-highlight");
                            this.subgraph_preview_dlg.selected_nodes.push(node);
                        }
                        this.subgraph_preview_highlight_selected_nodes_code();
                        this.$refs.subgraph_preview_div.focus();
                        return;
                    }

                    this.subgraph_preview_clean_focused();
                    if(this.subgraph_preview_code_metas != null){
                        if(this.subgraph_preview_code_metas.nodes_codeline_mapping[node.raw.idd] != null){
                            var ranges;
                            if(this.subgraph_preview_code_metas.nodes_code_mapping[node.raw.idd] != null){
                                ranges = [this.subgraph_preview_code_metas.nodes_code_mapping[node.raw.idd]];
                            }
                            this.subgraph_preview_highlight_code(ranges);
                        }
                    }
                    this.subgraph_preview_dlg.selected_nodes = [node];
                    for(const n of this.subgraph_preview_dlg.selected_nodes)
                        n.element.classList.add("g-node-focused-highlight");
                    this.$refs.subgraph_preview_div.focus();
                });
            },
            /**
             * Pointerdown handler on the horizontal resize bar between the left and
             * middle panes of the subgraph preview: captures the pointer, records the
             * start position, and installs document-level pointermove/pointerup/
             * pointercancel listeners that resize the panes (as percentage widths) and
             * clean themselves up when the drag ends.
             * @param {number} index - Resize bar index; only 0 and 1 are handled (resizing logic applies to index 0).
             * @param {PointerEvent} e - The pointerdown event on the bar.
             */
            horizontal_resize_bar_mouse_down(index, e){
                if(index !== 0 && index !== 1) return;

                const parent = e.target.parentElement;
                const leftEls = parent.getElementsByClassName("horizontal-resize-left-plane");
                const middleEls = parent.getElementsByClassName("horizontal-resize-middle-plane");
                if(leftEls.length == 0 || middleEls.length == 0) return;

                e.preventDefault();
                e.stopPropagation();

                const left_box = leftEls[0].getBoundingClientRect();
                const middle_box = middleEls[0].getBoundingClientRect();

                const target = e.target;
                try { target.setPointerCapture(e.pointerId); } catch (err) {}
                this.subgraph_preview_dlg.horizontal_resize.down = true;
                this.subgraph_preview_dlg.horizontal_resize.down_position = { x: e.x, y: e.y };

                const MIN_LEFT = 150;
                const MIN_MIDDLE = 100;

                const total_panels = left_box.width + middle_box.width;
                /**
                 * Computes new left/middle pane widths from the horizontal drag delta
                 * (clamped to minimum widths) and applies them as percentage strings to
                 * this.horizontal_resize_bar.
                 * @param {number} x - Current pointer clientX in pixels.
                 * @param {number} y - Current pointer clientY in pixels (unused).
                 */
                const adjust_size = (x, y)=>{
                    const dpos = this.subgraph_preview_dlg.horizontal_resize.down_position;
                    let width_delta = x - dpos.x;

                    let new_left, new_middle;

                    if(index == 0){
                        new_left = Math.max(left_box.width + width_delta, MIN_LEFT);
                        new_middle = total_panels - new_left;

                        if(new_middle < MIN_MIDDLE){
                            new_middle = MIN_MIDDLE;
                            new_left = total_panels - MIN_MIDDLE;
                        }
                    }
                    const leftPct = (new_left / (total_panels + 11) * 100);
                    const middlePct = (new_middle / (total_panels + 11) * 100);
                    this.horizontal_resize_bar.left_width = leftPct + "%";
                    this.horizontal_resize_bar.middle_width = middlePct + "%";
                };

                /**
                 * Ends the resize drag: clears the down flag, releases pointer capture,
                 * and removes the document-level pointermove/pointerup/pointercancel listeners.
                 */
                const cleanup = ()=>{
                    this.subgraph_preview_dlg.horizontal_resize.down = false;
                    try { target.releasePointerCapture && target.releasePointerCapture(pointerId); } catch (err) {}
                    document.removeEventListener("pointermove", pointerup_move, true);
                    document.removeEventListener("pointerup", pointerup_handler, true);
                    document.removeEventListener("pointercancel", pointerup_handler, true);
                };

                const pointerId = e.pointerId;
                const DRAG_THRESHOLD_PX = 3;
                /**
                 * Document-level pointermove handler during the resize drag: for the
                 * captured pointer only, resizes the panes once movement exceeds a 3 px
                 * threshold.
                 * @param {PointerEvent} local_e - The pointermove event.
                 */
                const pointerup_move = (local_e)=>{
                    if (local_e.pointerId !== pointerId) return;
                    local_e.preventDefault();
                    local_e.stopPropagation();
                    if (!this.subgraph_preview_dlg.horizontal_resize.down) return;
                    const dpos = this.subgraph_preview_dlg.horizontal_resize.down_position;
                    if (Math.abs(local_e.x - dpos.x) < DRAG_THRESHOLD_PX) return;
                    adjust_size(local_e.x, local_e.y);
                };

                /**
                 * Document-level pointerup/pointercancel handler: for the captured
                 * pointer only, ends the resize drag via cleanup().
                 * @param {PointerEvent} local_e - The pointerup or pointercancel event.
                 */
                const pointerup_handler = (local_e)=>{
                    if (local_e.pointerId !== pointerId) return;
                    local_e.preventDefault();
                    local_e.stopPropagation();
                    cleanup();
                };

                document.addEventListener("pointermove", pointerup_move, true);
                document.addEventListener("pointerup", pointerup_handler, true);
                document.addEventListener("pointercancel", pointerup_handler, true);
            },
            /**
             * Click handler toggling the global theme between "light" and "dark" and
             * applying it via set_theme.
             */
            switch_theme(){
                if(this.global_theme == "light"){
                    this.global_theme = "dark";
                }else{
                    this.global_theme = "light";
                }
                this.set_theme(this.global_theme);
            },
            /**
             * Click handler toggling precision highlighting between "strongly" and
             * "weakly": always removes the precision CSS classes from all nodes, then in
             * "strongly" mode re-adds fp16/int8/fp32 highlight classes based on the dtype
             * of each node's first typed initializer input.
             */
            switch_highlight_precision(){
                if(this.highlight_precision == "strongly"){
                    this.highlight_precision = "weakly";
                }else{
                    this.highlight_precision = "strongly";
                }

                for(const node of app.nodes){
                    node.element.classList.remove("g-node-precision-strongly");
                    node.element.classList.remove("g-node-precision-strongly-fp16");
                    node.element.classList.remove("g-node-precision-strongly-int8");
                    node.element.classList.remove("g-node-precision-strongly-fp32");
                }

                if(this.highlight_precision == "strongly"){
                    for(const node of app.nodes){
                        for(const input of node.raw.input){
                            if(input in app.initializer_by_name){
                                const initializer = app.initializer_by_name[input];
                                if(initializer.dtype == "float16"){
                                    node.element.classList.add("g-node-precision-strongly");
                                    node.element.classList.add("g-node-precision-strongly-fp16");
                                    break;
                                }else if(initializer.dtype == "int8" || initializer.dtype == "uint8"){
                                    node.element.classList.add("g-node-precision-strongly");
                                    node.element.classList.add("g-node-precision-strongly-int8");
                                    break;
                                }else if(initializer.dtype == "float32"){
                                    node.element.classList.add("g-node-precision-strongly");
                                    node.element.classList.add("g-node-precision-strongly-fp32");
                                    break;
                                }
                            }
                        }
                    }
                }
            },
    };
}
