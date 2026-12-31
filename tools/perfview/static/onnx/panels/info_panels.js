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

// View info, health check, node tree, search, fork/clone panels.
// Vue methods factory: `app` is the ONNXRender instance; `this` is the Vue vm.

/**
 * Create the Vue methods for the view-info, health-check, model-tree, search
 * and fork/clone panels; the returned object is merged into the ViewerUI Vue instance.
 * @param {ONNXRender} app - Graph renderer captured by every returned method's closure.
 * @returns {Object} Map of method names to Vue method implementations.
 */
export function info_panels_methods(app){
    return {
            /**
             * Toggle the health-check plane between its normal position and a bottom-parked
             * mode (top: "calc(200%)"), remembering/restoring the previous top offset.
             */
            health_check_dlg_to_bottom(){
                this.health_check_plane.y_pos_bottom_mode = !this.health_check_plane.y_pos_bottom_mode;
                if(this.health_check_plane.y_pos_bottom_mode){
                    this.health_check_plane.old_top = this.$refs.health_check_plane.$el.offsetTop;
                    this.$refs.health_check_plane.$el.style["top"] = "calc(200%)";
                }else{
                    this.$refs.health_check_plane.$el.style["top"] = this.health_check_plane.old_top + "px";
                }
            },
            /**
             * Toggle the model-tree plane between its normal position and a bottom-parked
             * mode (top: "calc(200%)"), remembering/restoring the previous top offset.
             */
            tree_view_dlg_to_bottom(){
                this.tree_view_plane.y_pos_bottom_mode = !this.tree_view_plane.y_pos_bottom_mode;
                if(this.tree_view_plane.y_pos_bottom_mode){
                    this.tree_view_plane.old_top = this.$refs.tree_view_plane.$el.offsetTop;
                    this.$refs.tree_view_plane.$el.style["top"] = "calc(200%)";
                }else{
                    this.$refs.tree_view_plane.$el.style["top"] = this.tree_view_plane.old_top + "px";
                }
            },
            /**
             * Toolbar/shortcut handler: toggle the search plane; when opening, focus and
             * select the filter input on the next tick.
             */
            open_search_plane(){
                if(this.search_plane.show){
                    this.search_plane.show = false;
                    return;
                }
                this.search_plane.show = true;

                this.$nextTick(()=>{
                    this.$refs.search_plane_filter.focus();
                    this.$refs.search_plane_filter.select();
                });
            },
            /**
             * Cancel-button handler: close the "clone views from" dialog.
             */
            cancel_clone_views_from(){
                this.clone_views_from_dlg.show = false;
            },
            /**
             * Confirm-button handler of the "clone views from" dialog: warns and refocuses
             * the input when the source view is empty, otherwise closes the dialog and
             * opens /create?fork=<source>[&comparison=<view>] in a new browser tab.
             */
            confirm_clone_views_from(){
                if(this.clone_views_from_dlg.source_view.trim() == ""){
                    this.$message({
                        message: 'Please input the source view.',
                        center: true,
                        type: "warning"
                    });
                    this.$nextTick(()=>{
                        this.$refs.clone_views_from_dlg_source_view.select();
                        this.$refs.clone_views_from_dlg_source_view.focus();
                    });
                    return;
                }

                this.clone_views_from_dlg.show = false;
                const source_view_uri = encodeURIComponent(this.clone_views_from_dlg.source_view);
                let url = "/create?fork=" + source_view_uri;
                if(this.clone_views_from_dlg.comparison_view.trim() != ""){
                    const comparison_view_uri = encodeURIComponent(this.clone_views_from_dlg.comparison_view.trim());
                    url += "&comparison=" + comparison_view_uri
                }
                window.open(url, "_blank");
            },
            /**
             * Toolbar handler: open the "clone views from" dialog, defaulting the source
             * view to the current view id, then focus and select the source input.
             */
            open_fork_view(){
                // window.open("/create?fork=" + app.view_id, "_blank");
                this.clone_views_from_dlg.show = true;
                if(this.clone_views_from_dlg.source_view == ""){
                    this.clone_views_from_dlg.source_view = app.view_id + "";
                }
                this.$nextTick(()=>{
                    this.$refs.clone_views_from_dlg_source_view.select();
                    this.$refs.clone_views_from_dlg_source_view.focus();
                });
            },
            /**
             * Click handler for a model-tree item: selects the item's graph nodes, scrolls
             * the first one into view, and refreshes the node-info dialog if it is open.
             * @param {Object} node - Tree item whose `nodes` array holds graph node ids.
             */
            tree_view_node_click(node){
                if(node.nodes.length > 0){
                    app.select_nodes_list({clear: true}, node.nodes);
                    app.scroll_to(node.nodes[0], "smooth", "center");

                    if(this.node_info_dlg.show && node.nodes[0] in app.node_mapping){
                        this.show_node(app.node_mapping[node.nodes[0]]);
                    }
                }
            },
            /**
             * Recursively annotate tree items with the summed averageMs of their nodes'
             * unique profiles: stores it in item.latency and appends "- [x.xx ms]" to item.label.
             * @param {Array<Object>} tree - Tree items with `children` and `nodes` arrays.
             */
            assign_latency_to_tree_view(tree){
                for(const item of tree){
                    if(item.children.length > 0){
                        this.assign_latency_to_tree_view(item.children);
                    }

                    if(item.nodes.length > 0){
                        let total_latency = 0;
                        const profile_set = new Set();
                        for(const node_id of item.nodes){
                            const node = app.node_mapping[node_id];
                            if(node != null){
                                for(const profile of node.raw.profiles){
                                    if(profile.Profile != null && profile.Profile.averageMs != null && !profile_set.has(profile.Profile.name)){
                                        total_latency += profile.Profile.averageMs;
                                        profile_set.add(profile.Profile.name);
                                    }
                                }
                            }
                        }
                        item.latency = total_latency;
                        item.label = item.label + " - [" + total_latency.toFixed(2) + " ms]";
                    }
                }
            },
            /**
             * Toolbar handler: show the model-tree plane (or park it at the bottom when
             * already shown), then fetch the tree via POST /api/views/<view_id>/model-tree,
             * annotate it with latencies when profile data exists, and store it in the dialog.
             */
            open_tree_view(){
                this.viewinfo_view_plane.show = false;
                if(this.tree_view_dlg.show){
                    this.tree_view_dlg_to_bottom();
                    return;
                }

                this.tree_view_dlg.show = true;
                this.tree_view_dlg.loading = true;
                const _this = this;
                var xhr = new XMLHttpRequest();
                xhr.open('POST', '/api/views/' + app.view_id + '/model-tree', true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                /**
                 * XHR load handler: parses the model-tree response; shows an error message on
                 * failure, otherwise assigns latencies (when profiling data exists) and stores the tree.
                 * @param {ProgressEvent} e - XHR load event (unused).
                 */
                xhr.onload = function (e) {
                    _this.tree_view_dlg.loading = false;
                    let resp = null;
                    try { resp = JSON.parse(xhr.responseText); } catch (err) { resp = {status: "failed", message: xhr.statusText + " (" + xhr.status + ")"}; }
                    if(resp.status != "ok"){
                        _this.$message({
                            message: 'Failed to load tree view, error: ' + resp.message,
                            center: true,
                            type: "error"
                        });
                        return;
                    }
                    if(_this.with_profile_report){
                        _this.assign_latency_to_tree_view(resp.data.tree);
                    }
                    _this.tree_view_dlg.tree = resp.data.tree;
                };
                xhr.onerror = function (){
                    _this.tree_view_dlg.loading = false;
                    _this.$message({message: 'Network error while loading the tree view.', center: true, type: "error"});
                };
                xhr.send();
            },
            /**
             * Toolbar handler: show the health-check plane (or park it at the bottom when
             * already shown), then fetch issues via POST /api/views/<view_id>/health-check and store them.
             */
            open_health_check_view(){
                this.viewinfo_view_plane.show = false;
                if(this.health_check_dlg.show){
                    this.health_check_dlg_to_bottom();
                    return;
                }

                this.health_check_dlg.show = true;
                this.health_check_dlg.loading = true;
                const _this = this;
                var xhr = new XMLHttpRequest();
                xhr.open('POST', '/api/views/' + app.view_id + '/health-check', true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                /**
                 * XHR load handler: parses the health-check response; shows an error message
                 * on failure, otherwise stores the issues in the dialog.
                 * @param {ProgressEvent} e - XHR load event (unused).
                 */
                xhr.onload = function (e) {
                    _this.health_check_dlg.loading = false;
                    let resp = null;
                    try { resp = JSON.parse(xhr.responseText); } catch (err) { resp = {status: "failed", message: xhr.statusText + " (" + xhr.status + ")"}; }
                    if(resp.status != "ok"){
                        _this.$message({
                            message: 'Failed to load health check issues, error: ' + resp.message,
                            center: true,
                            type: "error"
                        });
                        return;
                    }
                    _this.health_check_dlg.issues = resp.data.issues;
                };
                xhr.onerror = function (){
                    _this.health_check_dlg.loading = false;
                    _this.$message({message: 'Network error while loading health check issues.', center: true, type: "error"});
                };
                xhr.send();
            },
            /**
             * Search-box handler: match the filter against node names/optypes/ids,
             * initializer tensors used as node inputs/outputs, graph inputs/outputs and
             * edges. A filter wrapped in double quotes matches exactly (case-sensitive),
             * otherwise a case-insensitive substring match is used. Fills search_plane.data,
             * warns when nothing matched, pins the plane height, and on a unique node match
             * selects, scrolls to and shows that node.
             * @returns {Promise<undefined>} Resolves when the search and UI updates are scheduled.
             */
            /**
             * Build the searchable metadata string of a graph node.
             * Operation nodes: the unique tactic names of their associated TRT
             * layers (primary and compared profiles) joined with "; ".
             * Model inputs/outputs: "[dtype] shape" from the tensor info.
             * @param {Object} node - Layouted graph node.
             * @returns {string} Metadata text ("" when nothing is known).
             */
            search_node_metadata(node){
                if(node.type == "input" || node.type == "output"){
                    return this.search_tensor_metadata(node.raw.name);
                }
                const tactics = [];
                const seen = {};
                for(const profile_list of [node.raw.profiles || [], node.raw.profiles_compared || []]){
                    for(const layer of profile_list){
                        const tactic = layer.TacticName;
                        if(tactic == null || tactic == "" || seen[tactic]) continue;
                        seen[tactic] = true;
                        tactics.push(tactic);
                    }
                }
                if(tactics.length > 0) return tactics.join("; ");
                // No profiling data: fall back to the first output tensor's
                // "[dtype] shape" so every row still carries metadata.
                for(const output of node.raw.output || []){
                    const tensor_metadata = this.search_tensor_metadata(output);
                    if(tensor_metadata != "") return tensor_metadata;
                }
                return "";
            },
            /**
             * Build the searchable metadata string of a tensor: "[dtype] shape"
             * from the graph's tensor info (either part may be absent).
             * @param {string} tensor_name - Tensor name to look up.
             * @returns {string} Metadata text ("" when the tensor is unknown).
             */
            search_tensor_metadata(tensor_name){
                // Initializers carry their own dtype/shape; other tensors are
                // looked up in the graph tensor info.
                const info = app.tensor_info_map[tensor_name] || app.initializer_by_name[tensor_name];
                if(info == null) return "";
                const dtype = info.dtype != null && info.dtype != "" ? "[" + info.dtype + "]" : "";
                const shape = info.shape != null ? app.shape_to_string(info.shape) : "";
                return (dtype + " " + shape).trim();
            },
            /**
             * Build the match predicate for a search filter.
             * A filter wrapped in double quotes matches one field exactly
             * (case-sensitive); otherwise every whitespace-separated term must
             * appear as a case-insensitive substring of the record's combined
             * haystack (AND across terms), so "conv fp16" finds Conv nodes
             * whose metadata mentions fp16.
             * @param {string} filter - Raw filter text (already trimmed).
             * @returns {Function} (fields, haystack) => boolean; fields is the
             *     record's exact field list, haystack its lowercased join.
             */
            build_search_matcher(filter){
                if(filter.length >= 2 && filter.startsWith("\"") && filter.endsWith("\"")){
                    const needle = filter.substring(1, filter.length - 1);
                    return (fields, haystack)=>{return fields.indexOf(needle) != -1;};
                }
                const terms = filter.toLowerCase().split(/\s+/).filter((t)=>{return t.length > 0;});
                return (fields, haystack)=>{return terms.every((t)=>{return haystack.indexOf(t) != -1;});};
            },
            /**
             * Search-box handler. Uniformly matches every node (by id, name,
             * optype and metadata), initializer tensors attached to nodes, and
             * tensor edges (by name and metadata) against the filter built by
             * build_search_matcher. Results are ranked (exact name, name
             * prefix, name substring, metadata-only), capped at 500 rows, and
             * a unique node match auto-selects and scrolls to the node.
             */
            async do_search_by_filter(){
                const raw_filter = this.search_plane.filter.trim();
                const match = this.build_search_matcher(raw_filter);
                const first_term = raw_filter.replace(/^\"|\"$/g, "").toLowerCase().split(/\s+/)[0] || "";

                /**
                 * Rank a result row for ordering: 0 exact name, 1 name prefix,
                 * 2 name substring, 3 metadata/other-field match.
                 * @param {string} name - Record display name.
                 * @returns {number} Rank (lower sorts first).
                 */
                const rank_of = (name)=>{
                    const lower = (name || "").toLowerCase();
                    if(lower == first_term) return 0;
                    if(first_term != "" && lower.startsWith(first_term)) return 1;
                    if(first_term != "" && lower.indexOf(first_term) != -1) return 2;
                    return 3;
                };

                const result_list = [];
                /**
                 * Match one candidate record and append it to the results.
                 * @param {Array<string>} fields - Exact-match fields.
                 * @param {Object} row - Table row (name/idd/optype/itemtype/metadata).
                 */
                const consider = (fields, row)=>{
                    const haystack = fields.join("\n").toLowerCase();
                    if(!match(fields, haystack)) return;
                    row.rank = rank_of(row.name);
                    result_list.push(row);
                };

                for(const node of app.nodes){
                    const metadata = this.search_node_metadata(node);
                    consider([node.raw.idd + "", node.raw.name || "", node.raw.optype || "", metadata], {
                        name: node.raw.name,
                        idd: node.raw.idd,
                        optype: node.raw.optype,
                        itemtype: node.type,
                        metadata: metadata
                    });

                    if(node.type != "operation") continue;
                    // Initializer tensors surface as their own rows, attached
                    // to the operation that uses them.
                    for(const io_list of [node.raw.input, node.raw.output]){
                        for(let idx = 0; idx < io_list.length; ++idx){
                            const tensor = io_list[idx];
                            if(!(tensor in app.initializer_by_name)) continue;
                            const tensor_metadata = this.search_tensor_metadata(tensor);
                            consider([tensor, tensor_metadata], {
                                name: "[" + node.raw.optype + "][" + idx + "] " + tensor,
                                idd: node.raw.idd,
                                optype: "Initializer",
                                itemtype: node.type,
                                metadata: tensor_metadata,
                                rank_name: tensor
                            });
                        }
                    }
                }

                for(const edge of app.edges){
                    const name = edge.name == null ? "" : edge.name;
                    const dtype = edge.dtype != null && edge.dtype != "" ? "[" + edge.dtype + "]" : "";
                    const shape = edge.shape != null ? app.shape_to_string(edge.shape) : "";
                    const metadata = (dtype + " " + shape).trim();
                    consider([name, metadata], {
                        name: name,
                        idd: edge.idd,
                        optype: "Tensor",
                        itemtype: "tensor",
                        metadata: metadata
                    });
                }

                result_list.sort((a, b)=>{
                    if(a.rank != b.rank) return a.rank - b.rank;
                    // Same rank: graph nodes before tensor edges, then graph
                    // order (so an empty filter lists the model naturally
                    // instead of whatever sorts first alphabetically).
                    const a_group = a.itemtype == "tensor" ? 1 : 0;
                    const b_group = b.itemtype == "tensor" ? 1 : 0;
                    if(a_group != b_group) return a_group - b_group;
                    if(a.idd != b.idd) return a.idd - b.idd;
                    return (a.name || "").localeCompare(b.name || "");
                });

                const MAX_RESULTS = 500;
                const total = result_list.length;
                if(total == 0){
                    this.$message({
                        message: 'Nothing matched the keywords: ' + this.search_plane.filter,
                        center: true,
                        type: "warning"
                    });
                }else if(total > MAX_RESULTS){
                    this.$message({
                        message: 'Showing the first ' + MAX_RESULTS + ' of ' + total + ' matches; refine the keywords to narrow down.',
                        center: true,
                        type: "info"
                    });
                }
                this.search_plane.data = result_list.slice(0, MAX_RESULTS);

                const unique_match = total == 1 && result_list[0].itemtype != "tensor";
                this.$nextTick(()=>{
                    const elms = document.getElementsByClassName("search-view-plane");
                    if(elms && elms.length > 0){
                        for(const elm of elms){
                            if(elm.style["height"] == "" || elm.style["height"] == null){
                                const bb = elm.getBoundingClientRect();
                                elm.style["height"] = bb.height + "px";
                            }
                        }
                    }

                    if(unique_match){
                        const matched = result_list[0];
                        app.select_nodes({clear: true, current_node_id: matched.idd}, matched.idd);
                        app.scroll_to(matched.idd, "smooth", "center");
                        this.show_node(app.node_mapping[matched.idd]);
                    }
                });
            },
            /**
             * Row-click handler of the search-result table: tensor rows select and scroll
             * to the edge (Ctrl/Cmd-click selects every edge sharing the tensor name);
             * node rows select, scroll to and show the node in the node-info dialog.
             * @param {Object} item - Clicked result row ({name, idd, optype, itemtype}).
             * @param {Object} column - Clicked table column (unused).
             * @param {MouseEvent} event - Click event, checked for ctrlKey/metaKey.
             */
            search_result_click(item, column, event){
                if(item){
                    if(item.itemtype == "tensor"){
                        if(event.ctrlKey || event.metaKey){
                            const edges = app.edges_mapping[item.name];
                            if(edges != null){
                                const node_ids = [];
                                for(const edge of edges){
                                    node_ids.push(edge.to.raw.idd);
                                    node_ids.push(edge.from.raw.idd);
                                }
                                app.select_nodes_list({clear: true}, node_ids);
                                app.select_tensors_list({clear: true}, edges);

                                if(edges.length > 0){
                                    app.scroll_to_tensor(edges[0], "smooth", "center");
                                }
                            }
                        }else{
                            const edge = app.edges_idd_mapping[item.idd];
                            if(edge != null){
                                app.select_nodes({clear: true, current_node_id: edge.from.raw.idd}, edge.to.raw.idd, edge.from.raw.idd);
                                app.select_tensors({clear: true}, edge);
                                app.scroll_to_tensor(edge, "smooth", "center");
                            }
                        }
                    }else{
                        app.select_nodes({clear: true, current_node_id:item.idd}, item.idd);
                        app.scroll_to(item.idd, "smooth", "center");
                        this.show_node(app.node_mapping[item.idd]);
                    }
                }
            },
            /**
             * Upload-button handler: opens the hidden file input and, once a file is
             * chosen, uploads it via POST /api/files/upload/multipart with progress display,
             * attaches it to the current view and appends it to the view-info file list.
             */
            viewinfo_files_upload_click(){
                this.$refs.file_broswer.accept = "*";
                this.$refs.file_broswer.value  = null;
                this.viewinfo_view_plane.upload_progress = 0;
                this.viewinfo_view_plane.upload_progress_show = false;
                this.$refs.file_broswer.click();

                const _this = this;
                /**
                 * File-input change handler: uploads the chosen file with an XHR (tracking
                 * upload progress), then attaches it to the view on success.
                 * @param {Event} e - Change event whose target.files[0] is uploaded.
                 */
                this.$refs.file_broswer.onchange = (e)=>{
                    this.$refs.file_broswer.onchange = null;
                    this.viewinfo_view_plane.upload_progress_show = true;

                    const file = e.target.files[0];
                    const file_name = file.name;
                    var data = new FormData();
                    data.append('file', e.target.files[0]);
                    
                    var xhr = new XMLHttpRequest();
                    xhr.open('POST', '/api/files/upload/multipart', true);
                    xhr.setRequestHeader("file_name", encodeURIComponent(file_name));
                    xhr.setRequestHeader("folder", encodeURIComponent(app.graph.view_meta.virtual_folder));
                    xhr.setRequestHeader("description", encodeURIComponent("upload from perfview UI."));
                    /**
                     * XHR load handler: on success attaches the uploaded file to the view and adds
                     * it to the file list with a success message; shows an error message otherwise.
                     * @param {ProgressEvent} e - XHR load event (unused).
                     */
                    xhr.onload = function (e) {
                        if (xhr.status !== 200) {
                            _this.viewinfo_view_plane.upload_progress_show = false;
                            _this.$message({
                                message: 'Failed to upload file: ' + file.name + ", code = " + xhr.status,
                                center: true,
                                type: "error"
                            });
                            return;
                        }
                        let resp = null;
                        try { resp = JSON.parse(xhr.responseText); } catch (err) { resp = null; }
                        if(resp == null || resp.status != "ok"){
                            _this.viewinfo_view_plane.upload_progress_show = false;
                            _this.$message({
                                message: 'Failed to upload file: ' + file.name + ", error: " + (resp ? resp.message : "invalid response"),
                                center: true,
                                type: "error"
                            });
                            return;
                        }
                        fetch("/api/views/" + app.view_id + "/files/attach", {
                            method: "POST",
                            headers: {
                                "Content-Type": "application/json"
                            },
                            body: JSON.stringify({"file_id": resp.data.file.file_id})
                        }).then((attach_resp)=>attach_resp.json()).then((attach_json)=>{
                            _this.viewinfo_view_plane.upload_progress_show = false;
                            // Only report success (and add the file to the list) when
                            // the attach itself succeeded, not merely the upload.
                            if(attach_json == null || attach_json.status != "ok"){
                                _this.$message({
                                    message: 'Failed to attach file: ' + file.name + ", error: " + (attach_json ? attach_json.message : "invalid response"),
                                    center: true,
                                    type: "error"
                                });
                                return;
                            }
                            const file_meta = resp.data.file;
                            _this.viewinfo_add_file_meta_if_exists({
                                name: file_meta.file_name,
                                size_bytes: file_meta.size_bytes,
                                file_id: file_meta.file_id
                            }, "default");
                            _this.$message({
                                message: 'Upload file: ' + file.name + ", success",
                                center: true,
                                type: "success"
                            });
                        }).catch((err)=>{
                            _this.viewinfo_view_plane.upload_progress_show = false;
                            _this.$message({
                                message: 'Failed to attach file: ' + file.name + ", error: " + err,
                                center: true,
                                type: "error"
                            });
                        });
                    };
                    /**
                     * XHR error handler: clears the progress bar and reports the network
                     * failure instead of leaving the upload spinner stuck forever.
                     * @param {ProgressEvent} e - XHR error event (unused).
                     */
                    xhr.onerror = function (e) {
                        _this.viewinfo_view_plane.upload_progress_show = false;
                        _this.$message({
                            message: 'Failed to upload file: ' + file.name + " (network error)",
                            center: true,
                            type: "error"
                        });
                    };
                    /**
                     * Upload progress handler: updates the view-info progress bar percentage.
                     * @param {ProgressEvent} e - Progress event with loaded/total byte counts.
                     */
                    xhr.upload.onprogress = function(e){
                        if (e.lengthComputable) {
                            var percent_complete = Math.round((e.loaded / e.total) * 100);  
                            _this.viewinfo_view_plane.upload_progress = percent_complete;
                        } 
                    }
                    xhr.send(data);
                };
            },
            /**
             * Toolbar handler: builds Python-style assignments of input/output names,
             * shapes and dtypes from the graph inputs/outputs, copies them to the
             * clipboard via a one-shot copy-event handler, and shows a success message.
             */
            viewinfo_copy_input_output_definitions(){
                let input_names = app.inputs.map((x)=>{return "\"" + x.raw.name + "\"";});
                let input_shapes = app.inputs.map((x)=>{return "[" + x.raw.shape.map((y)=>{return typeof(y) == "string" ? "\"" + y + "\"" : y;}).join(",") + "]";});
                let input_dtypes = app.inputs.map((x)=>{return "\"" + x.raw.dtype + "\"";});
                let output_names = app.outputs.map((x)=>{return "\"" + x.raw.name + "\"";});
                let output_shapes = app.outputs.map((x)=>{return "[" + x.raw.shape.map((y)=>{return typeof(y) == "string" ? "\"" + y + "\"" : y;}).join(",") + "]";});
                let output_dtypes = app.outputs.map((x)=>{return "\"" + x.raw.dtype + "\"";});
                let options = [
                    ["input_names", input_names],
                    ["input_shapes", input_shapes],
                    ["input_dtypes", input_dtypes],
                    ["output_names", output_names],
                    ["output_shapes", output_shapes],
                    ["output_dtypes", output_dtypes]
                ];
                options = options.map((x)=>{return x[0] + " = [" + x[1].join(",") + "]";}).join("\n");
                
                this.copy_content(options, "Options have been copied!");
            },
            /**
             * Toolbar handler: derives trtexec --inputIOFormats/--outputIOFormats options
             * with fp32 forced to fp16 (hwc8 for 4-D tensors with channel dim >= 8, chw
             * otherwise) and copies them to the clipboard.
             */
            viewinfo_copy_proposed_force_to_fp16_io_formats(){
                let input_formats = [];
                for(const input of app.inputs){
                    let format = "";
                    let dtype = input.raw.dtype;
                    dtype = dtype.replace("float", "fp");
                    if(dtype == "fp32") dtype = "fp16";
                    if (input.raw.shape && input.raw.shape.length == 4 && input.raw.shape[1] >= 8 && (dtype == "fp16")) {
                        format = `${dtype}:hwc8`;
                    } else {
                        format = `${dtype}:chw`; 
                    }
                    input_formats.push(format);
                }
                
                let output_formats = [];
                for(const output of app.outputs){
                    let format = "";
                    let dtype = output.raw.dtype;
                    dtype = dtype.replace("float", "fp");
                    if(dtype == "fp32") dtype = "fp16";
                    if (output.raw.shape && output.raw.shape.length == 4 && output.raw.shape[1] >= 8 && (dtype == "fp16")) {
                        format = `${dtype}:hwc8`;
                    } else {
                        format = `${dtype}:chw`; 
                    }
                    output_formats.push(format);
                }

                let options = "--inputIOFormats=" + input_formats.join(",") + " --outputIOFormats=" + output_formats.join(",");
                this.copy_content(options, "Options have been copied!");
            },
            /**
             * Toolbar handler: fetches the trtexec command line from the build log via
             * GET /api/files/<file_id>/logfile/command and copies it to the clipboard;
             * shows an error message on failure.
             */
            viewinfo_copy_trtexec_commandline(){
                const _this = this;
                var xhr = new XMLHttpRequest();
                xhr.open('GET', '/api/files/' + app.graph.buildlog_meta.file_id + '/logfile/command', true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                /**
                 * XHR load handler: copies the returned trtexec command line to the clipboard,
                 * or shows an error message when the request failed.
                 * @param {ProgressEvent} e - XHR load event (unused).
                 */
                xhr.onload = function (e) {
                    if (xhr.status == 200) {
                        const resp = JSON.parse(xhr.responseText);
                        if(resp.status != "ok"){
                            _this.$message({
                                message: 'Failed to get logfile data, error: ' + resp.message,
                                center: true,
                                type: "error"
                            });
                            return;
                        }
                        _this.copy_content(resp.data.cmd, "trtexec commandline has been copied!");
                    }
                };
                xhr.send();
            },
            /**
             * Toolbar handler: open the related trex view for this view id in a new tab.
             */
            viewinfo_show_related_trex_view(){
                window.open("/related_trex_view/" + app.view_id, "_blank");
            },
            /**
             * Toolbar handler: derives trtexec --inputIOFormats/--outputIOFormats options
             * from the current input/output dtypes (hwc8 for 4-D fp16 tensors, chw
             * otherwise) and copies them to the clipboard.
             */
            viewinfo_copy_proposed_io_formats(){
                let input_formats = [];
                for(const input of app.inputs){
                    let format = "";
                    let dtype = input.raw.dtype;
                    dtype = dtype.replace("float", "fp");
                    if (input.raw.shape && input.raw.shape.length == 4 && (dtype == "fp16")) {
                        format = `${dtype}:hwc8`;
                    } else {
                        format = `${dtype}:chw`; 
                    }
                    input_formats.push(format);
                }
                
                let output_formats = [];
                for(const output of app.outputs){
                    let format = "";
                    let dtype = output.raw.dtype;
                    dtype = dtype.replace("float", "fp");
                    if (output.raw.shape && output.raw.shape.length == 4 && (dtype == "fp16")) {
                        format = `${dtype}:hwc8`;
                    } else {
                        format = `${dtype}:chw`; 
                    }
                    output_formats.push(format);
                }

                let options = "--inputIOFormats=" + input_formats.join(",") + " --outputIOFormats=" + output_formats.join(",");
                this.copy_content(options, "Options have been copied!");
            },
    };
}
