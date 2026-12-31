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

// The issue (comment) panel: list, create, edit, reorder.
// Vue methods factory: `app` is the ONNXRender instance; `this` is the Vue vm.

/**
 * Create the Vue methods for the issue (comment) panel: listing, creating,
 * editing, deleting and reordering issues, plus health-check row navigation;
 * the returned object is merged into the ViewerUI Vue instance.
 * @param {ONNXRender} app - Graph renderer captured by every returned method's closure.
 * @returns {Object} Map of method names to Vue method implementations.
 */
export function issues_methods(app){
    return {
            /**
             * Copy-URL button handler of the issue dialog: closes the dialog and copies a
             * deep link (#issue=<id>) to the current issue to the clipboard.
             */
            new_issue_dlg_copy_url_click(){
                this.new_issue_dlg.show = false;

                this.copy_content(
                    location.origin + location.pathname + "#issue=" + this.new_issue_dlg.current_issue.issue_id,
                    'URL has been copied!'
                );
            },
            /**
             * Double-click handler of an issue-list row: opens the issue dialog in
             * read-only mode populated from the clicked issue.
             * @param {Object} row - Issue row that was double-clicked.
             */
            issuelist_issues_table_dbclick(row){
                this.issuelist_view_plane.current_issue = row;

                const issue = this.issuelist_view_plane.current_issue;
                this.new_issue_dlg.associate_nodes = issue.associate_nodes.node_ids.map((idd)=>{return app.node_mapping[idd];});
                this.new_issue_dlg.associate_current_node = app.node_mapping[issue.associate_nodes.current_node_id];
                this.new_issue_dlg.keywords = issue.keywords;
                this.new_issue_dlg.perf_impact = issue.perf_impact;
                this.new_issue_dlg.description = issue.description;
                this.new_issue_dlg.current_issue = issue;
                this.new_issue_dlg.mode = "readonly";
                this.new_issue_dlg.show = true;
            },
            /**
             * Click handler of an issue-list row: selects the issue's associated nodes,
             * scrolls to its current (or first) node, and refreshes the node-info dialog
             * if it is open.
             * @param {Object} row - Issue row that was clicked.
             */
            issuelist_issues_table_click(row){
                this.issuelist_view_plane.current_issue = row;
                if(row){
                    let current_id = row.associate_nodes.current_node_id;
                    app.select_nodes_list({clear: true, current_node_id: current_id, issue_id:row.issue_id}, row.associate_nodes.node_ids.slice());
                    if(row.associate_nodes.current_node_id == null)
                        current_id = row.associate_nodes.node_ids[0];
                    app.scroll_to(current_id, "smooth");

                    if(this.node_info_dlg.show && current_id in app.node_mapping){
                        this.show_node(app.node_mapping[current_id]);
                    }
                }
            },
            /**
             * Map a server-side issue record to the row shape shown in the issue table
             * (adds a profile_a_e2e_est placeholder and num_associate_nodes).
             * @param {Object} issue - Server issue with associate_nodes.node_ids etc.
             * @returns {Object} Table row representation of the issue.
             */
            convert_issue_to_show(issue){
                return {
                    issue_id: issue.issue_id, 
                    keywords: issue.keywords, 
                    description: issue.description, 
                    creator: issue.creator, 
                    create_time: issue.create_time, 
                    update_time: issue.update_time,
                    perf_impact: issue.perf_impact,
                    profile_a_e2e_est: 0,
                    associate_nodes: issue.associate_nodes,
                    num_associate_nodes: issue.associate_nodes.node_ids.length
                };
            },
            /**
             * Recompute each issue's estimated end-to-end latency label by cumulatively
             * subtracting perf_impact values from the view's GPU median (or sum-of-layers)
             * latency; toggles show_perf_impact based on availability of those metrics.
             */
            refresh_issuelist_accumulative_latency_data(){
                let e2e_latency_for_table_accumulative = 0;
                if(app.graph.view_meta.metadata.gpu_latency_median != null){
                    e2e_latency_for_table_accumulative = app.graph.view_meta.metadata.gpu_latency_median;
                    this.show_perf_impact = true;
                }else if(app.graph.view_meta.metadata.sum_of_layers_latency != null){
                    e2e_latency_for_table_accumulative = app.graph.view_meta.metadata.sum_of_layers_latency;
                    this.show_perf_impact = true;
                }else{
                    this.show_perf_impact = false;
                }

                for(const issue of this.issuelist_view_plane.issues){
                    // Legacy rows may carry a null perf_impact: treat it as 0
                    // instead of crashing the whole accumulative computation.
                    const perf_impact = issue.perf_impact != null && !isNaN(issue.perf_impact) ? issue.perf_impact : 0;
                    const profile_a_e2e_est = e2e_latency_for_table_accumulative - perf_impact;
                    const total_e2e = e2e_latency_for_table_accumulative.toFixed(3);
                    const impact    = perf_impact.toFixed(3);
                    e2e_latency_for_table_accumulative -= perf_impact;
                    issue.profile_a_e2e_est = profile_a_e2e_est.toFixed(3) + " ms (=" + total_e2e + " - " + impact + ")";
                }
            },
            /**
             * Reload the issue list via POST /api/views/<view_id>/issues, convert
             * the issues for display and recompute the accumulative latency labels; shows
             * an error message on failure.
             * @param {Function} [callback] - Invoked once the request completes, before the response is applied.
             */
            refresh_issuelist(callback){
                this.issuelist_view_plane.current_issue = null;
                this.issuelist_view_plane.loading = true;
                const _this = this;
                // this.loadingInstance = window.ELEMENT.Loading.service({ fullscreen: true });
                var xhr = new XMLHttpRequest();
                xhr.open('POST', '/api/views/' + app.view_id + '/issues', true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                /**
                 * XHR load handler: invokes the callback, then stores the converted issues and
                 * refreshes the accumulative latency labels, or shows an error message.
                 * @param {ProgressEvent} e - XHR load event (unused).
                 */
                xhr.onload = function (e) {
                    // _this.loadingInstance.close();
                    _this.issuelist_view_plane.loading = false;
                    if(callback) callback();
                    if (xhr.status == 200) {
                        const resp = JSON.parse(xhr.responseText);
                        if(resp.status != "ok"){
                            _this.$message({
                                message: 'Failed to get issuelist by view id, error: ' + resp.message,
                                center: true,
                                type: "error"
                            });
                            return;
                        }
                        _this.issuelist_view_plane.issues = resp.data.issues.map(_this.convert_issue_to_show);
                        _this.refresh_issuelist_accumulative_latency_data();
                    }
                };
                /**
                 * XHR error handler: clears the table spinner and reports the network
                 * failure instead of leaving the issue list loading forever.
                 * @param {ProgressEvent} e - XHR error event (unused).
                 */
                xhr.onerror = function (e) {
                    _this.issuelist_view_plane.loading = false;
                    if(callback) callback();
                    _this.$message({
                        message: 'Failed to get issuelist (network error)',
                        center: true,
                        type: "error"
                    });
                };
                xhr.send();
            },
            /**
             * Confirm-button handler of the issue dialog: POSTs the dialog contents to
             * /api/issues/create ("new" mode) or /api/issues/update ("edit" mode); on success
             * prepends the created issue or updates the edited row, then refreshes the
             * accumulative latency labels.
             */
            new_issue_dlg_confirm(){
                const _this = this;
                // this.loadingInstance = window.Element.Loading.service({ fullscreen: true });
                var xhr = new XMLHttpRequest();
                if(this.new_issue_dlg.mode == "new"){
                    xhr.open('POST', '/api/issues/create', true);
                }else if(this.new_issue_dlg.mode == "edit"){
                    xhr.open('POST', '/api/issues/update', true);
                }else{
                    console.log("Unknown mode: " + this.new_issue_dlg.mode);
                    return;
                }

                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                /**
                 * XHR load handler: closes the dialog; on success inserts the created issue
                 * or updates the edited one and refreshes the accumulative latency labels;
                 * shows an error message when the server reports a failure.
                 * @param {ProgressEvent} e - XHR load event (unused).
                 */
                xhr.onload = function (e) {
                    _this.new_issue_dlg.show = false;
                    // _this.loadingInstance.close();
                    if (xhr.status == 200) {
                        const resp = JSON.parse(xhr.responseText);
                        if(resp.status != "ok"){
                            _this.$message({
                                message: 'Failed to create issue, error: ' + resp.message,
                                center: true,
                                type: "error"
                            });
                            return;
                        }
                        if(_this.new_issue_dlg.mode == "new"){
                            _this.issuelist_view_plane.issues.splice(0, 0, _this.convert_issue_to_show(resp.data));
                            _this.refresh_issuelist_accumulative_latency_data();
                        }else if(_this.new_issue_dlg.mode == "edit"){
                            for(let i = 0; i < _this.issuelist_view_plane.issues.length; ++i){
                                const issue = _this.issuelist_view_plane.issues[i];
                                if(issue.issue_id == _this.new_issue_dlg.edited_issue_id){
                                    issue.issue_id = resp.data.issue_id;
                                    issue.keywords = resp.data.keywords;
                                    issue.description = resp.data.description;
                                    issue.creator = resp.data.creator;
                                    issue.perf_impact = resp.data.perf_impact;
                                    issue.create_time = resp.data.create_time;
                                    issue.update_time = resp.data.update_time;
                                    issue.associate_nodes = resp.data.associate_nodes;
                                    issue.num_associate_nodes = resp.data.associate_nodes.node_ids.length;
                                    _this.refresh_issuelist_accumulative_latency_data();
                                    break;
                                }
                            }
                        }
                    } else {
                        // Enveloped validation (400) / server (500) errors: the issue
                        // was not saved, so surface it instead of silently closing the
                        // dialog as if it succeeded.
                        let resp = null;
                        try { resp = JSON.parse(xhr.responseText); } catch (err) { resp = null; }
                        _this.$message({
                            message: 'Failed to save issue, error: ' + (resp && resp.message ? resp.message : xhr.statusText + " (" + xhr.status + ")"),
                            center: true,
                            type: "error"
                        });
                    }
                };
                /**
                 * XHR error handler: reports the network failure so a failed save
                 * is never silent.
                 * @param {ProgressEvent} e - XHR error event (unused).
                 */
                xhr.onerror = function (e) {
                    _this.$message({
                        message: 'Failed to save issue (network error)',
                        center: true,
                        type: "error"
                    });
                };
                // An empty E2E-impact field parses to NaN which JSON-serializes
                // to null; normalize to 0 so downstream math never sees null.
                const parsed_impact = parseFloat(this.new_issue_dlg.perf_impact);
                const posted_issue = {
                    keywords: this.new_issue_dlg.keywords,
                    description: this.new_issue_dlg.description,
                    creator: "",
                    perf_impact: isNaN(parsed_impact) ? 0 : parsed_impact,
                    view_id: app.view_id,
                    associate_nodes: {
                        node_ids: this.new_issue_dlg.associate_nodes.map((x)=>{return x.raw.idd;}),
                        current_node_id: this.new_issue_dlg.associate_current_node ? this.new_issue_dlg.associate_current_node.raw.idd : null
                    }
                };
                if(this.new_issue_dlg.mode == "edit"){
                    posted_issue.issue_id = this.new_issue_dlg.edited_issue_id;
                }
                xhr.send(JSON.stringify(posted_issue));
            },
            /**
             * Remove-tag handler of the issue dialog: removes a node from the
             * associated-nodes list.
             * @param {Object} node - Graph node object to remove from the association list.
             */
            new_issue_dlg_remove_associate_node(node){
                const index = this.new_issue_dlg.associate_nodes.indexOf(node);
                this.new_issue_dlg.associate_nodes.splice(index, 1);
            },
            /**
             * Reorder the selected issue via POST /api/issues/<id>/move?direction=<dir>,
             * then refresh the list and restore selection and scroll position; shows an
             * error when no issue is selected or the request fails.
             * @param {string} direction - Move direction, "up" or "down".
             */
            issuelist_move_item(direction){
                if(this.issuelist_view_plane.current_issue == null){
                    this.$message({
                        message: 'No issue is selected',
                        center: true,
                        type: "error"
                    });
                    return;
                }
                const _this = this;
                var xhr = new XMLHttpRequest();
                xhr.open('POST', '/api/issues/' + this.issuelist_view_plane.current_issue.issue_id + '/move?direction=' + direction, true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                /**
                 * XHR load handler: on success refreshes the issue list and re-selects and
                 * scrolls to the moved issue; shows an error message on failure.
                 * @param {ProgressEvent} e - XHR load event (unused).
                 */
                xhr.onload = function (e) {
                    if (xhr.status == 200) {
                        const resp = JSON.parse(xhr.responseText);
                        if(resp.status != "ok"){
                            _this.$message({
                                message: 'Failed to move issue, error: ' + resp.message,
                                center: true,
                                type: "error"
                            });
                            return;
                        }

                        const select_issue_id = _this.issuelist_view_plane.current_issue.issue_id;
                        _this.refresh_issuelist(()=>{
                            if(select_issue_id != null){
                                _this.$nextTick(()=>{
                                    for(let i = 0; i < _this.issuelist_view_plane.issues.length; ++i){
                                        if(_this.issuelist_view_plane.issues[i].issue_id == select_issue_id){
                                            _this.table_scroll_to(_this.$refs.issuelist_view_table, i);
                                            _this.issuelist_issues_table_click(_this.issuelist_view_plane.issues[i]);
                                            break;
                                        }
                                    }
                                });
                            }
                        });
                    }
                };
                xhr.send(); 
            },
            /**
             * Move-up button handler: moves the selected issue one position up.
             */
            issuelist_move_up(){
                this.issuelist_move_item("up");
            },
            /**
             * Move-down button handler: moves the selected issue one position down.
             */
            issuelist_move_down(){
                this.issuelist_move_item("down");
            },
            /**
             * New-issue button handler: opens the issue dialog in "new" mode seeded with
             * the currently selected graph nodes and the view's e2e latency estimate,
             * then focuses and selects the keywords input.
             */
            new_issue_click(){
                this.new_issue_dlg.associate_nodes = [...app.selected_nodes];
                this.new_issue_dlg.associate_current_node = app.selected_nodes_current;
                this.new_issue_dlg.show = true;
                this.new_issue_dlg.current_issue = null;
                this.new_issue_dlg.mode = "new";
                // A previous view/edit leaves its fields behind: a "New"
                // dialog must always start empty.
                this.new_issue_dlg.keywords = "";
                this.new_issue_dlg.description = "";
                this.new_issue_dlg.perf_impact = 0;
                if(app.graph.view_meta.metadata.gpu_latency_median != null){
                    this.new_issue_dlg.e2e_latency_for_table_accumulative = app.graph.view_meta.metadata.gpu_latency_median;
                }else if(app.graph.view_meta.metadata.sum_of_layers_latency != null){
                    this.new_issue_dlg.e2e_latency_for_table_accumulative = app.graph.view_meta.metadata.sum_of_layers_latency;
                }
                this.$nextTick(()=>{
                    this.$refs.new_issue_dlg_keywords.focus();
                    this.$refs.new_issue_dlg_keywords.select();
                });
            },
            /**
             * Compare-view button handler: re-renders the kernel-match comparison table
             * using the max-issue group ordering.
             */
            compare_view_maxissue_click(){
                this.update_compare_view_table_data(app.graph.kernel_match, this.compare_view_plane.max_issue_groups_order);
                // this.compare_view_plane.max_issue_groups_order = this.inverse_array(this.compare_view_plane.max_issue_groups_order);
            },
            /**
             * Edit button handler: opens the issue dialog in "edit" mode for the selected
             * issue, seeding associated nodes from the current graph selection; shows an
             * error when no issue is selected.
             */
            issuelist_edit_click(){
                if(this.issuelist_view_plane.current_issue == null){
                    this.$message({
                        message: 'No issue is selected',
                        center: true,
                        type: "error"
                    });
                    return;
                }
                const issue = this.issuelist_view_plane.current_issue;
                this.new_issue_dlg.associate_nodes = [...app.selected_nodes];
                this.new_issue_dlg.associate_current_node = app.selected_nodes_current;
                this.new_issue_dlg.show = true;
                this.new_issue_dlg.edited_issue_id = issue.issue_id;
                this.new_issue_dlg.keywords = issue.keywords;
                this.new_issue_dlg.perf_impact = issue.perf_impact;
                this.new_issue_dlg.description = issue.description;
                this.new_issue_dlg.current_issue = issue;
                this.new_issue_dlg.mode = "edit";
                this.$nextTick(()=>{
                    this.$refs.new_issue_dlg_keywords.focus();
                    this.$refs.new_issue_dlg_keywords.select();
                });
            },
            /**
             * Delete button handler: after user confirmation, deletes the selected issue
             * via POST /api/issues/<id>/delete, removes it from the table and refreshes the
             * accumulative latency labels; shows an error when no issue is selected.
             */
            issuelist_delete_click(){
                if(this.issuelist_view_plane.current_issue == null){
                    this.$message({
                        message: 'No issue is selected',
                        center: true,
                        type: "error"
                    });
                    return;
                }
                this.$confirm('Are you sure to delete this issue?')
                .then(_ => {
                    const _this = this;
                    // Capture the id now: current_issue may be nulled by a
                    // refresh before the response arrives.
                    const deleted_issue_id = this.issuelist_view_plane.current_issue.issue_id;
                    var xhr = new XMLHttpRequest();
                    xhr.open('POST', '/api/issues/' + deleted_issue_id + '/delete', true);
                    xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                    /**
                     * XHR load handler: on success removes the deleted issue from the table and
                     * refreshes the accumulative latency labels; shows an error message on failure.
                     * @param {ProgressEvent} e - XHR load event (unused).
                     */
                    xhr.onload = function (e) {
                        if (xhr.status == 200) {
                            const resp = JSON.parse(xhr.responseText);
                            if(resp.status != "ok"){
                                _this.$message({
                                    message: 'Failed to delete issue, error: ' + resp.message,
                                    center: true,
                                    type: "error"
                                });
                                return;
                            }
                            
                            for(let i = 0; i < _this.issuelist_view_plane.issues.length; ++i){
                                if(_this.issuelist_view_plane.issues[i].issue_id == deleted_issue_id){
                                    _this.issuelist_view_plane.issues.splice(i, 1);
                                    _this.refresh_issuelist_accumulative_latency_data();
                                    break;
                                }
                            }
                        }
                    };
                    xhr.send(); 
                }).catch(()=>{});
            },
            /**
             * Refresh button handler: reloads the issue list from the server.
             */
            issuelist_refresh_issuelist_click(){
                this.refresh_issuelist();
            },
            /**
             * Toolbar handler: when hidden, shows the issue-list plane, loads the issues
             * and optionally selects/scrolls to a given issue; when visible, toggles the
             * plane between its normal position and a bottom-parked mode.
             * @param {?number} [select_issue_id=null] - Issue id to select after loading, or null.
             */
            issuelist_view_plane_to_bottom(select_issue_id=null){
                if(!this.issuelist_view_plane.show){
                    this.issuelist_view_plane.show = true;
                    this.refresh_issuelist(()=>{
                        if(select_issue_id != null){
                            this.$nextTick(()=>{
                                for(let i = 0; i < this.issuelist_view_plane.issues.length; ++i){
                                    if(this.issuelist_view_plane.issues[i].issue_id == select_issue_id){
                                        // this.issuelist_table_scroll_to(i);
                                        this.table_scroll_to(this.$refs.issuelist_view_table, i);
                                        this.issuelist_issues_table_click(this.issuelist_view_plane.issues[i]);
                                        break;
                                    }
                                }
                            });
                        }
                    });
                    return;
                }
                this.issuelist_view_plane.y_pos_bottom_mode = !this.issuelist_view_plane.y_pos_bottom_mode;
                if(this.issuelist_view_plane.y_pos_bottom_mode){
                    this.issuelist_view_plane.old_top = this.$refs.issuelist_view_plane.$el.offsetTop;
                    this.$refs.issuelist_view_plane.$el.style["top"] = "calc(200%)";
                }else{
                    this.$refs.issuelist_view_plane.$el.style["top"] = this.issuelist_view_plane.old_top + "px";
                }
            },
            /**
             * Click handler of a health-check issue row: for node-locatable issues,
             * selects and scrolls to the referenced nodes and refreshes the node-info
             * dialog if it is open.
             * @param {?Object} row - Health-check issue with location_type and location node ids; ignored when null.
             */
            health_check_issue_click(row){
                if(row == null) return;
                if(row.location_type == "tensor_locate_to_node" || row.location_type == "node" || row.location_type == "subgraph"){
                    app.select_nodes_list({clear: true, current_node_id:row.location[0]}, row.location.slice());
                    app.scroll_to(row.location[0], "smooth", "center");
                    if(this.node_info_dlg.show && row.location[0] in app.node_mapping){
                        this.show_node(app.node_mapping[row.location[0]]);
                    }
                }
            },
    };
}
