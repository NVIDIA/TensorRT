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

// Profile and comparison tables.
// Vue methods factory: `app` is the ONNXRender instance; `this` is the Vue vm.

/**
 * Factory that builds the Vue methods for the profile and comparison table planes.
 * @param {ONNXRender} app - The ONNXRender instance (graph data, node lookup, selection helpers).
 * @returns {Object} Map of method names to functions to merge into the Vue component's methods.
 */
export function profile_tables_methods(app){
    return {
            /**
             * Toolbar button handler: opens the filter-by-keywords dialog in "compare_view" mode and
             * focuses/selects the keywords input on the next tick.
             */
            compare_view_filter_by_keywords_click(){
                this.filter_by_keywords_dlg.show = true;
                this.filter_by_keywords_dlg.mode = "compare_view";
                this.$nextTick(()=>{
                    this.$refs.filter_by_keywords_dlg_keywords.focus();
                    this.$refs.filter_by_keywords_dlg_keywords.select();
                });
            },
            /**
             * Switches the profile table between the major and the compared profile data and rebuilds it.
             * @param {string} val - Selected profile source: "major", or anything else for the compared profile.
             */
            switch_perf_view_profile(val){
                this.profile_view_plane.current_profile = val;
                if(val == "major"){
                    this.update_profile_view_table_data(app.graph.layerinfo, app.graph.profile, this.profile_view_plane.max_latency_order);
                }else{
                    this.update_profile_view_table_data(app.graph.layerinfo_compared, app.graph.profile_compared, this.profile_view_plane.max_latency_order_compared);
                }
            },
            /**
             * Copy button handler: copies the profile table's HTML to the clipboard as text/html using a
             * one-shot copy listener and document.execCommand('copy'), then shows a success message.
             */
            copy_profile_view_table_data(){
                /**
                 * One-shot copy event handler: writes the profile table's outer HTML to the clipboard
                 * as text/html and unregisters itself.
                 * @param {ClipboardEvent} event - The copy event.
                 */
                const handler = (event)=>{
                    event.clipboardData.setData("text/html", this.$refs.profile_view_table.$el.outerHTML);
                    event.preventDefault();
                };
                document.addEventListener('copy', handler, true);
                const copied = document.execCommand('copy');
                // Unregister unconditionally: a leaked capture listener would
                // hijack the user's next real Ctrl+C.
                document.removeEventListener('copy', handler, true);
                if(!copied){
                    this.$message({message: 'Copy failed: the browser blocked clipboard access.', center: true, type: "error"});
                    return;
                }
                this.$message({
                    message: 'All table data has been copied to the clipboard. Please paste it into a google sheet or excel to view it properly!',
                    center: true,
                    type: "success"
                });
            },
            /**
             * Copy button handler: copies the compare table's HTML to the clipboard as text/html using a
             * one-shot copy listener and document.execCommand('copy'), then shows a success message.
             */
            compare_view_copy_content(){
                /**
                 * One-shot copy event handler: writes the compare table's outer HTML to the clipboard
                 * as text/html and unregisters itself.
                 * @param {ClipboardEvent} event - The copy event.
                 */
                const handler = (event)=>{
                    event.clipboardData.setData("text/html", this.$refs.compare_view_table.$el.outerHTML);
                    event.preventDefault();
                };
                document.addEventListener('copy', handler, true);
                const copied = document.execCommand('copy');
                // Unregister unconditionally: a leaked capture listener would
                // hijack the user's next real Ctrl+C.
                document.removeEventListener('copy', handler, true);
                if(!copied){
                    this.$message({message: 'Copy failed: the browser blocked clipboard access.', center: true, type: "error"});
                    return;
                }
                this.$message({
                    message: 'All table data has been copied to the clipboard. Please paste it into a google sheet or excel to view it properly!',
                    center: true,
                    type: "success"
                });
            },
            /**
             * Sort button handler: rebuilds the compare table using the max-percentage group order.
             */
            compare_view_max_percentage_click(){
                this.update_compare_view_table_data(app.graph.kernel_match, this.compare_view_plane.max_percentage_groups_order);
                // this.compare_view_plane.max_percentage_groups_order = this.inverse_array(this.compare_view_plane.max_percentage_groups_order);
            },
            /**
             * Sort button handler: rebuilds the compare table using the default group order.
             */
            compare_view_defaultview_click(){
                this.update_compare_view_table_data(app.graph.kernel_match, this.compare_view_plane.default_groups_order);
                // this.compare_view_plane.default_groups_order = this.inverse_array(this.compare_view_plane.default_groups_order);
            },
            /**
             * Sort button handler: rebuilds the compare table using the max-latency group order.
             */
            compare_view_maxlatency_click(){
                this.update_compare_view_table_data(app.graph.kernel_match, this.compare_view_plane.max_latency_groups_order);
                // this.compare_view_plane.max_latency_groups_order = this.inverse_array(this.compare_view_plane.max_latency_groups_order);
            },
            /**
             * Toggles the profile plane's bottom-docked mode: moves the plane off-screen
             * (top: calc(200%)) while remembering its previous top offset, or restores it.
             */
            profile_view_plane_to_bottom(){
                this.profile_view_plane.y_pos_bottom_mode = !this.profile_view_plane.y_pos_bottom_mode;
                if(this.profile_view_plane.y_pos_bottom_mode){
                    this.profile_view_plane.old_top = this.$refs.profile_view_plane.$el.offsetTop;
                    this.$refs.profile_view_plane.$el.style["top"] = "calc(200%)";
                }else{
                    this.$refs.profile_view_plane.$el.style["top"] = this.profile_view_plane.old_top + "px";
                }
            },
            /**
             * Change handler for the "remove empty group" total-latency policy checkbox:
             * rebuilds the compare table with the current group order.
             */
            compare_view_total_latency_policy_remove_empty_group_change(){
                this.update_compare_view_table_data(app.graph.kernel_match, this.compare_view_plane.current_groups_order);
            },
            /**
             * Toggles the compare plane's bottom-docked mode: moves the plane off-screen
             * (top: calc(200%)) while remembering its previous top offset, or restores it.
             */
            compare_view_plane_to_bottom(){
                this.compare_view_plane.y_pos_bottom_mode = !this.compare_view_plane.y_pos_bottom_mode;
                if(this.compare_view_plane.y_pos_bottom_mode){
                    this.compare_view_plane.old_top = this.$refs.compare_view_plane.$el.offsetTop;
                    this.$refs.compare_view_plane.$el.style["top"] = "calc(200%)";
                }else{
                    this.$refs.compare_view_plane.$el.style["top"] = this.compare_view_plane.old_top + "px";
                }
            },
            /**
             * Locate action in the node-info dialog: scrolls to and selects the ONNX nodes of the given
             * profile, remembers the focused profile index on the node, and (for the major source) also
             * scrolls the profile and compare tables to the profile's row.
             * @param {Object} current_node - Layout node; current_node.raw.idd identifies it.
             * @param {Object} profile - Profile entry with ONNXNames and Profile.idd.
             * @param {string} source - Which profile set is shown: "major" or "compared".
             * @param {number} profile_index - Index of the profile within the node's profile list.
             */
            node_info_profile_locate_to(current_node, profile, source, profile_index){
                this.scroll_to_and_select_onnx_nodes_by_name(current_node.raw.idd, profile.ONNXNames, source);
                if(source == "major"){
                    current_node.current_focus_profile = profile_index;
                }else if(source == "compared"){
                    current_node.current_focus_profile_compared = profile_index;
                }
                if(this.with_profile_report && this.profile_view_plane.show && source == "major"){
                    this.profile_table_scroll_to_profile(profile.Profile.idd);
                }
                if(this.with_kernel_match_report && this.compare_view_plane.show && source == "major"){
                    this.compare_table_scroll_to_profile(profile.Profile.idd);
                }
            },
            /**
             * Rebuilds the profile table rows: iterates the layers in the given order, joins each layer
             * with its profile (the layer's inline Profile or the profiles map) for idd/latency/percentage,
             * resolves the ONNX op types of its ONNX layers. Updates
             * profile_view_plane.profiles/current_order.
             * @param {Object} layers - Layer info report with a Layers array.
             * @param {?Object} profiles - Map of layer name to profile entry, used when a layer has no inline Profile.
             * @param {Array<number>} order - Permutation of layer indices defining the row order.
             */
            update_profile_view_table_data(layers, profiles, order){
                const profiles_show = [];
                profiles = profiles == null ? {} : profiles;
                for(let i = 0; i < layers.Layers.length; ++i){
                    const layer = layers.Layers[order[i]];
                    // if the layer has profile, use the profile,
                    // otherwise use the profile from the profiles object
                    const profile = layer.Profile != null ? layer.Profile : profiles[layer.Name];
                    const onnx_layer_op_types = [];
                    for(const name of layer.ONNXNames){
                        if(name in app.node_name_lookup_table)
                            onnx_layer_op_types.push(app.node_name_lookup_table[name].raw.optype)
                        else{
                            onnx_layer_op_types.push("Unknown");
                        }
                    }
                    
                    const profile_item = {
                        idd: profile ? profile.idd : "?",
                        name: layer.Name,
                        latency: profile ? profile.averageMs : "?",
                        percentage: profile ? profile.percentage : "?",
                        onnx_layers: layer.ONNXNames,
                        onnx_layers_string: onnx_layer_op_types.join(", "),
                        layer_type: layer.LayerType,
                        tactic_name: layer.TacticName
                    };

                    profiles_show.push(profile_item);
                }
                this.profile_view_plane.profiles = profiles_show;
                this.profile_view_plane.current_order = order;
            },
            /**
             * Toolbar button handler: shows the profile table plane, populating it with the max-latency
             * order; if already shown, toggles bottom-docking.
             */
            open_profile_view_plane(){
                if(!this.profile_view_plane.show){
                    this.update_profile_view_table_data(app.graph.layerinfo, app.graph.profile, this.profile_view_plane.max_latency_order);
                    this.profile_view_plane.show = true;
                    return;
                }
                this.profile_view_plane_to_bottom();
            },
            /**
             * current-change handler of the compare table: stores the newly selected row.
             * @param {Object} current_row - The row now selected in the compare table.
             */
            compare_table_current_change(current_row){
                this.compare_view_plane.current_row = current_row;
            },
            /**
             * Rebuilds the compare table from kernel-match groups: for each group (in the given order)
             * pairs the ThorU and OrinX entries row by row, computing per-row latencies (rounded to 4
             * decimals), ONNX op-type strings, per-group latency totals, percentage and diff, row-span
             * bookkeeping for the merged group columns. Also updates
             * the plane's total/diff/compared latencies (optionally excluding groups with no OrinX entries
             * from the diff), the metric option lists, and stores order as current_groups_order when given.
             * @param {Array<Object>} kernel_match - Match groups, each with ThorU and OrinX entry arrays and an index.
             * @param {?Array<number>} order - Permutation of group indices; groups are taken in file order when null.
             */
            update_compare_view_table_data(kernel_match, order=null){
                const profiles_show = [];
                const merge_rows    = {};
                const merge_rows_mask = [];
                let total_diff_latency = 0;
                let total_profile_latency = 0;
                let total_compared_latency = 0;

                for(let i = 0; i < kernel_match.length; ++i){
                    const group = order ? kernel_match[order[i]] : kernel_match[i];
                    const ThorU = group.ThorU;
                    const OrinX = group.OrinX;
                    const max_num_items = Math.max(ThorU.length, OrinX.length);
                    const row_start_id = profiles_show.length;
                    merge_rows[row_start_id] = max_num_items;
                    let ThorU_latency_total = 0;
                    let OrinX_latency_total = 0;
                    for(let j = 0; j < max_num_items; ++j){
                        let orinx_item = OrinX[j];
                        let thoru_item = ThorU[j];
                        ThorU_latency_total += thoru_item && thoru_item.profile && thoru_item.profile.averageMs != null ? thoru_item.profile.averageMs : 0;
                        OrinX_latency_total += orinx_item && orinx_item.profile && orinx_item.profile.averageMs != null ? orinx_item.profile.averageMs : 0;
                    }
                    for(let j = 0; j < max_num_items; ++j){
                        let orinx_item = OrinX[j];
                        let thoru_item = ThorU[j];
                        const thoru_onnx_layer_op_types = [];
                        const orinxu_onnx_layer_op_types = [];
                        for(const name of (thoru_item ? thoru_item.ONNXNames : [])){
                            if(name in app.node_name_lookup_table)
                                thoru_onnx_layer_op_types.push(app.node_name_lookup_table[name].raw.optype)
                            else{
                                thoru_onnx_layer_op_types.push("Unknown");
                            }
                        }

                        for(const name of (orinx_item ? orinx_item.ONNXNames : [])){
                            if(name in app.node_name_lookup_table)
                                orinxu_onnx_layer_op_types.push(app.node_name_lookup_table[name].raw.optype)
                            else{
                                orinxu_onnx_layer_op_types.push("Unknown");
                            }
                        }

                        const current_row_index = profiles_show.length;
                        // if(old_select_row && group.index == old_select_row.group_index && j == old_select_row.inner_index){
                        //     matched_select_row = current_row_index;
                        // }
                        merge_rows_mask.push(j == 0);

                        let row_data = {
                            index: current_row_index,
                            group_index: group.index,
                            inner_index: j,
                            name: thoru_item ? thoru_item.Name : "",
                            // todo: app.profile_name_to_idd is used to join the profile and the layerinfo in the frontend. need to remove this.
                            profile_id: thoru_item && thoru_item.profile ? (thoru_item.profile.idd != null ? thoru_item.profile.idd : app.profile_name_to_idd[thoru_item.profile.name]) : null,
                            latency: thoru_item && thoru_item.profile && thoru_item.profile.averageMs != null ? Math.round(thoru_item.profile.averageMs * 10000) / 10000 : null,
                            onnx_layers: thoru_item ? thoru_item.ONNXNames : [],
                            onnx_layers_string: thoru_onnx_layer_op_types.join(", "),
                            layer_type: thoru_item ? thoru_item.LayerType : "",
                            tactic_name: thoru_item ? thoru_item.TacticName : "",
                            latency_total: Math.round(ThorU_latency_total * 10000) / 10000,
                            compared_name: orinx_item ? orinx_item.Name : "",
                            compared_latency: orinx_item && orinx_item.profile && orinx_item.profile.averageMs != null ? Math.round(orinx_item.profile.averageMs * 10000) / 10000 : null,
                            compared_onnx_layers: orinx_item ? orinx_item.ONNXNames : [],
                            compared_onnx_layers_string: orinxu_onnx_layer_op_types.join(", "),
                            compared_layer_type: orinx_item ? orinx_item.LayerType : "",
                            compared_tactic_name: orinx_item ? orinx_item.TacticName : "",
                            compared_latency_total: Math.round(OrinX_latency_total * 10000) / 10000,
                            latency_percentage: Math.round((ThorU_latency_total == 0 ? 0 : (OrinX_latency_total - ThorU_latency_total) / ThorU_latency_total * 100)) + "%",
                            diff_latency: Math.round((ThorU_latency_total - OrinX_latency_total) * 10000) / 10000
                        };
                        profiles_show.push(row_data);
                    }
                    total_profile_latency += ThorU_latency_total;
                    total_compared_latency += OrinX_latency_total;

                    if(this.compare_view_plane.total_latency_policy_remove_empty_group && OrinX.length == 0){
                        // skip to compute the latency.
                    }else{
                        total_diff_latency += Math.max(ThorU_latency_total - OrinX_latency_total, 0);
                    }
                }
                this.compare_view_plane.merge_rows = merge_rows;
                this.compare_view_plane.merge_rows_mask = merge_rows_mask;
                this.compare_view_plane.profiles = profiles_show;
                this.compare_view_plane.total_diff_latency = total_diff_latency;
                this.compare_view_plane.total_profile_latency  = total_profile_latency;
                this.compare_view_plane.total_compared_latency = total_compared_latency;

                if(order)
                    this.compare_view_plane.current_groups_order = order;
            },
            /**
             * Toolbar button handler: shows the compare table plane (initializing it via
             * compare_view_maxissue_click); if already shown, toggles bottom-docking.
             */
            open_compare_view_plane(){
                if(!this.compare_view_plane.show){
                    this.compare_view_maxissue_click();
                    this.compare_view_plane.show = true;
                    return;
                }
                this.compare_view_plane_to_bottom();
            },
            /**
             * el-table span-method of the compare table: for the merged group columns (column.index
             * 9999..10002) returns the group's row span on its first row and hides the cells of the
             * remaining rows; other columns use default spanning.
             * @param {Object} params - Destructured {row, column, rowIndex, columnIndex} provided by el-table.
             * @returns {?Object} {rowspan, colspan} for merged columns, undefined otherwise.
             */
            compare_table_rows_span_method({row, column, rowIndex, columnIndex}){
                if(column.index >= 9999 && column.index <= 10002){
                    if(this.compare_view_plane.merge_rows_mask[rowIndex]){
                        if(this.compare_view_plane.merge_rows[rowIndex] > 0)
                            return {rowspan: this.compare_view_plane.merge_rows[rowIndex], colspan: 1};
                    }
                    return {rowspan: 0, colspan: 0};
                }
            },
            /**
             * Scrolls the compare table to the first row whose profile_id matches; clears the table's
             * current row when no match is found. Only acts when the kernel-match report is loaded and
             * the compare plane is visible.
             * @param {*} profile_id - Profile identifier to look up in the table rows.
             */
            compare_table_scroll_to_profile(profile_id){
                if(this.with_kernel_match_report && this.compare_view_plane.show){
                    for(let i = 0; i < this.$refs.compare_view_table.tableData.length; ++i){
                        const row = this.$refs.compare_view_table.tableData[i];
                        if(row.profile_id == profile_id){
                            // this.compared_view_table_scroll_to(i);
                            this.table_scroll_to(this.$refs.compare_view_table, i);
                            return;
                        }
                    }
                    this.$refs.compare_view_table.setCurrentRow(null);
                }
            },
            /**
             * Scrolls the profile table to the first row whose idd matches; clears the table's current
             * row when no match is found. Only acts when the profile report is loaded and the profile
             * plane is visible.
             * @param {*} profile_id - Profile identifier compared against each row's idd.
             */
            profile_table_scroll_to_profile(profile_id){
                if(this.with_profile_report && this.profile_view_plane.show){
                    for(let i = 0; i < this.$refs.profile_view_table.tableData.length; ++i){
                        const row = this.$refs.profile_view_table.tableData[i];
                        if(row.idd == profile_id){
                            // this.profile_view_table_scroll_to(i);
                            this.table_scroll_to(this.$refs.profile_view_table, i);
                            return;
                        }
                    }
                    this.$refs.profile_view_table.setCurrentRow(null);
                }
            },
            /**
             * Selects in the graph the ONNX nodes referenced by the given profile of a node (via
             * app.select_nodes with the source as render style); does nothing when the node has no
             * profiles for that source.
             * @param {Object} node - Layout node; node.raw.profiles/profiles_compared and raw.idd are used.
             * @param {Object} current_profile - Profile entry whose ONNXNames are selected.
             * @param {string} source - "major" or "compared"; chooses the profile list and render style.
             */
            node_switch_focused_profile(node, current_profile, source){
                if(source == "major" && node.raw.profiles.length == 0) return;
                if(source == "compared" && node.raw.profiles_compared.length == 0) return;
                const select_nodes = [];
                for(const node_name of current_profile.ONNXNames){
                    if(node_name in app.node_name_lookup_table)
                        select_nodes.push(app.node_name_lookup_table[node_name].raw.idd);
                }

                if(select_nodes.length > 0){
                    app.select_nodes_list({clear: true, render_style: source, current_node_id: node.raw.idd}, select_nodes);
                }
            },
            /**
             * Syncs the tables with a clicked graph node: with null, clears both tables' row selection.
             * Otherwise cycles the node's focused profile (major or compared, per the current profile
             * view), re-selects the profile's nodes in the graph when a table plane is visible and not
             * bottom-docked, and scrolls both tables to that profile's row.
             * @param {?Object} node - The clicked layout node, or null to clear the selections.
             */
            scroll_to_related_profile_and_compare_table(node){
                if(node == null){
                    if(this.with_kernel_match_report && this.compare_view_plane.show){
                        this.$refs.compare_view_table.setCurrentRow(null);
                    }

                    if(this.with_profile_report && this.profile_view_plane.show){
                        this.$refs.profile_view_table.setCurrentRow(null);
                    }
                    return;
                }

                if(!this.with_kernel_match_report && !this.with_profile_report)
                    return;
                
                let current_profile = null;
                if(this.profile_view_plane.current_profile == "major"){
                    if(node.raw.profiles.length > 0){
                        if(node.current_focus_profile == null){
                            node.current_focus_profile = 0;
                        }else{
                            node.current_focus_profile = (node.current_focus_profile + 1) % node.raw.profiles.length;
                        }
                        current_profile = node.raw.profiles[node.current_focus_profile];
                    }
                }else if(this.profile_view_plane.current_profile == "compared"){
                    if(node.raw.profiles_compared.length > 0){
                        if(node.current_focus_profile_compared == null){
                            node.current_focus_profile_compared = 0;
                        }else{
                            node.current_focus_profile_compared = (node.current_focus_profile_compared + 1) % node.raw.profiles_compared.length;
                        }
                        current_profile = node.raw.profiles_compared[node.current_focus_profile_compared];
                    }
                }
                
                if(current_profile == null) {
                    return;
                }
                
                const prefer_perf_mode = this.compare_view_plane.show && !this.compare_view_plane.y_pos_bottom_mode || this.profile_view_plane.show && !this.profile_view_plane.y_pos_bottom_mode;
                if(prefer_perf_mode)
                    this.node_switch_focused_profile(node, current_profile, this.profile_view_plane.current_profile);

                this.compare_table_scroll_to_profile(current_profile.Profile.idd);
                this.profile_table_scroll_to_profile(current_profile.Profile.idd);
            },
            /**
             * Toggles the expand flag of a profile row (shows/hides its detail section).
             * @param {Object} profile - The profile row whose expend flag is flipped.
             */
            expend_profile_details(profile){
                profile.expend = !profile.expend;
            },
            /**
             * If the node-info dialog is open, focuses the node's profile matching profile_id and
             * re-shows the dialog for that node.
             * @param {?Object} node - Layout node whose raw.profiles are searched.
             * @param {*} profile_id - Profile.idd value to focus.
             */
            show_node_info_dlg_with_profile(node, profile_id){
                if(node != null && this.node_info_dlg.show){
                    for(let i = 0; i < node.raw.profiles.length; ++i){
                        const profile = node.raw.profiles[i];
                        if(profile.Profile.idd == profile_id){
                            node.current_focus_profile = i;
                            break;
                        }
                    }
                    this.show_node_info_dlg(node);
                }
            },
            /**
             * Row click handler of the profile table: selects and scrolls to the row's ONNX nodes in the
             * graph, opens the node-info dialog focused on this profile, and scrolls the compare table
             * to the same profile.
             * @param {Object} item - Clicked row data (onnx_layers, idd).
             * @param {Object} column - Clicked column (unused).
             * @param {Event} event - The click event; default and propagation are suppressed.
             */
            profile_table_row_change(item, column, event){
                event.preventDefault();
                event.stopPropagation();
                if(item){
                    if(item.onnx_layers.length > 0){
                        let current_node = null;
                        for(const onnx_layer_name of item.onnx_layers){
                            current_node = app.node_name_lookup_table[onnx_layer_name];
                            if(current_node != null) break;
                        }
                        this.scroll_to_and_select_onnx_nodes_by_name(current_node ? current_node.raw.idd : null, item.onnx_layers, this.profile_view_plane.current_profile);
                        this.show_node_info_dlg_with_profile(current_node, item.idd);
                    }
                    this.compare_table_scroll_to_profile(item.idd);
                }
            },
            /**
             * Cell click handler of the compare table: for non-merged columns, uses column.index to pick
             * the major (<= 9998) or compared (>= 10003) side, selects and scrolls to that side's ONNX
             * nodes, and when the row has a profile_id also scrolls the profile table and opens the
             * node-info dialog for it.
             * @param {Object} item - Clicked row data.
             * @param {Object} column - Clicked column; column.index selects the side.
             * @param {Event} event - The click event (unused).
             */
            compare_table_row_click_change(item, column, event){
                if(item && column.index != null && (column.index <= 9998 || column.index >= 10003)){
                    const is_major    = column.index <= 9998;
                    const onnx_layers = is_major ? item.onnx_layers : item.compared_onnx_layers;
                    let current_node = null;
                    for(const onnx_layer_name of onnx_layers){
                        current_node = app.node_name_lookup_table[onnx_layer_name];
                        if(current_node != null) break;
                    }
                    this.scroll_to_and_select_onnx_nodes_by_name(current_node ? current_node.raw.idd : null, onnx_layers, is_major ? "major" : "compared");

                    if(item.profile_id){
                        this.profile_table_scroll_to_profile(item.profile_id);
                        this.show_node_info_dlg_with_profile(current_node, item.profile_id);
                    }
                }
            },
    };
}
