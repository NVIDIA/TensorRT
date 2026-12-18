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

// The Vue application layer of the graph viewer: dialogs, tables, panels.
// `app` inside methods refers to the ONNXRender instance captured by the constructor closure.
import { node_color_formater } from "./constants.js";
import { ui_core_methods } from "./panels/ui_core.js";
import { issues_methods } from "./panels/issues.js";
import { profile_tables_methods } from "./panels/profile_tables.js";
import { subgraph_editor_methods } from "./panels/subgraph_editor.js";
import { info_panels_methods } from "./panels/info_panels.js";
import { perf_agent_methods } from "./panels/perf_agent.js";
import { chat_agent_methods } from "./panels/chat_agent.js";
import { WindowManager } from "./panels/window_manager.js";

// The official ONNX domains never count as plugins, even when exporters
// write them out explicitly on standard nodes.
const STANDARD_ONNX_DOMAINS = {"": true, "ai.onnx": true, "ai.onnx.ml": true, "ai.onnx.preview.training": true};

/**
 * Classify whether a graph node is a plugin op, using three signals so the
 * detection works with or without TRT layerinfo:
 *  1. a non-standard node domain — authoritative when present;
 *  2. an optype unknown to the standard ONNX operator metadata — exporters
 *     frequently leave plugin nodes' domain empty;
 *  3. an associated TRT layer whose LayerType mentions "Plugin" — the built
 *     engine's ground truth, which also catches plugins that reuse a
 *     standard optype name.
 * @param {Object} node - Layouted graph node (raw.domain/optype/profiles).
 * @param {?Object} metadata - Standard operator metadata keyed by op name.
 * @returns {{is_plugin: boolean, domain: ?string}} The plugin flag plus the
 *     custom domain when the node declares one (null otherwise).
 */
function classify_plugin_node(node, metadata){
    const raw_domain = node.raw.domain;
    const domain = raw_domain != null && !(raw_domain in STANDARD_ONNX_DOMAINS) ? raw_domain : null;
    if(domain != null)
        return {is_plugin: true, domain: domain};

    if(metadata != null && !(node.raw.optype in metadata))
        return {is_plugin: true, domain: null};

    for(const profile_list of [node.raw.profiles || [], node.raw.profiles_compared || []]){
        for(const layer of profile_list){
            if(layer.LayerType != null && /plugin/i.test(layer.LayerType))
                return {is_plugin: true, domain: null};
        }
    }
    return {is_plugin: false, domain: null};
}

/**
 * Vue application layer of the ONNX graph viewer.
 * Owns the reactive state for every dialog, floating plane and table, and mixes
 * in the panel method factories (ui_core, issues, profile tables, subgraph
 * editor, info panels, perf agent, chat agent), each closing over the
 * ONNXRender instance.
 */
export class ViewerUI extends Vue{
    /**
     * Build and mount the Vue instance for the viewer UI.
     * @param {ONNXRender} app - Graph renderer whose data this UI reflects; captured by all mixed-in panel methods.
     * @param {string} ui_element_id - DOM id (without "#") of the element to mount the Vue app on.
     */
    constructor(app, ui_element_id){
        super({
        el: "#" + ui_element_id,
        data: {
            global_theme: "light",
            highlight_precision: "weakly",
            node_info_dlg: {
                show: false,
                current_node_id: 0,
                active_collapse: ['1', '2', '3', '4', '5', '6', '7'],
                current_node: {
                    raw: {
                        attrs: [],
                    }
                },
                current_profile_list: [],
                current_inputs_label: [],
                current_outputs_label: [],
                current_inputs_value: [],
                current_outputs_value: [],
                current_inputs_node_ids: [],
                current_outputs_node_ids: [],
                current_profile_compared_list: [],
            },
            tensor_info_dlg: {
                show: false,
                current_tensor_id: 0,
                active_collapse: ['1', '2'],
                current_tensor: {},
                producers: [],
                consumers: [],
            },
            model_info_dlg: {
                show: false,
                input: [],
                output: [],
                active_collapse: ['1', '2']
            },
            health_check_dlg: {
                show: false,
                issues: [],
                loading: false
            },
            tree_view_dlg: {
                show: false,
                loading: false,
                tree: []
            },
            new_issue_dlg:{
                show: false,
                keywords: "",
                description: "",
                associate_nodes: [],
                perf_impact: 0,
                associate_current_node: null,
                mode: "",
                edited_issue_id: null,
                current_issue: null
            },
            select_list_dlg: {
                show: false,
                current_select_nodes: [],
                kept_nodes: [],
                // Pills rendered before the "+N more" expander: huge
                // selections otherwise create tens of thousands of buttons.
                display_limit: 300
            },
            bird_eye_view: {
                show: false
            },
            clone_views_from_dlg: {
                show: false,
                source_view: "",
                comparison_view: ""
            },
            profile_view_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0},
                show: false,
                profiles: [],
                // default_order: [],
                // max_latency_order: [],
                // current_order: [],
                y_pos_bottom_mode: false,
                current_profile: "major"
            },
            dsl_reference_dlg: {
                show: false,
                title: "",
                sub: "",
                icon: "el-icon-notebook-2",
                html: "",
                toc: [],
                active: "",
                loading: false,
                cache: {},
            },
            subgraph_preview_dlg: {
                show: false,
                minimap_show: true,
                editor: null,
                editor_decorations: null,
                selected_nodes: [],
                selected_edges: [],
                load_onnx: true,
                auto_compile: true,
                current_code_tab: {"profiling_list": []},
                code_tabs: [
                    {"name": "current", "code": "", "profiling_list": []},
                ],
                input_name_dialog_show: false,
                input_name: "graph0",
                current_profiling_tab: "ONNX View",
                profiling_script: {
                    show: false,
                    current_platform: {"name": "default", "code": "", "can_close": false},
                    platforms: [
                        {"name": "default", "code": "", "can_close": false}
                    ],
                    platform_input_name: "",
                    platform_input_name_visiable: false,
                    platforms_edit_mode: false
                },
                attached_files: {
                    show: false,
                    progress: 100,
                    progress_show: false,
                    file_list: [
                        {name: "test", size: "12KB", date: (new Date()).toString()},
                    ]
                },
                horizontal_resize: {
                    down: false,
                    down_position: {x: 0, y: 0},
                },
                pipeline_running_status: {
                    show: false,
                    terminate_show: true,
                    success_show: false,
                    console_log_timer: null,
                    status_update_timer: null,
                    current_running_pipeline_name: null,
                    console_log_scroll_listener: null,
                    console_log_allow_auto_scroll: false
                }
            },
            llm_settings_dlg: {
                show: false,
                base_url: "",
                key: "",
                model: ""
            },
            agent_perf_optimization_dlg: {
                show: false,
                // One configuration per run mode, each bound to its own
                // editor (v-model); config_mode selects the visible one.
                // The startup script is auto-generated at submit time.
                configuration_native: "",
                configuration_remote: "",
                config_mode: "native",
                // Set when Monaco cannot load; plain textareas take over.
                monaco_failed: false,
                status: "Whole model optimization",
                tag_type: "success"
            },
            agent_new_session_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0}
            },
            agent_session_detail_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0}
            },
            agent_sessions_plane: {
                show: false,
                pointer_down: false,
                down_position: {x: 0, y: 0},
                table_height: 240,
                tasks: []
            },
            agent_session_detail_dlg: {
                show: false,
                task: {},
                params: null
            },
            chat_agent_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0}
            },
            chat_selection_menu: {
                show: false,
                count: 0,
                x: 0,
                y: 0
            },
            drop_upload_dlg: {
                show: false,
                filename: "",
                progress: 0,
                status: "uploading",
                create_url: ""
            },
            chat_agent: {
                show: false,
                sessions: [],
                current_session: null,
                messages: [],
                input: "",
                streaming: false,
                stream_text: "",
                // User messages sent while a run is in flight, in send
                // order; the run inserts them at its next message boundary.
                pending_user_texts: [],
                run_session: null,
                tool_tip: {
                    show: false,
                    text: "",
                    x: 0,
                    y: 0
                },
                tool_call_dlg: {
                    show: false,
                    name: "",
                    call_id: "",
                    is_code: false,
                    args_text: "",
                    result_text: ""
                },
                system_prompt: null,
                abort_controller: null,
                settings_dlg: {
                    show: false,
                    show_prompt: false
                },
            },
            extract_subgraph_dlg: {
                show: false,
                wget_cmd: ""
            },
            compare_view_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0},
                show: false,
                profiles: [],
                // default_groups_order: [],
                // max_latency_groups_order: [],
                // max_issue_groups_order: [],
                // max_percentage_groups_order: [],
                // current_groups_order: [],
                y_pos_bottom_mode: false,
                total_diff_latency: 0,
                current_row: null,
                total_profile_latency: 0,
                total_compared_latency: 0,
                total_latency_policy_remove_empty_group: true
            },
            search_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0},
                show: false,
                filter: "",
                data: []
            },
            node_info_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0}
            },
            tensor_info_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0}
            },
            model_info_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0}
            },
            health_check_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0},
                y_pos_bottom_mode: false
            },
            tree_view_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0},
                y_pos_bottom_mode: false
            },
            select_list_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0}
            },
            issuelist_view_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0},
                y_pos_bottom_mode: false,
                show: false,
                issues: [],
                current_issue: null,
                loading: false
            },
            viewinfo_view_plane: {
                pointer_down: false,
                down_position: {x: 0, y: 0},
                show: false,
                active_collapse: ["basic", "layers_summary", "tools", "files"],
                basic_info: {
                    model_name: "",
                    size_bytes: 0,
                    virtual_folder: "",
                    description: "",
                    create_time: "",
                    file_id: 0
                },
                files: [],
                layers_summary: [],
                performance_summary: "",
                performance_summary_compared: "",
                upload_progress: 80,
                upload_progress_show: false,
                latency_total: 0,
                total_nodes: 0,
                // "OpA 2 nodes, OpB 1 nodes" — per-optype plugin node counts
                // appended to the Layers Summary title ("" when no plugins).
                plugin_summary: ""
            },
            filter_by_keywords_dlg: {
                show: false,
                keywords: "",
                filter_by_what: ["TRT Name", "OP Type", "OP Name", "Tactic Name"],
                filter_mode: "Include",
                mode: ""
            },
            with_kernel_match_report: false,
            with_profile_data: false,
            have_logfile: false,
            profile_name: "Profile A",
            profile_name_compared: "Profile B",
            show_perf_impact: false,
            selected_nodes_summary: {
                show: false,
                realtime: {
                    show: false,
                    major_latency: 0,
                    compared_latency: 0,
                    total_nodes: 0,
                },
                selected: {
                    show: true,
                    major_latency: 0,
                    compared_latency: 0,
                    total_nodes: 0,
                }
            },
            horizontal_resize_bar: {
                left_width: "33.33333%",
                middle_width: "calc(100% - 33.33333% - 10px)"
            }
        },
        /**
         * Vue lifecycle hook: enables pointer-drag repositioning for every floating
         * plane and registers each plane with the window manager (focus stack,
         * click-to-front z-ordering, Escape-closes-top behavior).
         */
        mounted(){
            this.hook_plane_move("profile_view_plane");
            this.hook_plane_move("compare_view_plane");
            this.hook_plane_move("search_plane");
            this.hook_plane_move("node_info_plane");
            this.hook_plane_move("model_info_plane");
            this.hook_plane_move("select_list_plane");
            this.hook_plane_move("issuelist_view_plane");
            this.hook_plane_move("viewinfo_view_plane");
            this.hook_plane_move("tensor_info_plane");
            this.hook_plane_move("health_check_plane");
            this.hook_plane_move("chat_agent_plane");
            this.setup_drop_upload();
            this.hook_plane_move("tree_view_plane");
            this.hook_plane_move("agent_sessions_plane");
            this.hook_plane_move("agent_new_session_plane");
            this.hook_plane_move("agent_session_detail_plane");
            this.setup_window_manager();
        },
        methods: Object.assign({},
            ui_core_methods(app),
            issues_methods(app),
            profile_tables_methods(app),
            subgraph_editor_methods(app),
            info_panels_methods(app),
            perf_agent_methods(app),
            chat_agent_methods(app),
        )
        });
        this.app = app;
    }
    
    /**
     * Append a file entry to the view-info plane's file list when the metadata exists.
     * @param {?Object} file_meta - File metadata ({name, file_id, size_bytes}); ignored when null.
     * @param {string} style - Element UI style for the file button (e.g. "primary", "default").
     */
    viewinfo_add_file_meta_if_exists(file_meta, style){
        if(file_meta == null) return;
        this.viewinfo_view_plane.files.push({
            name: file_meta.name,
            file_id: file_meta.file_id,
            size_bytes: file_meta.size_bytes,
            style: style
        });
    }

    /**
     * Switch the document body between the light and dark theme CSS classes and
     * persist the current global_theme value to localStorage.
     * @param {string} theme_name - "light" selects the light theme; any other value selects dark.
     */
    set_theme(theme_name){
        document.body.classList.remove("onnx-dark-theme");
        document.body.classList.remove("onnx-light-theme");

        if(theme_name == "light"){
            document.body.classList.add("onnx-light-theme");
        }else{
            document.body.classList.add("onnx-dark-theme");
        }
        // Keep the Monaco editor (subgraph preview) on a matching theme.
        if(window.monaco != null){
            window.monaco.editor.setTheme(theme_name == "light" ? "vs" : "vs-dark");
        }
        // Chat transcript charts bake their echarts theme in at init time.
        if(this.chat_retheme_charts != null){
            this.chat_retheme_charts();
        }
        localStorage.setItem(pv_storage_key("global_theme"), this.global_theme);
    }



    /**
     * One-time UI initialization after the graph is loaded: restores the persisted
     * theme, fills the view-info plane (basic info, attached files, per-optype
     * layers summary), fetches fresh view metadata from the server, and starts a 2s
     * poll of agent tasks while the agent dialog is open and the tab is visible.
     * @param {ONNXRender} app - Graph renderer; its view_id is used for the server requests.
     */
    initialize(app){
        const storage_theme = localStorage.getItem(pv_storage_key("global_theme"));
        if(storage_theme != null){
            this.global_theme = storage_theme;
            this.set_theme(this.global_theme);
        }else{
            if(document.body.classList.contains("onnx-light-theme")){
                this.global_theme = "light";
            }else{
                this.global_theme = "dark";
            }
        }

        this.init_table_order();
        const graph = this.app.graph;
        // The selection summary always shows: the node count matters even
        // without profiling data (latencies then simply sum to 0).
        this.selected_nodes_summary.show = true;
        this.$nextTick(()=>{
            document.getElementById("select-nodes-info").style["display"] = "unset";
        });

        this.viewinfo_view_plane.basic_info = {
            model_name: graph.model_meta.name,
            size_bytes: graph.model_meta.size_bytes,
            virtual_folder: graph.model_meta.virtual_folder,
            description: graph.model_meta.description,
            create_time: graph.model_meta.create_time,
            file_id: graph.model_meta.file_id
        };

        let profile_name = graph.view_meta.metadata.profile_name == null ? "Profile A" : graph.view_meta.metadata.profile_name;
        let profile_name_compared = graph.view_meta.metadata.profile_name_compared == null ? "Profile B" : graph.view_meta.metadata.profile_name_compared;        
        graph.view_meta.metadata.profile_name = profile_name;
        graph.view_meta.metadata.profile_name_compared = profile_name_compared;
        this.profile_name = graph.view_meta.metadata.profile_name;
        this.profile_name_compared = graph.view_meta.metadata.profile_name_compared;

        this.viewinfo_view_plane.performance_summary = graph.view_meta.metadata.performance_summary;
        this.viewinfo_view_plane.performance_summary_compared = graph.view_meta.metadata.performance_summary_compared;
        fetch("/api/views/" + app.view_id + "/info", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            }
        }).then(async (resp)=>{
            const data = await resp.json();
            if(data.status == "ok"){
                graph.view_meta = data.data;

                if(graph.view_meta.metadata.profile_name != null)
                    this.profile_name = graph.view_meta.metadata.profile_name;

                if(graph.view_meta.metadata.profile_name_compared != null)
                    this.profile_name_compared = graph.view_meta.metadata.profile_name_compared;

                this.viewinfo_view_plane.performance_summary = graph.view_meta.metadata.performance_summary;
                this.viewinfo_view_plane.performance_summary_compared = graph.view_meta.metadata.performance_summary_compared;

                if(graph.view_meta.metadata.attachments != null){
                    for(const file of graph.view_meta.metadata.attachments){
                        this.viewinfo_add_file_meta_if_exists(file, "default");
                    }
                }

                this.viewinfo_view_plane.basic_info = {
                    model_name: graph.view_meta.name,
                    size_bytes: graph.model_meta.size_bytes,
                    virtual_folder: graph.view_meta.virtual_folder,
                    description: graph.view_meta.metadata.description,
                    create_time: graph.view_meta.update_time,
                    file_id: graph.model_meta.file_id
                };
            }
        });

        let total_latency_of_all_nodes = 0;
        if(this.with_profile_report){
            for(const name of Object.keys(graph.profile)){
                const profile = graph.profile[name];
                total_latency_of_all_nodes += profile.averageMs ? profile.averageMs : 0;
            }

        }

        let sum_of_average_latency = 0;
        let sum_of_average_latency_compared = 0;
        if(this.app.graph.profile != null){
            for(const key of Object.keys(this.app.graph.profile)){
                const item = this.app.graph.profile[key];
                sum_of_average_latency += item.averageMs != null ? item.averageMs : 0;
            }
        }
        
        if(this.app.graph.profile_compared != null){
            for(const key of Object.keys(this.app.graph.profile_compared)){
                const item = this.app.graph.profile_compared[key];
                sum_of_average_latency_compared += item.averageMs != null ? item.averageMs : 0;
            }
        }

        // Plugin ops group separately from the plain nodes of the same
        // optype, and their row label carries a "(Plugin: ...)" suffix with
        // the group's deduplicated domain names (or a bare "(Plugin)" when
        // no node declared a domain). Classification uses the three signals
        // of classify_plugin_node, so it works with or without TRT layerinfo.
        const nodes_grouped_by_optype = {};
        const group_domains = {};
        const group_labels = {};
        const group_is_plugin = {};
        const plugin_counts = {};
        let total_nodes = 0;
        for(const node of this.app.nodes){
            if(node.type != "operation") continue;
            total_nodes += 1;

            const plugin_info = classify_plugin_node(node, this.app.metadata);
            const is_plugin = plugin_info.is_plugin;
            const domain = plugin_info.domain;
            const group_key = is_plugin ? node.raw.optype + "\u0000plugin" : node.raw.optype;
            if(!(group_key in nodes_grouped_by_optype)){
                nodes_grouped_by_optype[group_key] = [];
                group_labels[group_key] = node.raw.optype;
                group_domains[group_key] = {};
                group_is_plugin[group_key] = is_plugin;
            }
            nodes_grouped_by_optype[group_key].push(node);
            if(is_plugin){
                if(domain != null)
                    group_domains[group_key][domain] = true;
                plugin_counts[node.raw.optype] = (plugin_counts[node.raw.optype] || 0) + 1;
            }

            if(node.raw.optype == "Conv"){
                for(const attr of node.raw.attrs){
                    if(attr.name == "group" && attr.value > 1){
                        const new_optype = "GroupedConv";
                        if(!(new_optype in nodes_grouped_by_optype)){
                            nodes_grouped_by_optype[new_optype] = [];
                            group_labels[new_optype] = new_optype;
                            group_domains[new_optype] = {};
                        }
                        nodes_grouped_by_optype[new_optype].push(node);
                    }
                }
            }
        }
        
        let layers_summary = [];
        for(const key of Object.keys(nodes_grouped_by_optype)){
            const nodes = nodes_grouped_by_optype[key];
            const profiles_mapping = {};
            for(const node of nodes){
                for(const profile of node.raw.profiles)
                    profiles_mapping[profile.Name] = profile;
            }
            
            let total_latency = 0;
            for(const key of Object.keys(profiles_mapping)){
                const profile = profiles_mapping[key];
                if(profile.Profile == null) continue;
                total_latency += profile.Profile.averageMs;
            }
            
            const compared_profiles_mapping = {};
            for(const node of nodes){
                for(const profile of node.raw.profiles_compared)
                    compared_profiles_mapping[profile.Name] = profile;
            }
            
            let compared_total_latency = 0;
            for(const key of Object.keys(compared_profiles_mapping)){
                const profile = compared_profiles_mapping[key];
                if(profile.Profile == null) continue;
                compared_total_latency += profile.Profile.averageMs;
            }

            const domains = Object.keys(group_domains[key] || {}).sort();
            let layer_type_label = group_labels[key] || key;
            if(domains.length > 0){
                layer_type_label += " (Plugin: " + domains.join(", ") + ")";
            }else if(group_is_plugin[key]){
                // Plugin recognized by its unknown optype; the exporter left
                // the node domain empty, so there is no domain to list.
                layer_type_label += " (Plugin)";
            }
            layers_summary.push({
                layer_type: layer_type_label,
                layer_count: nodes.length,
                total_latency: this.with_profile_report ? Math.round(total_latency * 10000) / 10000 : "No Data",
                total_latency_percent: this.with_profile_report ? (total_latency_of_all_nodes ? Math.round(total_latency / total_latency_of_all_nodes * 100 * 10) / 10 : 0) + "%" : "No Data",
                total_kernels: Object.keys(profiles_mapping).length,
                compared_total_latency: this.with_kernel_match_report ? Math.round(compared_total_latency * 10000) / 10000 : "No Data",
                compared_total_latency_percent: this.with_kernel_match_report ? (total_latency_of_all_nodes ? Math.round(compared_total_latency / total_latency_of_all_nodes * 100 * 10) / 10 : 0) + "%" : "No Data",
                compared_total_kernels: Object.keys(compared_profiles_mapping).length
            });
        }
        layers_summary.sort((a, b)=>{return b.total_latency - a.total_latency;});

        this.viewinfo_view_plane.latency_total  = Math.round(total_latency_of_all_nodes * 100) / 100;
        this.viewinfo_view_plane.total_nodes  = total_nodes;
        this.viewinfo_view_plane.plugin_summary = Object.keys(plugin_counts).sort()
            .map((optype)=>{return optype + " " + plugin_counts[optype] + " nodes";}).join(", ");
        this.viewinfo_view_plane.layers_summary = layers_summary;
        this.viewinfo_add_file_meta_if_exists(graph.model_meta, "primary");
        this.viewinfo_add_file_meta_if_exists(graph.layerinfo_meta, "primary");
        this.viewinfo_add_file_meta_if_exists(graph.profile_meta, "primary");
        this.viewinfo_add_file_meta_if_exists(graph.buildlog_meta, "primary");
        this.viewinfo_add_file_meta_if_exists(graph.layerinfo_compared_meta, "default");
        this.viewinfo_add_file_meta_if_exists(graph.profile_compared_meta, "default");
        this.viewinfo_add_file_meta_if_exists(graph.buildlog_compared_meta, "default");

        // Poll agent tasks only while the dialog is open and the tab visible:
        // this used to fire every 2s for the lifetime of every view page.
        setInterval(()=>{
            if(document.hidden || !this.agent_perf_optimization_dlg.show) return;
            this.refresh_agent_perf_optimization_tasks();
        }, 2000);
    }
};

