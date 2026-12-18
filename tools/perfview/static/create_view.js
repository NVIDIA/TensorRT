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

// Standard toast for transport-level failures (server unreachable, connection
// reset): without this, a dead server made every button appear to do nothing.
function network_error_message(vm, context){
    vm.$message({
        message: "Network error while " + context + ": cannot reach the PerfView server.",
        center: true,
        type: "error"
    });
}

// Parse the standard {status, data/message} envelope on every status code so
// validation errors (400) and crashes (500) surface instead of failing silently.
/**
 * Parse an XHR response as the standard {status, data/message} JSON envelope,
 * synthesizing a failed envelope from the HTTP status when the body is not JSON.
 * @param {XMLHttpRequest} xhr - Completed request whose responseText holds the envelope.
 * @returns {Object} The parsed envelope, or {status: "failed", message} on parse error.
 */
function parse_envelope(xhr){
    try {
        return JSON.parse(xhr.responseText);
    } catch (err) {
        return { status: "failed", message: xhr.statusText + " (" + xhr.status + ")" };
    }
}

/**
 * Vue application for the "create view" page: uploading or importing input
 * files (ONNX model, layer info, profiles, build logs, ...), forking
 * existing views, and submitting new ONNX/Trex views to the backend.
 */
class UI extends Vue{
    /**
     * Create and mount the Vue instance on the given element; dialog state,
     * per-file upload progress records and view options live in `data`.
     * @param {string} ui_element_id - DOM id of the element to mount on (without "#").
     */
    constructor(ui_element_id){
        super({
        el: "#" + ui_element_id,
        data: {
            setup_file_dlg: {
                show: false,
                upload: {
                    show: false,
                    progress: 0,
                    title: "",
                    file_id: null
                },
                target: {},
                tab_value: "FromURL",
                from_file_url: "",
                from_ssh_path: "",
                from_ssh_ip: "",
                from_ssh_password: "",
                file_name: "",
                folder: "default",
                description: "",
                callback: null
            },
            create_view_dlg: {
                show: false,
                folder: "default",
                description: "",
                view_name: "unnamed",
                mode: "",
                profile_name_A: "profile_A",
                profile_name_B: "profile_B"
            },
            clone_views_from_dlg: {
                show: false,
                source_view: "",
                comparison_view: ""
            },
            forked_view_id: null,
            btn_progress: {
                onnx_profile_layers_from_logfile: {
                    show: false,
                    progress: 0,
                    title: "Generate from Build.log",
                    empty_title: "Generate from Build.log",
                    file_id: null
                },
                onnx_model: {
                    show: false,
                    progress: 0,
                    title: "Model.onnx",
                    empty_title: "Model.onnx",
                    file_id: null
                },
                onnx_layerinfo: {
                    show: false,
                    progress: 0,
                    title: "LayerInfo.json",
                    empty_title: "LayerInfo.json",
                    file_id: null
                },
                onnx_profile: {
                    show: false,
                    progress: 0,
                    title: "Profile.json",
                    empty_title: "Profile.json",
                    file_id: null
                },
                onnx_layerinfo_compared: {
                    show: false,
                    progress: 0,
                    title: "LayerInfo.json",
                    empty_title: "LayerInfo.json",
                    file_id: null
                },
                onnx_profile_compared: {
                    show: false,
                    progress: 0,
                    title: "Profile.json",
                    empty_title: "Profile.json",
                    file_id: null
                },
                onnx_profile_layers_from_logfile_compared: {
                    show: false,
                    progress: 0,
                    title: "Generate from Build.log",
                    empty_title: "Generate from Build.log",
                    file_id: null
                },
                trex_layerinfo: {
                    show: false,
                    progress: 0,
                    title: "LayerInfo.json",
                    empty_title: "LayerInfo.json",
                    file_id: null
                },
                trex_profile: {
                    show: false,
                    progress: 0,
                    title: "Profile.json",
                    empty_title: "Profile.json",
                    file_id: null
                },
                trex_profile_layers_from_logfile: {
                    show: false,
                    progress: 0,
                    title: "Generate from Build.log",
                    empty_title: "Generate from Build.log",
                    file_id: null
                },
            },
            with_kernel_match_report: false
        },
        /**
         * Vue mounted hook: runs initialize() once the DOM is rendered.
         */
        mounted(){
            this.$nextTick(()=>{
                this.initialize();
            });
        },
        methods: {
            /**
             * Parse the page's URL query string into a key/value object.
             * @returns {Object} Map of query parameter name -> raw (still URL-encoded) value; empty if no query.
             */
            parse_arguments(){
                if(!(location.search && location.search.length > 1))
                    return {};
        
                const result = {};
                const vars   = location.search.substring(1).split("&");
                for(const item of vars){
                    const p = item.indexOf("=");
                    if(p != -1){
                        const key   = item.substring(0, p);
                        const value = item.substring(p + 1);
                        result[key] = value;
                    }
                }
                return result;
            },
            /**
             * Initialize page state: if a "fork" query parameter is present,
             * prefill files from the referenced source/comparison views; then
             * restore last-used tab, folder and SSH credentials from
             * localStorage (with defaults).
             */
            initialize(){
                const params = this.parse_arguments();
                if("attach_file_id" in params){
                    // A file uploaded elsewhere (e.g. dropped onto the viewer)
                    // arrives pre-attached: .onnx fills the model slot, a
                    // trex layers json fills the trex layers slot. Any
                    // failure here must be VISIBLE, not silent.
                    try{
                        const slot = params.attach_slot == "trex_layerinfo"
                            ? this.btn_progress.trex_layerinfo
                            : this.btn_progress.onnx_model;
                        const attach_name = params.attach_name != null ? decodeURIComponent(params.attach_name) : "uploaded file";
                        const attach_id = parseInt(params.attach_file_id);
                        this.fill_progress_info(slot, {name: attach_name, file_id: attach_id});
                        const current_name = this.create_view_dlg.view_name;
                        if(params.attach_slot != "trex_layerinfo" &&
                           (current_name == null || current_name.trim() == "" || current_name == "unnamed"))
                            this.create_view_dlg.view_name = attach_name;
                        this.$message({message: "\"" + attach_name + "\" is uploaded and attached - finish the view settings and create it.", center: true, showClose: true, type: "success"});
                        // Defensive re-apply: if anything resets the slot
                        // during startup, put the attachment back. Then jump
                        // straight into the create dialog (the Open button)
                        // so the handoff needs no extra click.
                        setTimeout(()=>{
                            if(slot.file_id != attach_id)
                                this.fill_progress_info(slot, {name: attach_name, file_id: attach_id});
                            if(params.attach_slot == "trex_layerinfo")
                                this.open_trex_view();
                            else
                                this.open_onnx_view();
                        }, 600);
                    }catch(err){
                        console.error("attach handoff failed:", err);
                        this.$message({message: "Failed to attach the uploaded file: " + err.message, center: true, showClose: true, duration: 0, type: "error"});
                    }
                }
                if("fork" in params){
                    const fork_view_uri = decodeURIComponent(params.fork);
                    const comparison_view_uri = params.comparison != null ? decodeURIComponent(params.comparison) : "";
                    this.clone_views_from_dlg.source_view = fork_view_uri;
                    this.clone_views_from_dlg.comparison_view = comparison_view_uri;

                    const source_view     = this.parse_view_argument(fork_view_uri);
                    const comparison_view = this.parse_view_argument(comparison_view_uri);
                    this.initialize_files_from_specific_views(source_view, comparison_view);
                }
                
                const last_operation_page = localStorage.getItem(pv_storage_key("last_operation_page"));
                if(last_operation_page != null && last_operation_page != ""){
                    this.setup_file_dlg.tab_value = last_operation_page;
                }
                this.create_view_dlg.folder = localStorage.getItem(pv_storage_key("create_view_default_folder"));
                if(this.create_view_dlg.folder == null){
                    this.create_view_dlg.folder = "default";
                }
                this.setup_file_dlg.from_ssh_ip = localStorage.getItem(pv_storage_key("create_view_from_ssh_ip"));
                this.setup_file_dlg.from_ssh_password = localStorage.getItem(pv_storage_key("create_view_from_ssh_password"));
            },
            /**
             * Populate a button-progress record from an existing file's info,
             * or reset it to the empty state when no file is given.
             * @param {Object} target - A btn_progress entry ({show, progress, title, file_id, empty_title}).
             * @param {?Object} file_data - File info with `name` and `file_id`, or null to clear.
             */
            fill_progress_info(target, file_data){
                if(file_data == null){
                    target.show = false;
                    target.progress = 0;
                    target.title = target.empty_title;
                    target.file_id = null;
                    return;
                }

                target.show = false;
                target.progress = 100;
                target.title = file_data.name.substring(0, Math.min(32, file_data.name.length)) + (file_data.name.length > 32 ? "..." : "");
                target.file_id = file_data.file_id;
            },
            /**
             * Cancel button of the "clone views from" dialog: closes the dialog.
             */
            cancel_clone_views_from(){
                this.clone_views_from_dlg.show = false;
            },
            /**
             * Classify a user-supplied view reference string.
             * @param {?string} view - View id number, view URL, or empty/null.
             * @returns {Object} {type:"empty"}, {type:"view_id", view_id:number}, or {type:"view_url", view_url:string}.
             */
            parse_view_argument(view){
                if(view != null && typeof(view) == "string"){
                    view = view.trim();
                }
                if(view == null || view == ""){
                    return {type: "empty"};
                }
                const int_view_id = parseInt(view);
                if(int_view_id == view){
                    return {view_id: int_view_id, type: "view_id"};
                }
                return {view_url: view, type: "view_url"};
            },
            /**
             * Confirm button of the "clone views from" dialog: parses the
             * source/comparison view references, prefills files from them and
             * closes the dialog.
             */
            confirm_clone_views_from(){
                const source_view     = this.parse_view_argument(this.clone_views_from_dlg.source_view);
                const comparison_view = this.parse_view_argument(this.clone_views_from_dlg.comparison_view);
                this.initialize_files_from_specific_views(source_view, comparison_view);
                this.clone_views_from_dlg.show = false;
            },
            /**
             * "Clone views from" button: opens the dialog and focuses/selects
             * the source-view input.
             */
            open_clone_views_from(){
                this.clone_views_from_dlg.show = true;
                this.$nextTick(()=>{
                    this.$refs.clone_views_from_dlg_source_view.select();
                    this.$refs.clone_views_from_dlg_source_view.focus();
                });
            },
            /**
             * Fetch info for the given source (and optional comparison) views
             * from /get_views_info and prefill the form: view name, folder,
             * description, profile names, forked_view_id, and all file
             * progress buttons matching the source view's type. Shows a
             * fullscreen loading overlay while the request is in flight.
             * @param {Object} source_view - Parsed view reference (from parse_view_argument); must not be type "empty".
             * @param {Object} comparison_view - Parsed comparison view reference (may be type "empty").
             */
            initialize_files_from_specific_views(source_view, comparison_view){
                if(source_view.type == "empty"){
                    this.$message({
                        message: "Source view is not provided.",
                        center: true,
                        type: "error"
                    });
                    return;
                }

                this.loadingInstance = window.ELEMENT.Loading.service({ fullscreen: true, text: "Forking views..." });
                
                const _this = this;
                var xhr = new XMLHttpRequest();
                xhr.open('POST', '/api/views/info-batch', true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                xhr.onload = function (e) {
                    _this.loadingInstance.close();
                    {
                        const resp = parse_envelope(xhr);
                        if(resp.status != "ok"){
                            _this.$message({
                                message: 'Failed to get view info, error: ' + resp.message,
                                center: true,
                                type: "error"
                            });
                            return;
                        }
                        let resp_source_view = resp.data.source_view;
                        let resp_comparison_view = resp.data.comparison_view;
                        _this.forked_view_id = resp_source_view.idd;
                        _this.create_view_dlg.view_name = resp_source_view.name;
                        _this.create_view_dlg.folder = resp_source_view.virtual_folder;
                        if(resp_source_view.metadata != null){
                            _this.create_view_dlg.description = resp_source_view.metadata.description;
                            _this.create_view_dlg.profile_name_A = resp_source_view.metadata.profile_name;
                            _this.create_view_dlg.profile_name_B = resp_source_view.metadata.profile_name_compared;

                            if(resp_comparison_view != null && resp_comparison_view.metadata != null){
                                 _this.create_view_dlg.profile_name_B = resp_comparison_view.metadata.profile_name;
                            }
                        }

                        if(_this.create_view_dlg.profile_name_A == "" || _this.create_view_dlg.profile_name_A == null){
                            _this.create_view_dlg.profile_name_A = "Profile A";
                        }
                        
                        if(_this.create_view_dlg.profile_name_B == "" || _this.create_view_dlg.profile_name_B == null){
                            _this.create_view_dlg.profile_name_B = "Profile B";
                        }

                        if(resp_source_view.view_type == "onnx" || resp_source_view.view_type == "onnx_with_kernel_match"){
                            _this.fill_progress_info(_this.btn_progress.onnx_model, resp_source_view.metadata.model);
                            _this.fill_progress_info(_this.btn_progress.onnx_layerinfo, resp_source_view.metadata.layerinfo);
                            _this.fill_progress_info(_this.btn_progress.onnx_profile, resp_source_view.metadata.profile);
                        }
                        
                        if(resp_source_view.view_type == "onnx_with_kernel_match" || resp_comparison_view != null){
                            _this.with_kernel_match_report = true;
                            if(resp_comparison_view == null){
                                _this.fill_progress_info(_this.btn_progress.onnx_layerinfo_compared, resp_source_view.metadata.layerinfo_compared);
                                _this.fill_progress_info(_this.btn_progress.onnx_profile_compared, resp_source_view.metadata.profile_compared);
                            }else{
                                _this.fill_progress_info(_this.btn_progress.onnx_layerinfo_compared, resp_comparison_view.metadata.layerinfo);
                                _this.fill_progress_info(_this.btn_progress.onnx_profile_compared, resp_comparison_view.metadata.profile);
                            }
                        }
                        
                        if(resp_source_view.view_type == "trex"){
                            _this.fill_progress_info(_this.btn_progress.trex_layerinfo, resp_source_view.metadata.layerinfo);
                            _this.fill_progress_info(_this.btn_progress.trex_profile, resp_source_view.metadata.profile);
                        }
                    }
                };
                xhr.onerror = function (){
                    _this.loadingInstance.close();
                    network_error_message(_this, "loading the source views");
                };
                xhr.send(JSON.stringify({source_view: source_view, comparison_view: comparison_view}));
            },
            /**
             * Upload a local file to /api/files/upload/multipart as multipart form
             * data, updating the given progress record while uploading and
             * storing the resulting file_id/title on success; errors show a
             * toast. Optionally chains a follow-up handler.
             * @param {File} file - The browser File object to upload.
             * @param {Object} progress - Progress record to drive ({show, progress, title, file_id}).
             * @param {?Array} callback - [handlerFn, ...extraArgs]; invoked as handlerFn(uploaded_file, progress, ...extraArgs).
             * @param {string} file_name - Server-side file name; defaults to the local file's name when empty.
             * @param {string} folder - Virtual folder to store the file in.
             * @param {string} description - File description.
             */
            create_file_by_upload(file, progress, callback, file_name="", folder="default", description=""){
                const _this = this;
                var data = new FormData();
                data.append('file', file);
                progress.title = file.name.substring(0, Math.min(16, file.name.length)) + (file.name.length > 16 ? "..." : "");
                progress.progress = 0;
                progress.show = true;
                if(file_name == null || file_name == "")
                    file_name = file.name;
                
                var xhr = new XMLHttpRequest();
                xhr.open('POST', '/api/files/upload/multipart', true);
                xhr.setRequestHeader("file_name", encodeURIComponent(file_name));
                xhr.setRequestHeader("folder", encodeURIComponent(folder));
                xhr.setRequestHeader("description", encodeURIComponent(description));
                xhr.onload = function (e) {
                    {
                        const resp = parse_envelope(xhr);
                        if(resp.status != "ok"){
                            progress.show = false;
                            _this.$message({
                                message: 'Failed to upload file: ' + file.name + ", error: " + resp.message,
                                center: true,
                                type: "error"
                            });
                            return;
                        }
                        progress.show = false;
                        progress.file_id = resp.data.file.file_id;
                        progress.title = _this.format_progress_title(file.name, resp.data.file.file_id);
                        if(callback != null){
                            const func = callback[0];
                            const args = callback.slice(1);
                            func(resp.data.file, progress, ...args);
                        }
                    }
                };
                xhr.upload.onprogress = function(e){
                    if (e.lengthComputable) {
                        var percent_complete = Math.round((e.loaded / e.total) * 100);  
                        progress.progress = percent_complete;
                    } 
                }
                xhr.onerror = function (){
                    progress.show = false;
                    network_error_message(_this, "uploading " + file.name);
                };
                xhr.send(data);
            },
            /**
             * "Browse" action in the setup-file dialog: resets the hidden
             * file input and upload state, opens the OS file picker, and
             * uploads the chosen file with setup_file_on_file_drag_uploaded
             * as the completion handler.
             */
            setup_file_do_open_file_browser(){
                this.$refs.file_broswer.accept = "*";
                this.$refs.file_broswer.value  = null;
                this.setup_file_dlg.upload.progress = 0;
                this.setup_file_dlg.upload.show = false;
                this.$refs.file_broswer.click();
                this.$refs.file_broswer.onchange = (e)=>{
                    this.create_file_by_upload(e.target.files[0], this.setup_file_dlg.upload, [this.setup_file_on_file_drag_uploaded], this.setup_file_dlg.file_name, this.setup_file_dlg.folder, this.setup_file_dlg.description);
                    this.$refs.file_broswer.onchange = null;
                };
            },
            /**
             * Completion handler for uploads started from the setup-file
             * dialog: writes the file name/id into the dialog's target
             * progress record, invokes the dialog's chained callback (if any)
             * and closes the dialog.
             * @param {Object} file - Uploaded file info ({file_name, file_id, ...}).
             * @param {Object} progress - The upload progress record; its spinner is hidden.
             */
            setup_file_on_file_drag_uploaded(file, progress){
                this.setup_file_dlg.target.title = file.file_name;
                this.setup_file_dlg.target.file_id = file.file_id;
                if (this.setup_file_dlg.callback) {
                    const func = this.setup_file_dlg.callback[0];
                    const args = this.setup_file_dlg.callback.slice(1);
                    func(file, this.setup_file_dlg.target, ...args);
                }
                this.setup_file_dlg.show = false;
                progress.show = false;
            },
            /**
             * Post-upload hook for the ONNX model slot: defaults the new
             * view's name to the uploaded model's file name.
             * @param {Object} file - Uploaded file info ({file_name, ...}).
             * @param {Object} target - The target progress record (unused).
             */
            after_onnx_uploaded(file, target){
                this.create_view_dlg.view_name = file.file_name;
            },
            /**
             * Drop handler for the setup-file dialog's drop zone: uploads the
             * first dropped file with the dialog's file name/folder/description.
             * @param {DragEvent} e - The drop event carrying dataTransfer.files.
             * @param {Object} progress - Progress record to drive during upload.
             * @param {?Array} callback - [handlerFn, ...extraArgs] forwarded to create_file_by_upload.
             */
            setup_file_ondrop(e, progress, callback=null) {
                e.preventDefault();
                if(e.dataTransfer.files.length == 0)
                    return;

                this.create_file_by_upload(e.dataTransfer.files[0], progress, callback, this.setup_file_dlg.file_name, this.setup_file_dlg.folder, this.setup_file_dlg.description);
            },
            /**
             * Dragover handler for the drop zone: prevents the browser's
             * default handling so drop events are delivered.
             * @param {DragEvent} e - The dragover event.
             */
            setup_file_dragover(e){
                e.preventDefault();
            },
            /**
             * Open the setup-file dialog for a specific file slot, resetting
             * upload state and focusing the active tab's input.
             * @param {Object} target - The btn_progress record the chosen file will fill.
             * @param {?Array} callback - [handlerFn, ...extraArgs] to run after the file is set.
             */
            open_setup_file_dlg(target, callback=null){
                this.setup_file_dlg.upload.progress = 0;
                this.setup_file_dlg.upload.show = false;
                this.setup_file_dlg.target = target;
                this.setup_file_dlg.show = true;
                this.setup_file_dlg.callback = callback;
                this.setup_file_dlg_focus_input(this.setup_file_dlg.tab_value);
            },
            /**
             * POST to a profile-layers generation endpoint and, on success,
             * mark the source file slot done and hand the generated
             * layers/profile/onnx file infos to config_func; errors show a toast.
             * When the response reports onnx_missing (the log names a model
             * path that does not exist on the server), a warning toast tells
             * the user the model must be set manually.
             * @param {string} url - Backend endpoint to POST to.
             * @param {Object} payload - JSON request body ({build_log_file_id}).
             * @param {string} error_label - Human-readable source label used in the error toast.
             * @param {Object} file - The uploaded source file info ({file_id, ...}).
             * @param {Object} target - Progress record of the source slot to finalize.
             * @param {?Function} config_func - Called as config_func(layers, profile, onnx) with generated file infos.
             * @param {?string} title - Optional title to set on the target when done.
             */
            request_generated_profile_layers(url, payload, error_label, file, target, config_func, title) {
                const _this = this;
                var xhr = new XMLHttpRequest();
                xhr.open('POST', url, true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                xhr.onload = function (e) {
                    {
                        const resp = parse_envelope(xhr);
                        if (resp.status != "ok") {
                            target.show = false;
                            _this.$message({
                                message: 'Failed to generate profile layers from ' + error_label + ', error: ' + resp.message,
                                center: true,
                                type: "error"
                            });
                            return;
                        }

                        const data = resp.data;
                        target.show = false;
                        target.file_id = file.file_id;
                        if (title) {
                            target.title = title;
                        }
                        if (config_func) {
                            config_func(data.layers, data.profile, data.onnx != null ? data.onnx : null);
                        }
                        if (data.onnx_missing) {
                            _this.$message({
                                message: 'The build log references the ONNX model "' + data.onnx_missing
                                    + '", but this path does not exist on the server, so the model file '
                                    + 'cannot be found. Please set the ONNX model manually.',
                                center: true,
                                type: "warning",
                                duration: 8000,
                                showClose: true
                            });
                        }
                    }
                };
                xhr.onerror = function (){
                    target.show = false;
                    network_error_message(_this, "generating layers/profile from the " + error_label);
                };
                xhr.send(JSON.stringify(payload));
            },
            /**
             * Generate layer info/profile files from an uploaded TensorRT
             * build log via /api/files/profile-layers/from-logfile.
             * @param {Object} file - Uploaded build-log file info ({file_id, ...}).
             * @param {Object} target - Progress record of the build-log slot.
             * @param {?Function} config_func - Receives the generated (layers, profile, onnx) file infos.
             */
            profile_layers_setup_from_logfile_request_files(file, target, config_func){
                this.request_generated_profile_layers(
                    '/api/files/profile-layers/from-logfile',
                    { build_log_file_id: file.file_id },
                    'logfile', file, target, config_func, "Generate from Build.log");
            },
            /**
             * Assign a generated file to a slot's progress record, unless the
             * slot is already filled and force_override is false.
             * @param {Object} target - The btn_progress record to fill.
             * @param {?Object} meta - Generated file info ({file_id, file_name}); no-op when null.
             * @param {boolean} force_override - Overwrite an already-set file_id when true.
             */
            apply_generated_file_to_target(target, meta, force_override) {
                if (meta == null) return;
                if (target.file_id == null || force_override) {
                    target.show = false;
                    target.file_id = meta.file_id;
                    target.title = this.format_progress_title(meta.file_name, meta.file_id);
                }
            },
            /**
             * Apply generated files to the primary ONNX-view slots
             * (layerinfo, profile, model).
             * @param {?Object} layers - Generated layer-info file info.
             * @param {?Object} profile - Generated profile file info.
             * @param {?Object} onnx - Generated ONNX model file info.
             * @param {boolean} force_override - Overwrite already-filled slots when true.
             */
            config_profile_layers_for_onnx(layers, profile, onnx, force_override = true) {
                this.apply_generated_file_to_target(this.btn_progress.onnx_layerinfo, layers, force_override);
                this.apply_generated_file_to_target(this.btn_progress.onnx_profile, profile, force_override);
                this.apply_generated_file_to_target(this.btn_progress.onnx_model, onnx, force_override);
            },
            /**
             * Apply generated files to the compared-profile ONNX slots
             * (layerinfo_compared, profile_compared).
             * @param {?Object} layers - Generated layer-info file info.
             * @param {?Object} profile - Generated profile file info.
             * @param {?Object} onnx - Ignored; the compared profile reuses the primary model.
             * @param {boolean} force_override - Overwrite already-filled slots when true.
             */
            config_profile_layers_for_onnx_compared(layers, profile, onnx, force_override = true) {
                // The compared profile reuses the primary model, so `onnx` is ignored.
                this.apply_generated_file_to_target(this.btn_progress.onnx_layerinfo_compared, layers, force_override);
                this.apply_generated_file_to_target(this.btn_progress.onnx_profile_compared, profile, force_override);
            },
            /**
             * Apply generated files to the Trex-view slots (layerinfo, profile),
             * always overriding.
             * @param {?Object} layers - Generated layer-info file info.
             * @param {?Object} profile - Generated profile file info.
             */
            config_profile_layers_for_trex(layers, profile){
                this.apply_generated_file_to_target(this.btn_progress.trex_layerinfo, layers, true);
                this.apply_generated_file_to_target(this.btn_progress.trex_profile, profile, true);
            },
            /**
             * "Generate from Build.log" button (primary profile): opens the
             * setup-file dialog wired to generate ONNX layerinfo/profile/model
             * from a build log.
             */
            profile_layers_setup_from_logfile(){
                this.open_setup_file_dlg(this.btn_progress.onnx_profile_layers_from_logfile, [this.profile_layers_setup_from_logfile_request_files, this.config_profile_layers_for_onnx]);
            },
            /**
             * "Generate from Build.log" button (compared profile): opens the
             * setup-file dialog wired to generate the compared
             * layerinfo/profile from a build log.
             */
            profile_layers_setup_from_logfile_compared(){
                this.open_setup_file_dlg(this.btn_progress.onnx_profile_layers_from_logfile_compared, [this.profile_layers_setup_from_logfile_request_files, this.config_profile_layers_for_onnx_compared]);
            },
            /**
             * "Generate from Build.log" button (Trex view): opens the
             * setup-file dialog wired to generate Trex layerinfo/profile from
             * a build log.
             */
            trex_profile_layers_setup_from_logfile(){
                this.open_setup_file_dlg(this.btn_progress.trex_profile_layers_from_logfile, [this.profile_layers_setup_from_logfile_request_files, this.config_profile_layers_for_trex]);
            },
            /**
             * "Model.onnx" button: opens the setup-file dialog for the ONNX
             * model slot; the view name defaults to the uploaded file name.
             */
            setup_onnx_model(){
                this.open_setup_file_dlg(this.btn_progress.onnx_model, [this.after_onnx_uploaded]);
            },
            /**
             * "LayerInfo.json" button: opens the setup-file dialog for the
             * primary layer-info slot.
             */
            setup_onnx_layerinfo(){
                this.open_setup_file_dlg(this.btn_progress.onnx_layerinfo);
            },
            /**
             * "Profile.json" button: opens the setup-file dialog for the
             * primary profile slot.
             */
            setup_onnx_profile(){
                this.open_setup_file_dlg(this.btn_progress.onnx_profile);
            },
            /**
             * "LayerInfo.json" button (compared profile): opens the
             * setup-file dialog for the compared layer-info slot.
             */
            setup_onnx_layerinfo_compared(){
                this.open_setup_file_dlg(this.btn_progress.onnx_layerinfo_compared);
            },
            /**
             * "Profile.json" button (compared profile): opens the setup-file
             * dialog for the compared profile slot.
             */
            setup_onnx_profile_compared(){
                this.open_setup_file_dlg(this.btn_progress.onnx_profile_compared);
            },
            /**
             * "LayerInfo.json" button (Trex view): opens the setup-file
             * dialog for the Trex layer-info slot.
             */
            setup_trex_layerinfo(){
                this.open_setup_file_dlg(this.btn_progress.trex_layerinfo);
            },
            /**
             * "Profile.json" button (Trex view): opens the setup-file dialog
             * for the Trex profile slot.
             */
            setup_trex_profile(){
                this.open_setup_file_dlg(this.btn_progress.trex_profile);
            },
            /**
             * POST the assembled view definition to /create_view (with a
             * fullscreen loading overlay) and navigate to the new view on
             * success; errors show a toast.
             * @param {Object} view - View definition (view_type, name, file ids, folder, ...).
             * @param {?Function} callback - Invoked when the request completes, before the result is handled.
             */
            async create_a_view_and_open(view, callback=null){
                const _this = this;
                this.loadingInstance = window.ELEMENT.Loading.service({ fullscreen: true });

                var xhr = new XMLHttpRequest();
                xhr.open('POST', '/api/views/create', true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                xhr.onload = function (e) {
                    if(callback) callback();
                    _this.loadingInstance.close();
                    {
                        const resp = parse_envelope(xhr);
                        if(resp.status != "ok"){
                            _this.$message({
                                message: 'Failed to create view, error: ' + resp.message,
                                center: true,
                                type: "error"
                            });
                            return;
                        }
                        window.open("/view/" + resp.data.view_id, "_self");
                    }
                };
                xhr.onerror = function (){
                    if(callback) callback();
                    _this.loadingInstance.close();
                    network_error_message(_this, "creating the view");
                };
                xhr.send(JSON.stringify(view));
            },
            /**
             * List display labels of the files already attached for the view
             * being created (shown as a summary in the create-view dialog).
             * Profile B slots are only reported while comparison is enabled.
             * @returns {string[]} Labels of the attached file slots, in a fixed order.
             */
            attached_file_labels(){
                const slots = this.create_view_dlg.mode == "trex_view"
                    ? {trex_layerinfo: "LayerInfo", trex_profile: "Profile",
                       trex_profile_layers_from_logfile: "Build Log"}
                    : {onnx_model: "Model", onnx_layerinfo: "LayerInfo A", onnx_profile: "Profile A",
                       onnx_profile_layers_from_logfile: "Build Log A",
                       onnx_layerinfo_compared: "LayerInfo B", onnx_profile_compared: "Profile B",
                       onnx_profile_layers_from_logfile_compared: "Build Log B"};
                const labels = [];
                for(const key in slots){
                    if(!this.with_kernel_match_report && key.endsWith("_compared"))
                        continue;
                    if(this.btn_progress[key].file_id != null)
                        labels.push(slots[key]);
                }
                return labels;
            },
            /**
             * Confirm button of the create-view dialog: persists the default
             * folder and submits either an "onnx" or "trex" view built from
             * the collected file ids and dialog fields.
             */
            confirm_create_a_view(){
                const view_name = (this.create_view_dlg.view_name || "").trim();
                if(view_name == ""){
                    this.$message({message: "Please give the view a name.", center: true, type: "warning"});
                    return;
                }
                this.create_view_dlg.view_name = view_name;
                localStorage.setItem(pv_storage_key("create_view_default_folder"), this.create_view_dlg.folder);
                if(this.create_view_dlg.mode == "onnx_view"){
                    this.create_a_view_and_open({
                        view_type: "onnx",
                        name: this.create_view_dlg.view_name,
                        model: this.btn_progress.onnx_model.file_id,
                        layerinfo: this.btn_progress.onnx_layerinfo.file_id,
                        profile: this.btn_progress.onnx_profile.file_id,
                        layerinfo_compared: this.btn_progress.onnx_layerinfo_compared.file_id,
                        profile_compared: this.btn_progress.onnx_profile_compared.file_id,
                        with_kernel_match_report: this.with_kernel_match_report,
                        folder: this.create_view_dlg.folder,
                        description: this.create_view_dlg.description,
                        buildlog: this.btn_progress.onnx_profile_layers_from_logfile.file_id,
                        buildlog_compared: this.btn_progress.onnx_profile_layers_from_logfile_compared.file_id,
                        forked_view_id: this.forked_view_id,
                        profile_name: this.create_view_dlg.profile_name_A,
                        profile_name_compared: this.create_view_dlg.profile_name_B,
                    });
                }else if(this.create_view_dlg.mode == "trex_view"){
                    this.create_a_view_and_open({
                        view_type: "trex",
                        name: this.create_view_dlg.view_name,
                        layerinfo: this.btn_progress.trex_layerinfo.file_id,
                        profile: this.btn_progress.trex_profile.file_id,
                        folder: this.create_view_dlg.folder,
                        description: this.create_view_dlg.description,
                        buildlog: this.btn_progress.trex_profile_layers_from_logfile.file_id,
                        forked_view_id: this.forked_view_id
                    });
                }
            },
            /**
             * "Create ONNX view" button: validates that uploads are finished
             * and required files are present (model only, or also the
             * compared layerinfo/profile when kernel-match is enabled), then
             * opens the create-view dialog in "onnx_view" mode.
             */
            open_onnx_view(){
                if(this.btn_progress.onnx_model.show || this.btn_progress.onnx_layerinfo.show || this.btn_progress.onnx_profile.show){
                    this.$message({
                        message: 'Please wait for the upload to complete.',
                        center: true,
                        type: "warning"
                    });
                    return;
                }
                if(this.with_kernel_match_report){
                    if(this.btn_progress.onnx_model.file_id == null ||
                        this.btn_progress.onnx_layerinfo.file_id == null ||
                        this.btn_progress.onnx_profile.file_id == null ||
                        this.btn_progress.onnx_layerinfo_compared.file_id == null ||
                        this.btn_progress.onnx_profile_compared.file_id == null
                    ){
                        this.$message({
                            message: 'Missing the required file: onnx_model, onnx_layerinfo, onnx_profile, compared[onnx_layerinfo, profile]',
                            center: true,
                            type: "warning"
                        });
                        return;
                    }
                }else{
                    if(this.btn_progress.onnx_model.file_id == null){
                        this.$message({
                            message: 'Missing the required file: onnx_model',
                            center: true,
                            type: "warning"
                        });
                        return;
                    }
                }
                this.create_view_dlg.mode = "onnx_view";
                this.create_view_dlg.show = true;
            },
            /**
             * "Create Trex view" button: validates that uploads are finished
             * and layerinfo is present, then opens the create-view dialog in
             * "trex_view" mode.
             */
            open_trex_view(){
                if(this.btn_progress.trex_layerinfo.show || this.btn_progress.trex_profile.show){
                    this.$message({
                        message: 'Please wait for the upload to complete.',
                        center: true,
                        type: "warning"
                    });
                    return;
                }
                if(this.btn_progress.trex_layerinfo.file_id == null){
                    this.$message({
                        message: 'Missing the required file: layerinfo.json',
                        center: true,
                        type: "warning"
                    });
                    return;
                }
                this.create_view_dlg.mode = "trex_view";
                this.create_view_dlg.show = true;
            },
            /**
             * Build a short display title for a file slot: name truncated to
             * 16 chars (with "...") followed by "[file_id]".
             * @param {string} file_name - The file's name.
             * @param {number|string} file_id - The file's id.
             * @returns {string} The formatted title.
             */
            format_progress_title(file_name, file_id){
                return file_name.substring(0, Math.min(16, file_name.length)) + (file_name.length > 16 ? "..." : "") + " [" + file_id + "]";
            },
            // Shared submit for the URL / SSH / file-id import tabs.
            /**
             * Submit an import-file request: disables the button while in
             * flight; on success fills the dialog's target slot with the
             * returned file, defaults view name/description/folder if still
             * unset, closes the dialog and runs the chained callback. Errors
             * show a toast.
             * @param {Object} btn - The Element-UI button component ($el is toggled with "btn-disable").
             * @param {string} url - Import endpoint to POST to.
             * @param {Object} payload - JSON request body for the endpoint.
             */
            submit_import_file_request(btn, url, payload){
                btn.$el.classList.add("btn-disable");
                const _this = this;
                var xhr = new XMLHttpRequest();
                xhr.open('POST', url, true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                xhr.onload = function (e) {
                    btn.$el.classList.remove("btn-disable");

                    {
                        const resp = parse_envelope(xhr);
                        if(resp.status != "ok"){
                            _this.$message({
                                message: 'Failed to create view, error: ' + resp.message,
                                center: true,
                                type: "error"
                            });
                            return;
                        }
                        const file_name = resp.data.file_name;
                        const file_id   = resp.data.file_id;
                        _this.setup_file_dlg.target.title   = _this.format_progress_title(file_name, file_id);
                        _this.setup_file_dlg.target.file_id = file_id;
                        if(_this.create_view_dlg.view_name == "unnamed"){
                            _this.create_view_dlg.view_name = file_name;
                        }
                        if(_this.create_view_dlg.description == ""){
                            _this.create_view_dlg.description = _this.setup_file_dlg.description;
                        }
                        if(_this.create_view_dlg.folder == "default"){
                            _this.create_view_dlg.folder = _this.setup_file_dlg.folder;
                        }
                        _this.setup_file_dlg.show = false;
                        if(_this.setup_file_dlg.callback){
                            const func = _this.setup_file_dlg.callback[0];
                            const args = _this.setup_file_dlg.callback.slice(1);
                            func(resp.data, _this.setup_file_dlg.target, ...args);
                        }
                    }
                };
                xhr.onerror = function (){
                    btn.$el.classList.remove("btn-disable");
                    network_error_message(_this, "importing the file");
                };
                xhr.send(JSON.stringify(payload));
            },
            /**
             * Refresh the setup-file dialog's description for a new import.
             * The description is overwritten when it is empty or was
             * auto-generated by a previous import (any "From ...: " prefix,
             * regardless of which source produced it), so importing the next
             * file never keeps stale generated text; anything the user typed
             * manually is preserved.
             * @param {string} generated - The freshly generated description.
             */
            refresh_generated_description(generated){
                const current = this.setup_file_dlg.description;
                const prefixes = ["From File ID: ", "From URL: ", "From SSH: "];
                const is_generated = current == null || current == ""
                    || prefixes.some((prefix)=>{return current.startsWith(prefix);});
                if(is_generated){
                    this.setup_file_dlg.description = generated;
                }
            },
            /**
             * URL-input handler of the From URL tab: derives the file name
             * from the URL's last path segment (query/hash stripped,
             * percent-decoded) and fills the Name field with it. The name is
             * only overwritten while it is empty or still equal to the value
             * generated from a previous URL, so a manually typed name wins.
             */
            from_url_changed(){
                const url = this.setup_file_dlg.from_file_url || "";
                let path = url.split("#")[0].split("?")[0];
                const segments = path.split("/").filter((s)=>{return s.length > 0;});
                if(segments.length <= 2) return;  // require at least scheme + host + a path
                let name = segments[segments.length - 1];
                try { name = decodeURIComponent(name); } catch (err) { /* keep raw */ }
                if(name == "") return;
                const current = this.setup_file_dlg.file_name;
                if(current == null || current == "" || current == this._generated_url_file_name){
                    this.setup_file_dlg.file_name = name;
                    this._generated_url_file_name = name;
                }
            },
            confirm_from_url(){
                if(this.$refs.from_url_confirm_btn.$el.classList.contains("btn-disable"))
                    return;

                if(this.setup_file_dlg.from_file_url == null || this.setup_file_dlg.from_file_url == ""){
                    this.$message({
                        message: 'Please input the URL.',
                        center: true,
                        type: "warning"
                    });
                    this.$refs.from_url_input_url.focus();
                    return;
                }

                this.from_url_changed();
                this.refresh_generated_description("From URL: " + this.setup_file_dlg.from_file_url);

                this.submit_import_file_request(this.$refs.from_url_confirm_btn, '/api/files/import/url', {file_url: this.setup_file_dlg.from_file_url, file_name: this.setup_file_dlg.file_name, description: this.setup_file_dlg.description, folder: this.setup_file_dlg.folder});
            },
            /**
             * Confirm on the "From SSH" tab: validates IP/path/password,
             * defaults the description, persists IP and password to
             * localStorage and imports the file via /create_file_from_ssh.
             */
            confirm_from_ssh(){
                if(this.$refs.from_ssh_confirm_btn.$el.classList.contains("btn-disable"))
                    return;

                if(this.setup_file_dlg.from_ssh_ip == null || this.setup_file_dlg.from_ssh_ip == "" || 
                    this.setup_file_dlg.from_ssh_path == null || this.setup_file_dlg.from_ssh_path == "" || 
                    this.setup_file_dlg.from_ssh_password == null || this.setup_file_dlg.from_ssh_password == ""){
                    this.$message({
                        message: 'Please input the SSH IP, path and password.',
                        center: true,
                        type: "warning"
                    });
                    return;
                }

                this.refresh_generated_description("From SSH: " + this.setup_file_dlg.from_ssh_path);
                
                localStorage.setItem(pv_storage_key("create_view_from_ssh_ip"), this.setup_file_dlg.from_ssh_ip);
                localStorage.setItem(pv_storage_key("create_view_from_ssh_password"), this.setup_file_dlg.from_ssh_password);
                this.submit_import_file_request(this.$refs.from_ssh_confirm_btn, '/api/files/import/ssh', {ip: this.setup_file_dlg.from_ssh_ip, path: this.setup_file_dlg.from_ssh_path, password: this.setup_file_dlg.from_ssh_password, file_name: this.setup_file_dlg.file_name, description: this.setup_file_dlg.description, folder: this.setup_file_dlg.folder});
            },
            /**
             * Focus and select the main input of the given setup-file dialog
             * tab on the next tick.
             * @param {string} tabname - Tab name: "FromFileID", "FromURL" or "FromSSH".
             */
            setup_file_dlg_focus_input(tabname){
                if(tabname == "FromFileID"){
                    this.$nextTick(()=>{
                        this.$refs.from_file_input_file_id.select();
                        this.$refs.from_file_input_file_id.focus();
                    });
                }else if(tabname == "FromURL"){
                    this.$nextTick(()=>{
                        this.$refs.from_url_input_url.select();
                        this.$refs.from_url_input_url.focus();
                    });
                }else if(tabname == "FromSSH"){
                    this.$nextTick(()=>{
                        this.$refs.from_ssh_input_path.select();
                        this.$refs.from_ssh_input_path.focus();
                    });
                }
            },
            /**
             * Tab click handler of the setup-file dialog: remembers the tab
             * in localStorage and focuses its input.
             * @param {Object} e - The clicked Element-UI tab component (e.name is the tab name).
             */
            setup_file_dlg_tabclick(e){
                localStorage.setItem(pv_storage_key("last_operation_page"), e.name);
                this.setup_file_dlg_focus_input(e.name);
            }
        }
        });
    }
};

const ui = new UI("addition-ui");
export default ui;