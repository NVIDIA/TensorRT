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

/**
 * Vue application for the views listing page: keyword/type search over a
 * paginated table of views with open / copy-link / fork / delete actions.
 */
class UI extends Vue{
    /**
     * Create and mount the Vue instance on the given element and run an
     * initial (empty-keyword) search after mount.
     * @param {string} ui_element_id - DOM id of the element to mount on (without "#").
     */
    constructor(ui_element_id){
        super({
        el: "#" + ui_element_id,
        data: {
            search_card:{
                keywords: "",
                view_type: "",
                search_views: [],
                total: 0,
                pagesize: 20,
                page: 1,
                loading: false,
                loaded_once: false
            }
        },
        /**
         * Vue mounted hook: schedules the initial view search after the DOM
         * is rendered.
         */
        mounted(){
            this.$nextTick(this.update_search);
        },
        methods: {
            /**
             * POST a JSON request while showing the search-card loading state.
             * The standard envelope is parsed on every HTTP status; envelope
             * failures and network failures both surface as error toasts.
             * @param {string} url - Endpoint URL to POST to.
             * @param {Object} params - JSON-serializable request body.
             * @param {Function} callback - Called with resp.data on success.
             */
            post_request(url, params, callback){
                var _this = this;
                _this.search_card.loading = true;

                var xhr = new XMLHttpRequest();
                xhr.open('POST', url, true);
                xhr.setRequestHeader("Content-Type", "application/json;charset=UTF-8");
                xhr.onload = function (e) {
                    _this.search_card.loading = false;
                    let resp = null;
                    try { resp = JSON.parse(xhr.responseText); } catch (err) { resp = {status: "failed", message: xhr.statusText + " (" + xhr.status + ")"}; }
                    if(resp.status != "ok"){
                        _this.$message({
                            message: 'Request failed: ' + resp.message,
                            center: true,
                            type: "error"
                        });
                        return;
                    }
                    callback(resp.data);
                };
                xhr.onerror = function (){
                    _this.search_card.loading = false;
                    _this.$message({
                        message: 'Network error: cannot reach the PerfView server.',
                        center: true,
                        type: "error"
                    });
                };
                xhr.send(JSON.stringify(params));
            },
            /**
             * Fetch the current page of views matching the search keywords and
             * type filter, then update the table data and total count.
             */
            update_search(){
                this.post_request('/api/views/search', {
                    keywords: this.search_card.keywords,
                    page: this.search_card.page - 1,
                    pagesize: this.search_card.pagesize,
                    view_type: this.search_card.view_type || null
                }, (data)=>{
                    this.search_card.search_views = data.views;
                    this.search_card.total = data.count;
                    this.search_card.loaded_once = true;
                });
            },
            /**
             * Map a raw view type to its display label.
             * @param {string} view_type - Raw view type (onnx/onnx_with_kernel_match/trex).
             * @returns {string} Human-readable type label.
             */
            type_label(view_type){
                return {onnx: "ONNX", onnx_with_kernel_match: "Comparison", trex: "Trex"}[view_type] || view_type;
            },
            /**
             * Map a raw view type to an el-tag style.
             * @param {string} view_type - Raw view type.
             * @returns {string} el-tag type ("", "success" or "warning").
             */
            type_tag_style(view_type){
                const styles = {onnx: "", onnx_with_kernel_match: "success", trex: "warning"};
                return view_type in styles ? styles[view_type] : "info";
            },
            /**
             * Search submit (Enter, the Search button, clearing the input or
             * changing the type filter): resets to the first page and reruns
             * the search.
             */
            do_search(){
                this.search_card.page = 1;
                this.update_search();
            },
            /**
             * Pagination size-change handler: applies the new page size,
             * resets to page 1 and reruns the search.
             * @param {number} val - The new page size (rows per page).
             */
            search_card_size_change(val){
                this.search_card.pagesize = val;
                this.search_card.page = 1;
                this.update_search();
            },
            /**
             * Pagination page-change handler: switches to the selected page
             * and reruns the search.
             * @param {number} val - The new 1-based page number.
             */
            search_card_current_change(val){
                this.search_card.page = val;
                this.update_search();
            },
            /**
             * Open the clicked view in a new tab.
             * @param {Object} row - The view row; row.idd is the view id.
             */
            navigate_to_view(row){
                window.open("/view/" + row.idd, "_blank");
            },
            /**
             * Navigate to the create-view page.
             */
            navigate_to_create(){
                window.open("/create", "_self");
            }
        }
        });
    }
};

const ui = new UI("addition-ui");
export default ui;
