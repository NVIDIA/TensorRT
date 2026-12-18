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

// SVG renderer and interaction layer of the graph viewer.
import * as dagre from "../depends/graph.js";
import { meta_data_file, node_color_formater, onnxdtype_to_string, known_keywords } from "./constants.js";
import { ViewerUI } from "./viewer_ui.js";
import { BirdEyeView } from "./birdeye.js";
import { Graph } from "./graph_model.js";

/**
 * SVG renderer and interaction controller for an ONNX graph view: lays out
 * nodes/edges, draws them into an <svg> element, and handles selection,
 * zooming, panning, hotkeys, and URL-hash state.
 */
export class ONNXRender{
    /**
     * Create a renderer bound to a logical view id.
     * @param {string} view_id - Identifier of this view; stored on the instance.
     */
    constructor(view_id){
        this.view_id = view_id;
    }

    /**
     * Measure the rendered pixel size of a node label using a hidden,
     * memoized scratch SVG (created lazily and appended to document.body).
     * @param {string} name - Label text to measure.
     * @param {boolean} [simplify=true] - If true, measure only the part after the last "/".
     * @returns {Object} {width, height} in pixels, including node box padding.
     */
    measure_node_size(name, simplify=true){
        // Measuring inside the live graph SVG forces a full relayout per call
        // (once per node). Measure in a hidden scratch SVG instead and memoize:
        // op-type labels repeat heavily, so most lookups hit the cache.
        const text = simplify ? this.simplify_title(name) : name;
        if(this._measure_cache == null) this._measure_cache = new Map();
        const cached = this._measure_cache.get(text);
        if(cached != null) return {width: cached.width, height: cached.height};

        if(this._measure_svg == null){
            this._measure_svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
            this._measure_svg.style.position = "absolute";
            this._measure_svg.style.left = "-10000px";
            this._measure_svg.style.top = "0";
            this._measure_svg.style.visibility = "hidden";
            // Inherit the graph's font context: measuring under document.body
            // (13px) instead of #screen (15px) shrinks every node box.
            const screen_style = window.getComputedStyle(this.screen);
            this._measure_svg.style.fontSize = screen_style.fontSize;
            this._measure_svg.style.fontFamily = screen_style.fontFamily;
            document.body.appendChild(this._measure_svg);
        }

        const title = document.createElementNS("http://www.w3.org/2000/svg", "text");
        title.textContent = text;
        title.setAttribute("x", 5);
        title.setAttribute("y", 19);
        title.classList.add("g-node-title");
        this._measure_svg.appendChild(title);

        const box = title.getBBox();
        this._measure_svg.removeChild(title);
        const size = {width: box.width + 12, height: box.height + 8};
        this._measure_cache.set(text, size);
        return {width: size.width, height: size.height};
    }

    /**
     * Draw one edge as an SVG cubic-bezier path plus an invisible wider clone
     * used as the click target, and an optional shape/dtype label. Mutates the
     * edge (clamps endpoint points, sets line_element, label_text_element,
     * show_name) and inserts the created elements into this.screen.
     * @param {Object} edge - Layouted edge with points, from/to nodes, name, shape and dtype.
     */
    draw_link(edge){
        const px = this.size_config.content_padding_width;
        const py = this.size_config.content_padding_height;
        const points = edge.points;
        const line = document.createElementNS("http://www.w3.org/2000/svg", "path");

        if(points.length > 0){
            if(points[0].x + px > edge.from.x + edge.from.width * 0.5)
                points[0].x = edge.from.x + edge.from.width * 0.5 - px;
            else if(points[0].x + px < edge.from.x - edge.from.width * 0.5)
                points[0].x = edge.from.x - edge.from.width * 0.5 - px;

            const last = points[points.length - 1];
            if(last.y + py >= edge.to.y - edge.to.height * 0.5 && last.y + py <= edge.to.y + edge.to.height * 0.5){
                if(last.x + px >= edge.to.x){
                    last.x = edge.to.x + edge.to.width * 0.5 - px + 5;
                }else if(last.x + px < edge.to.x){
                    last.x = edge.to.x - edge.to.width * 0.5 - px - 5;
                }
            }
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

        copied_line.classList.add("g-node-link-copyed");
        /**
         * Pointer-down on the invisible wide clone of the edge line.
         * Ctrl/Cmd-click selects every edge sharing this tensor name plus all
         * their endpoint nodes; a plain click selects just this edge and its
         * two endpoint nodes. Either way, opens the tensor info dialog.
         * @param {MouseEvent} e - Pointerdown event on the edge hit-target.
         */
        copied_line.addEventListener("pointerdown", (e)=>{
            e.preventDefault();
            e.stopPropagation();

            if(e.ctrlKey || e.metaKey){
                const node_ids = [];
                // was `const edges` reassigned in the else-branch: a TypeError
                // whenever the edge had no mapping entry
                const edges = this.edges_mapping[edge.name] || [];
                for(const related_edge of edges){
                    node_ids.push(related_edge.to.raw.idd);
                    node_ids.push(related_edge.from.raw.idd);
                }
                this.select_nodes_list({clear: true}, node_ids);
                this.select_tensors_list({clear: true}, edges);
                this.viewer_ui.show_tensor_info_dlg(...edges);
            }else{
                this.select_nodes({clear: true, current_node_id: edge.to.raw.idd}, edge.to.raw.idd, edge.from.raw.idd);
                this.select_tensors({clear: true}, edge);
                this.viewer_ui.show_tensor_info_dlg(edge);
            }
        });

        const edge_shape_string = edge.shape != null ? this.shape_to_string(edge.shape) : "";
        const edge_dtype_string = edge.dtype != null ? edge.dtype : "";
        let show_name = null;
        let edge_render = null;
        if(this.extra_functions.tensors_render != null){
            edge_render = this.extra_functions.tensors_render[edge.name];
            if(edge_render != null){
                if(edge_render.color != null) line.style["stroke"] = edge_render.color;
                if(edge_render.width != null) line.style["stroke-width"]  = edge_render.width;
                if(edge_render.title != null) show_name = edge_render.title;
            }
        }

        if(show_name == null){
            if(edge_shape_string != "" || edge_dtype_string != ""){
                if(edge_dtype_string != ""){
                    show_name = "{shape} [{dtype}]";
                }else{
                    show_name = "{shape}";
                }
            }
        }

        const draw_target = this._draw_target || this.screen;
        draw_target.appendChild(line);
        draw_target.appendChild(copied_line);
        if(show_name){
            show_name = show_name.replaceAll("{shape}", edge_shape_string).replaceAll("{dtype}", edge_dtype_string);
            edge.show_name = show_name;
            
            const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
            text.setAttribute("transform", "translate(" + (edge.x + px) + "," + (edge.y + py - 10) + ")");
            text.classList.add("g-node-link-shape");
            const span = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
            span.setAttribute("xml:space", "preserve");
            span.setAttribute("dy", "1em");
            span.setAttribute("x", "1");
            span.textContent = show_name;
            text.appendChild(span);

            if(edge_render != null){
                if(edge_render.title_color != null) text.style["fill"] = edge_render.title_color;
                if(edge_render.title_font_size != null) text.style["font-size"] = edge_render.title_font_size;
                if(edge_render.title_font_weight != null) text.style["font-weight"] = edge_render.title_font_weight;
            }

            edge.label_text_element = text;
            draw_target.appendChild(text);
        }
    }

    /**
     * Shorten a node title to the segment after the last "/".
     * @param {?string} title - Full node/tensor name; may be null or empty.
     * @returns {string} The simplified title, or "" for null/empty input.
     */
    simplify_title(title){
        if(title == null || title == "") return "";
        const p = title.lastIndexOf("/");
        if(p != -1) return title.substring(p + 1);
        return title;
    }

    /**
     * Draw one node as an SVG group (rounded rect + title text), apply
     * optype-based and custom colors, append it to this.screen, store it on
     * node.element, and attach the click-to-select handler.
     * @param {Object} node - Layouted node with x/y/width/height and raw ONNX data.
     */
    draw_node(node){
        const raw = node.raw;
        const title = document.createElementNS("http://www.w3.org/2000/svg", "text");
        const isIOTensor = node.type == "input" || node.type == "output";
        const className  = isIOTensor ? "io-tensor-node" : "operator-node";
        title.textContent = isIOTensor ? this.simplify_title(raw.name) : raw.optype;
        title.setAttribute("x", 5);
        title.setAttribute("y", 19);
        title.classList.add("g-node-title");

        let left = node.x - node.width  * 0.5;
        let top  = node.y - node.height * 0.5 + 1;

        const body = document.createElementNS("http://www.w3.org/2000/svg", "g");
        body.setAttribute("transform", "translate(" + left + "," + top + ")");
        body.classList.add("g-node");
        body.classList.add(className);
        const background = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        background.setAttribute("x", 0);
        background.setAttribute("y", 0);
        background.setAttribute("rx", 5);
        background.classList.add("g-node-background");
        background.setAttribute("width",  node.width);
        background.setAttribute("height", node.height);

        let node_render = null;
        if(!isIOTensor){
            if(raw.optype in node_color_formater){
                background.style["fill"] = node_color_formater[raw.optype].fill;
            }

            if(this.extra_functions.nodes_render != null){
                node_render = this.extra_functions.nodes_render[node.raw.idd];
                if(node_render != null){
                    if(node_render.background_color != null) background.style["fill"] = node_render.background_color;
                }
            }
            // background.style["fill"] = raw.optype in node_color_formater ? node_color_formater[raw.optype].fill : "#000";
        }

        if(node_render != null){
            if(node_render.text_color != null) title.style["fill"] = node_render.text_color;
        }

        node.element = body;
        body.appendChild(background);
        body.appendChild(title);
        (this._draw_target || this.screen).appendChild(body);

        /**
         * Pointer-down on a node body. Shows the node details panel and
         * selects the node; holding Ctrl/Cmd adds to the current selection
         * instead of replacing it. Also scrolls the related profile/compare
         * tables to this node when it becomes the sole current node.
         * @param {MouseEvent} e - Pointerdown event on the node group.
         */
        body.addEventListener("pointerdown", (e)=>{
            e.preventDefault();
            // Right-click on a node: pop the chat "Add to current session"
            // menu at the pointer (selecting the node first when nothing is
            // selected). Other non-left buttons are ignored entirely -
            // selection and profile cycling belong to the LEFT button.
            if(e.button === 2){
                e.stopPropagation();
                try{
                    if(this.selected_nodes.length === 0)
                        this.select_nodes({clear: true, current_node_id: node.raw.idd}, node.raw.idd);
                    if(this.viewer_ui.chat_show_selection_menu != null)
                        this.viewer_ui.chat_show_selection_menu(e.clientX, e.clientY);
                }catch(err){
                    console.error(err);
                }
                return;
            }
            if(e.button !== 0) return;
            // preventDefault suppresses the browser's focus transfer, so an
            // input focused elsewhere (e.g. the chat box) would keep
            // swallowing the hotkeys - blur it explicitly.
            if(document.activeElement != null && document.activeElement !== document.body)
                document.activeElement.blur();
            const clear = !(e.metaKey || e.ctrlKey);
            // With Ctrl/Cmd held the event must keep bubbling so the
            // background box-select gesture can START on a node - otherwise
            // a band drag whose pointerdown lands on a node never begins and
            // the selection appears to randomly fail on dense graphs. The
            // band's rectangle always contains its anchor point, so this
            // node ends inside the released band and stays selected.
            if(clear) e.stopPropagation();

            try{
                // Select FIRST: a failure while building the info panel must
                // never block the selection itself.
                this.select_nodes({clear: clear, current_node_id: node.raw.idd}, node.raw.idd);
                this.viewer_ui.show_node(node);
                this.viewer_ui.scroll_to_related_profile_and_compare_table(clear ? node : null);
            }catch(err){
                console.error(err);
                this.viewer_ui.$message({message: "Node selection failed: " + err.message, center: true, showClose: true, type: "error"});
            }
        });
    }

    /**
     * Format a tensor shape as an "x"-separated string, e.g. "1x3x224x224".
     * @param {Array<number|string>} shape - Dimensions; non-numeric entries render as "?".
     * @returns {string} The joined shape string.
     */
    shape_to_string(shape){
        return shape.map(x=>(typeof x == 'number' ? x : "?")).join("x");
    }

    /**
     * Format a tensor's dtype and shape for display.
     * @param {?Object} tensor_info - Object with shape (array) and optional dtype (string).
     * @param {*} io - Unused.
     * @param {string} [type="shape_right"] - Layout: "shape_right" ("[dtype] shape"),
     *     "shape_left" ("shape [dtype]") or "shape_only" (shape alone).
     * @returns {?string} The formatted string, null if tensor_info/shape is missing,
     *     or undefined for an unrecognized type.
     */
    format_shape(tensor_info, io, type="shape_right"){
        if(tensor_info == null || tensor_info.shape == null){
            return null;
        }

        if(type == "shape_right"){
            return (tensor_info.dtype ? "[" + tensor_info.dtype + "] " : "") + this.shape_to_string(tensor_info.shape);
        }else if(type == "shape_left"){
            return this.shape_to_string(tensor_info.shape) + (tensor_info.dtype ? " [" + tensor_info.dtype + "]" : "");
        }else if(type == "shape_only"){
            return this.shape_to_string(tensor_info.shape);
        }
    }

    /**
     * Convert a node attribute value to a human-readable string. Special-cases
     * Cast's "to" attribute (mapped through onnxdtype_to_string) and joins
     * array values with ", ".
     * @param {Object} attr - Attribute with name and value fields.
     * @param {Object} node - Raw ONNX node owning the attribute (its optype is checked).
     * @returns {string} Display string for the attribute value.
     */
    convert_to_display_string(attr, node){
        if(node.optype == "Cast"){
            if(attr.name == "to"){
                if(attr.value in onnxdtype_to_string)
                    return onnxdtype_to_string[attr.value];
            }
        }
        if(attr.value instanceof String){
            return attr.value;
        }else if(attr.value instanceof Array){
            return attr.value.join(", ");
        }else{
            return attr.value + "";
        }
    }

    /**
     * Build layout instances for graph inputs, operator nodes and outputs,
     * wire directed edges between them via tensor names, then position
     * everything using the precomputed graph.layout if present or a dagre
     * layout otherwise.
     * @param {Object} graph - Parsed ONNX graph with input, node, output and optional layout.
     * @param {?Object} tensor_info - Map of tensor name to {shape, dtype} used to label edges.
     * @param {boolean} [show_layername=false] - Size operator nodes by layer name instead of optype.
     * @returns {Object} {nodes, edges, node_mapping, nodes_by_output, nodes_by_input}
     *     where node_mapping is keyed by node idd and the by-tensor maps list
     *     consumer/producer node instances.
     */
    network_layout(graph, tensor_info, show_layername=false){
        const nodes_with_addition_info = [];
        const nodes_by_input  = {};
        const nodes_by_output = {};
        const edges = [];
        const node_mapping = {};
    
        for(const input of graph.input){
            const box = this.measure_node_size(input.name);
            const instance = {
                width: box.width,
                height: box.height,
                v: input.idd + "",
                parent: null,
                type: "input",
                raw: {
                    optype: "Input",
                    name: input.name,
                    input: [],
                    output: [input.name],
                    idd: input.idd,
                    dtype: input.dtype,
                    shape: input.shape,
                    attrs: [{
                            dtype: "int32",
                            name: "dtype",
                            value: input.dtype,
                            value_show: input.dtype,
                            expend: false
                        },
                        {
                            dtype: "int32_array",
                            name: "shape",
                            value: input.shape,
                            value_show: "[" + input.shape.join(", ") + "]",
                            expend: false
                        },
                    ],
                },
            };
            nodes_with_addition_info.push(instance);
            nodes_by_output[input.name] = [instance];
        }
    
        for(const node of graph.node){
            const box = this.measure_node_size(show_layername ? node.name : node.optype);
            const instance = {
                width: box.width,
                height: box.height,
                v: node.idd + "",
                parent: null,
                type: "operation",
                raw: node,
                current_focus_profile: 0,
                current_focus_profile_compared: 0
            };
            nodes_with_addition_info.push(instance);
    
            for(const tensor of node.input){
                if(tensor == "") continue;
                if(!(tensor in nodes_by_input)){
                    nodes_by_input[tensor] = [];
                }
                nodes_by_input[tensor].push(instance);
            }
    
            for(const tensor of node.output){
                if(tensor == "") continue;
                if(!(tensor in nodes_by_output)){
                    nodes_by_output[tensor] = [];
                }
                nodes_by_output[tensor].push(instance);
            }
        }
    
        for(const output of graph.output){
            const box = this.measure_node_size(output.name);
            const instance = {
                width: box.width,
                height: box.height,
                v: output.idd + "",
                parent: null,
                type: "output",
                raw: {
                    optype: "Output",
                    name: output.name,
                    input: [output.name],
                    domain: "",
                    dtype: output.dtype,
                    shape: output.shape,
                    attrs: [{
                            dtype: "int32",
                            name: "dtype",
                            value: output.dtype,
                            value_show: output.dtype,
                            expend: false
                        },
                        {
                            dtype: "int32_array",
                            name: "shape",
                            value: output.shape,
                            value_show: "[" + output.shape.join(", ") + "]",
                            expend: false
                        },
                    ],
                    output: [],
                    idd: output.idd
                },
            };
            nodes_with_addition_info.push(instance);
            if(!(output.name in nodes_by_input)){
                nodes_by_input[output.name] = [];
            }
            nodes_by_input[output.name].push(instance);
        }

        for(const node of nodes_with_addition_info){
            // The edge lists link every node to the whole graph. Marked raw,
            // Vue never walks them when a node or edge lands in reactive
            // dialog state (Node Info, Tensor Info, a new issue): deep
            // observation of thousands of linked nodes overflows the call
            // stack, and below that it makes the whole graph reactive.
            node.inputs = Vue.markRaw([]);
            node.outputs = Vue.markRaw([]);
            node_mapping[node.raw.idd] = node;
        }
    
        for(const node of nodes_with_addition_info){
            let edge_ins, edge_outs;
            if(node.type == "input"){
                edge_ins = [node];
                edge_outs = [];
                const items = nodes_by_input[node.raw.name];
                if(items != null){
                    for(const item of items){
                        edge_outs.push({node: item, name: node.raw.name, shape: node.raw.shape, dtype: node.raw.dtype});
                    }
                }
            }else if(node.type == "output"){
                edge_ins = nodes_by_output[node.raw.name];
                if(edge_ins == null) edge_ins = [];
                edge_outs = [{node: node, name: node.raw.name, shape: node.raw.shape, dtype: node.raw.dtype}];
            }else if(node.type == "operation"){
                edge_ins = [node];
                edge_outs = [];
                for(const out of node.raw.output){
                    if(!(out in nodes_by_input)) continue;
                    for(const item of nodes_by_input[out]){
                        const tensor_shape_info = tensor_info != null ? tensor_info[out] : null;
                        edge_outs.push({node: item, name: out, shape: tensor_shape_info != null ? tensor_shape_info.shape : null, dtype: tensor_shape_info != null ? tensor_shape_info.dtype : null});
                    }
                }
            }
            
            for(const i of edge_ins){
                for(const o of edge_outs){
                    const edge = {
                        v: i.v,       // from, input
                        w: o.node.v,  // to,   output
                        labeloffset: 15,
                        labelpos: "r",
                        minlen: 1,
                        weight: 1,
                        width: 1,
                        height: 1,
                        name: o.name,
                        shape: o.shape,
                        dtype: o.dtype
                    };
                    edges.push(edge);
                    i.outputs.push(edge);
                    o.node.inputs.push(edge);
                }
            }
        }

        if(graph.layout){
            for(let i = 0; i < graph.layout.nodes.length; ++i){
                const a = graph.layout.nodes[i];
                const b = nodes_with_addition_info[i];
                b.x = a.x;
                b.y = a.y;
            }
            
            for(let i = 0; i < graph.layout.edges.length; ++i){
                const a = graph.layout.edges[i];
                const b = edges[i];
                b.x = a.x;
                b.y = a.y;
                b.points = a.points;
            }
        }else{
            dagre.layout(nodes_with_addition_info, edges, {nodesep: 50, ranksep: 20}, {});
        }

        for(const node of nodes_with_addition_info){
            delete node.v;
            delete node.parent;
        }

        for(const edge of edges){
            edge.from = node_mapping[parseInt(edge.v)];
            edge.to   = node_mapping[parseInt(edge.w)];
            delete edge.v;
            delete edge.w;
            delete edge.weight;
            delete edge.width;
            delete edge.minlen;
            delete edge.labelpos;
            delete edge.labeloffset;
            delete edge.height;
        }
        return {nodes: nodes_with_addition_info, edges: edges, node_mapping: node_mapping, nodes_by_output: nodes_by_output, nodes_by_input: nodes_by_input};
    }

    /**
     * Populate this.extra_functions as a map of function_name to parameters
     * from the graph's extra_functions list; leaves it empty when absent.
     * @param {?Array<Object>} extra_functions - Entries with function_name and parameters.
     */
    parse_extra_functions(extra_functions){
        this.extra_functions = {};
        if(extra_functions == null || extra_functions.length == null)
            return;

        for(const func of extra_functions){
            this.extra_functions[func.function_name] = func.parameters;
        }
    }

    /**
     * Attach the layers of a TensorRT layer-info dump to the graph nodes they
     * cover (matched by ONNX node name) and resolve each layer's latency from
     * its embedded kernel-match profile or the profile JSON. Layers without
     * ONNXNames - a --profilingVerbosity=layer_names_only dump lists bare
     * layer-name strings - cover no node and are skipped.
     * @param {?Object} layerinfo - Layer-info JSON ({Layers: [...]}), or null when absent.
     * @param {?Object} profile - Profile JSON keyed by layer name, or null when absent.
     * @param {string} profiles_key - Node raw field that receives the layers ("profiles" or "profiles_compared").
     * @returns {undefined}
     */
    join_layer_profiles(layerinfo, profile, profiles_key){
        if(!layerinfo) return;
        for(const layer of layerinfo.Layers){
            const names = layer.ONNXNames == null ? [] : layer.ONNXNames;
            for(const name of names){
                if(!(name in this.node_name_lookup_table)) continue;
                const node = this.node_name_lookup_table[name];
                if (layer.profile != null) {
                    layer.Profile = layer.profile;
                    layer.Latency = layer.Profile.averageMs;
                } else if (profile && (layer.Name in profile)) {
                    // todo: remove this branch. we shall avoid joining the profile and the layerinfo in the frontend as much as possible.
                    layer.Profile = profile[layer.Name];
                    layer.Latency = layer.Profile.averageMs;
                } else {
                    layer.Latency = 0;
                }
                node.raw[profiles_key].push(layer);
            }
        }
    }

    /**
     * Main rendering entry: resets selection state, indexes initializers and
     * tensor info, computes the layout, joins profile/layerinfo data
     * onto nodes, sizes the SVG viewport, and draws every node and edge.
     * @param {Object} graph - Full graph JSON (nodes, tensors, optional profile,
     *     layerinfo and kernel_match sections).
     */
    render_graph(graph){
        this.inputs = [];
        this.outputs = [];
        this.initializer_by_name = {};
        this.selected_nodes = [];
        this.selected_node_id_set = new Set();
        this.selected_nodes_current = null;
        this.selected_tensors = [];
        this.current_preview_nodes = [];
        this.model_input_mapping = {};
        this.model_output_mapping = {};

        this.graph = graph;
        this.tensor_info_map = {};
        this.node_mapping = {};
        this.edge_mapping = {};
        for(const init of graph.initializer)
            this.initializer_by_name[init.name] = init;

        for(const info of graph.tensor_info)
            this.tensor_info_map[info.name] = info;

        for(const inp of graph.input)
            this.tensor_info_map[inp.name] = inp;

        for(const out of graph.output)
            this.tensor_info_map[out.name] = out;

        for(const node of graph.node){
            for(const attr of node.attrs){
                attr.value_show = this.convert_to_display_string(attr, node);
                attr.expend     = false;
            }
        }
        
        // todo: profile_name_to_idd is used to join the profile and the layerinfo in the frontend. need to remove this.
        this.profile_name_to_idd = {};
        if(graph.profile != null && graph.layerinfo != null){
            // One filter pass instead of per-index splices (which is O(n^2)
            // when many layers lack profile entries).
            graph.layerinfo.Layers = graph.layerinfo.Layers.filter((layer)=>{return layer.Name in graph.profile;});
        }

        if(graph.profile){
            for(const profile_name of Object.keys(graph.profile)){
                this.profile_name_to_idd[profile_name] = graph.profile[profile_name].idd;
            }
        }

        const layout_info = this.network_layout(graph, this.tensor_info_map);
        this.nodes = layout_info.nodes;
        this.edges = layout_info.edges;
        this.node_mapping = layout_info.node_mapping;
        this.node_name_lookup_table = {};
        this.nodes_by_output = layout_info.nodes_by_output;
        this.nodes_by_input  = layout_info.nodes_by_input;
        this.edges_mapping = {};  // name -> edges
        this.edges_idd_mapping = {};  // idd -> edge
        let edge_idd = 0;
        for(const edge of this.edges){
            edge.idd = edge_idd++;
            this.edges_idd_mapping[edge.idd] = edge;
            if(this.edges_mapping[edge.name] == null){
                this.edges_mapping[edge.name] = [];
            }
            this.edges_mapping[edge.name].push(edge);
        }

        if(graph.kernel_match){
            const list_groups = [];
            const group_indexs = Object.keys(graph.kernel_match);
            let max_group_index = 0;
            for(let i = 0; i < group_indexs.length; ++i){
                max_group_index = Math.max(max_group_index, group_indexs[i]);
            }
            for(let i = 0; i < max_group_index + 1; ++i){
                if(!(i in graph.kernel_match)) continue;
                const group = graph.kernel_match[i];
                group.index = list_groups.length;
                list_groups.push(group);
            }
            graph.kernel_match = list_groups;
        }

        // set for profile data.
        for(const node of this.nodes){
            node.raw.profiles = [];
            node.raw.profiles_compared = [];
        }

        let max_x = 0, max_y = 0;
        for(const node of this.nodes){
            max_x = Math.max(max_x, node.x + node.width * 0.5);
            max_y = Math.max(max_y, node.y + node.height * 0.5);
            if(node.raw.name && node.raw.name != "")
                this.node_name_lookup_table[node.raw.name] = node;
        }

        this.join_layer_profiles(graph.layerinfo, graph.profile, "profiles");
        this.join_layer_profiles(graph.layerinfo_compared, graph.profile_compared, "profiles_compared");

        this.size_config = {
            content_padding_width: 300,
            content_padding_height: 100,
            content_width: max_x + 600,
            content_height: max_y + 200,
        }

        for(const node of this.nodes){
            node.x += this.size_config.content_padding_width;
            node.y += this.size_config.content_padding_height;
        }

        for(const inp of graph.input){
            this.inputs.push(this.node_mapping[inp.idd]);
            this.model_input_mapping[inp.name] = inp;
        }

        for(const out of graph.output){
            this.outputs.push(this.node_mapping[out.idd]);
            this.model_output_mapping[out.name] = out;
        }

        this.screen.setAttribute("width", this.size_config.content_width);
        this.screen.setAttribute("height", this.size_config.content_height);
        this.screen.setAttribute("viewBox", "0 0 " + this.size_config.content_width + " " + this.size_config.content_height);

        // Batch all node/edge elements through document fragments: appending
        // thousands of elements one-by-one into the live SVG repeatedly
        // invalidates the render tree. Edges are drawn first so they paint
        // below the nodes (same z-order the per-element inserts produced).
        this._draw_target = document.createDocumentFragment();
        for(const edge of this.edges)
            this.draw_link(edge);
        this.screen.appendChild(this._draw_target);

        this._draw_target = document.createDocumentFragment();
        for(const node of this.nodes)
            this.draw_node(node);
        this.screen.appendChild(this._draw_target);
        this._draw_target = null;
    }

    /**
     * Temporarily highlight the given nodes (e.g. while hovering search
     * results), clearing any previous preview/selection highlight first.
     * @param {...number} node_ids - Node idd values; unknown ids are skipped.
     */
    preview_nodes(...node_ids){
        for(const node of this.selected_nodes)
            node.element.classList.remove("g-node-focused-highlight");
        
        for(const node of this.current_preview_nodes)
            node.element.classList.remove("g-node-focused-highlight");

        this.current_preview_nodes = [];
        for(let i = 0; i < node_ids.length; ++i){
            const node_id = node_ids[i];
            if(!(node_id in this.node_mapping)) continue;
            const node = this.node_mapping[node_id];
            node.element.classList.add("g-node-focused-highlight");
            this.current_preview_nodes.push(node);
        }
    }
    
    /**
     * Generate Python builder-DSL code lines that reconstruct the selected
     * subgraph (or the whole graph if nothing is selected): Input/Tensor
     * definitions followed by one layer call per operator and Output calls.
     * @returns {Array<string>} Code lines; empty array when the subgraph has no nodes.
     */
    get_subgraph_codelines_python(){
        const nodes = this.selected_nodes.length > 0 ? this.selected_nodes : this.nodes;
        const graph = new Graph(nodes, this.initializer_by_name, this.model_input_mapping, this.model_output_mapping);
        const network_def = [];
        const definition = [];
        const vars_mapping = {"": "empty"};
        let var_counter = 0;
        let const_counter = 0;
        let out_counter = 0;
        let tensor_names_set = new Set();
        if(graph.nodes.length == 0) return [];

        /**
         * Allocate the next sequential variable name ("var1", "var2", ...).
         * @returns {string} A fresh variable name.
         */
        const make_var = ()=>{
            var_counter += 1;
            return "var" + var_counter;
        };

        let tensor_counter = 0;
        /**
         * Allocate the next tensor name ("x1", "x2", ...) that does not
         * collide with any existing tensor name; registers it in the set.
         * @returns {string} A unique tensor name.
         */
        const make_tensor_name = ()=>{
            let output = null;
            while(true){
                tensor_counter += 1;
                output = "x" + tensor_counter;
                if(!tensor_names_set.has(output)){
                    tensor_names_set.add(output);
                    break;
                }
            }
            return output;
        };

        let layer_name_mapping = {};
        /**
         * Produce a unique layer name by appending a per-optype counter,
         * e.g. "Conv1", "Conv2".
         * @param {string} optype - Operator type used as the name prefix.
         * @returns {string} The generated layer name.
         */
        const query_layer_name = (optype)=>{
            if(layer_name_mapping[optype] == null){
                layer_name_mapping[optype] = 1;
            }else{
                layer_name_mapping[optype] += 1;
            }
            return optype + layer_name_mapping[optype];
        };

        const dtype_mapping = {
            "float64": "fp64",
            "float32": "fp32",
            "float16": "fp16",
            "bfloat16": "bf16",
            "float8e4m3fn": "fp8",
            "float8e5m2": "fp8e5m2",
            "float8e8m0": "fp8e8m0",
            "float4e2m1": "nvfp4",
            "int8": "i8",
            "uint8": "u8",
            "int4": "i4",
            "uint4": "u4",
            "int32": "i32",
            "int64": "i64",
            "bool": "bool"
        };

        /**
         * Emit code for a constant input: small Reshape shapes and scalar/1-d
         * integer constants are inlined as literals; anything else appends an
         * "initN = Tensor(...)" definition line and returns its name.
         * @param {string} name - Tensor name of the constant in the graph.
         * @param {string} optype - Optype of the consuming node (Reshape gets special-cased).
         * @returns {string|number} A literal value/list or the generated init variable name.
         */
        const make_const = (name, optype)=>{
            const value = graph.get_constant(name);
            const is_layout_op = optype == "Reshape";
            if(is_layout_op){
                if(value.data_view.length <= 32){
                    return "[" + value.data_view + "]";
                }
            }

            if(value != null && (value.dtype == "int32" || value.dtype == "int64")){
                if(value.shape.length == 0)
                    return value.data_view[0];
                else if(value.shape.length == 1 && value.shape[0] == 1)
                    return "[" + value.data_view[0] + "]";
            }

            const_counter += 1;
            const const_name = "init" + const_counter;
            const dtype = dtype_mapping[value.dtype] == null ? "\"" + value.dtype + "\"" : dtype_mapping[value.dtype];
            definition.push(const_name + " = Tensor(" + dtype + ", [" + value.shape + "], \"" + name + "\")")
            return const_name;
        };

        /**
         * Allocate the next sequential output variable name ("out1", "out2", ...).
         * @returns {string} A fresh output variable name.
         */
        const make_out = ()=>{
            out_counter += 1;
            return "out" + out_counter;
        };

        for(const node of graph.nodes){
            if(node.type != "operation") continue;
            for(const inp of node.raw.input){
                if(inp == null || inp == "")
                    continue;

                tensor_names_set.add(inp);
            }

            for(const out of node.raw.output)
                tensor_names_set.add(out);
        }

        for(const init_name of Object.keys(graph.initializer_map)){
            tensor_names_set.add(init_name);
        }

        for(const node of graph.nodes){
            if(node.type != "operation") continue;

            const input_variables = [];
            let index_of_input = 0;
            let attributes = [...node.raw.attrs];
            for(const inp of node.raw.input){
                if(inp == null || inp == ""){
                    input_variables.push("\"\"");
                    continue;
                }

                if((node.raw.optype == "Squeeze" || node.raw.optype == "Unsqueeze") && index_of_input == 1 && graph.is_constant(inp)){
                    const value = graph.get_constant(inp);
                    attributes.push({
                        dtype: "int_array",
                        name: "axes",
                        value: [value.data_view]
                    });
                    index_of_input += 1;
                    continue;
                }

                if(graph.is_constant(inp)){
                    if(vars_mapping[inp] == null){
                        vars_mapping[inp] = make_const(inp, node.raw.optype);
                    }
                    input_variables.push(vars_mapping[inp]);
                }else{
                    if(vars_mapping[inp] == null){
                        vars_mapping[inp] = make_var();
                    }
                    input_variables.push(vars_mapping[inp]);
                }
                index_of_input += 1;
            }

            for(const attr of attributes){
                let value = attr.value;
                // Only a bare integer literal needs ".0" to stay a Python float.
                // Values that stringify in exponential form ("1e-7") or are
                // non-finite must be left as-is, or "1e-7.0" is a SyntaxError.
                if(attr.dtype == "float" && value != null && /^-?\d+$/.test("" + value)){
                    value = value + ".0";
                }
                if(attr.dtype == "int_array" || attr.dtype == "float_array"){
                    value = "[" + value.join(",") + "]";
                    if(node.raw.optype == "Conv" || node.raw.optype == "ConvTranspose"){
                        let have_diff_value = false;
                        let val0 = attr.value[0];
                        for(const v of attr.value){
                            if(v != val0){
                                have_diff_value = true;
                                break;
                            }
                        }

                        if(!have_diff_value){
                            value = val0;
                        }

                        if(attr.name == "dilations" && value == 1 || 
                            attr.name == "pads" && value == 0 ||
                            attr.name == "strides" && value == 1){
                            continue;
                        }
                    }
                }else if(attr.dtype == "string"){
                    value = "\"" + value + "\"";
                }else{
                    if(node.raw.optype == "Conv" || node.raw.optype == "ConvTranspose"){
                        if(attr.name == "group" && value == 1)
                            continue;
                    }

                    if(node.raw.optype == "ConstantOfShape"){
                        if(attr.dtype.startsWith("tensor")){
                            let tensor_type = attr.dtype.substring(7);
                            if(tensor_type == ""){
                                tensor_type = "int64";
                            }
                            value = "[" + value.join(",") + "]";
                            value = "np.array(" + value + ", dtype=np." + tensor_type + ")";
                        }
                    }
                }
                input_variables.push(attr.name + "=" + value);
            }

            // One entry per output POSITION: an omitted optional output ("")
            // keeps its slot - assigned to the throwaway "empty" variable and
            // named "" in onames, so it stays omitted - or every later output
            // would shift onto the wrong slot. Trailing omitted outputs are
            // simply dropped (ONNX allows leaving them out).
            const node_outputs = [...node.raw.output];
            while(node_outputs.length > 1 && (node_outputs[node_outputs.length - 1] == null || node_outputs[node_outputs.length - 1] == ""))
                node_outputs.pop();
            const output_variables = [];
            let specific_output_names = [];
            for(const out of node_outputs){
                if(out == null || out == ""){
                    output_variables.push("empty");
                    specific_output_names.push("\"\"");
                    continue;
                }
                if(vars_mapping[out] == null){
                    vars_mapping[out] = make_out();
                }
                output_variables.push(vars_mapping[out]);
                specific_output_names.push("\"" + make_tensor_name() + "\"");
            }

            if(specific_output_names.length == 1){
                specific_output_names = specific_output_names[0];
            }else{
                specific_output_names = "[" + specific_output_names.join(",") + "]";
            }

            input_variables.push("onames=" + specific_output_names);

            if(node.raw.optype != "QDQ")
                input_variables.push("name=\"" + query_layer_name(node.raw.optype) + "\"");

            const output_string = output_variables.join(", ");
            let input_string  = input_variables.join(", ");
            let make_using_optype = node.raw.optype;
            if(node.raw.optype == "Conv"){
                for(const attr of node.raw.attrs){
                    if(attr.name == "kernel_shape" && attr.value != null && attr.value.length == 1){
                        make_using_optype = "Conv1d";
                    }
                }
            }

            if(make_using_optype == "Split"){
                network_def.push(output_string + " = " + make_using_optype + "(" + input_string + ", outputs=" + output_variables.length + ")");
            }else if(!known_keywords.has(make_using_optype)){
                if(output_variables.length > 1){
                    input_variables.push("outputs=" + output_variables.length);
                }
                if(node.raw.domain != ""){
                    input_variables.push("domain=\"" + node.raw.domain + "\"");
                }
                input_string = input_variables.join(", ");
                network_def.push(output_string + " = layer(\"" + make_using_optype + "\", " + input_string + ")");
            }else{
                if(output_variables.length > 1){
                    input_variables.push("outputs=" + output_variables.length);
                }
                if(node.raw.domain != ""){
                    input_variables.push("domain=\"" + node.raw.domain + "\"");
                }
                input_string = input_variables.join(", ");
                network_def.push(output_string + " = " + make_using_optype + "(" + input_string + ")");
            }
        }

        definition.push("");
        // The generated code must compile under the SOURCE model's opset:
        // hardcoding 17 broke old-opset models whose nodes still carry
        // attribute-form Squeeze/Split/... (invalid at 17).
        const onnx_config = this.graph != null ? this.graph.onnx_config : null;
        let opset_versions = [17];
        let ir_version = 10;
        let producer = "pytorch 2.0.1";
        if(onnx_config != null){
            const defaults = (onnx_config.opset_imports || []).filter((imp)=>{return imp.domain == "" || imp.domain == "ai.onnx";});
            if(defaults.length > 0) opset_versions = defaults.map((imp)=>{return imp.version;});
            if(onnx_config.ir_version != null) ir_version = onnx_config.ir_version;
            if(onnx_config.producer_name) producer = onnx_config.producer_name;
        }
        definition.push("config_onnx(opset=[" + opset_versions.join(", ") + "], producer_name=" + JSON.stringify(producer) + ", doc_string=None, ir_version=" + ir_version + ")");
        definition.push("");
        for(const input of graph.inputs){
            const shape_info = this.tensor_info_map[input];
            // const name = vars_mapping[input];
            const name = input;
            if(shape_info == null){
                definition.push(vars_mapping[input] + " = Input(fp32, [1], \"" + name + "\")");
            }else{
                const shape_info_strings = [];
                for(const s of shape_info.shape){
                    if(typeof(s) == "string")
                        shape_info_strings.push("\"" + s + "\"");
                    else
                        shape_info_strings.push(s);
                }
                const dtype = dtype_mapping[shape_info.dtype] == null ? "\"" + shape_info.dtype + "\"" : dtype_mapping[shape_info.dtype];
                definition.push(vars_mapping[input] + " = Input(" + dtype + ", [" + shape_info_strings.join(",") + "], \"" + name + "\")");
            }
        }

        for(const output of graph.outputs){
            let outname = vars_mapping[output];
            const shape_info = this.tensor_info_map[output];
            if(shape_info == null){
                network_def.push("Output(" + outname + ", fp32, [1])");
            }else{
                const shape_info_strings = [];
                for(const s of shape_info.shape){
                    if(typeof(s) == "string")
                        shape_info_strings.push("\"" + s + "\"");
                    else
                        shape_info_strings.push(s);
                }
                const dtype = dtype_mapping[shape_info.dtype] == null ? "\"" + shape_info.dtype + "\"" : dtype_mapping[shape_info.dtype];
                network_def.push("Output(" + outname + ", " + dtype + ", [" + shape_info_strings.join(",") + "], \"" + output + "\")");
            }
        }
        return definition.concat(network_def);
    }

    /**
     * Generate the Python code for the current selection and open the
     * subgraph preview dialog with it (u hotkey).
     */
    show_subgraph_preview(){
        const codelines = this.get_subgraph_codelines_python();
        this.viewer_ui.show_subgraph_preview(codelines);
    }

    /**
     * Copy the selected nodes' names to the clipboard as a quoted,
     * bracketed list (y hotkey), showing a confirmation message.
     */
    copy_selected_nodes_name_to_clipboard(){
        let code = this.selected_nodes.map((a)=>{return a.raw.name;});
        code = "[" + code.map((a)=>{return "\"" + a + "\"";}).join(", ") + "]";
        this.viewer_ui.copy_content(code, "Selected node names have been copied!");
    }

    /**
     * Expand the current selection to include every upstream producer node
     * reachable from the selected nodes, back to the model inputs (g hotkey).
     * No-op when nothing is selected.
     */
    automatic_connect_nodes_to_model_input(){
        if(this.selected_nodes.length == 0) return;

        // Explicit stack: recursing per producer hop overflowed on deep models.
        /**
         * Iteratively walk producers upstream from a node, adding every
         * visited node's idd to the container, stopping at model inputs.
         * @param {Object} node - Starting node instance.
         * @param {Set<number>} container - Accumulator of visited node idd values (mutated).
         */
        const iter_to_model_input = (node, container)=>{
            const stack = [node];
            while(stack.length > 0){
                const current = stack.pop();
                if(container.has(current.raw.idd)) continue;
                container.add(current.raw.idd);
                if(current.type == "input") continue;
                for(const input of current.raw.input){
                    const producers = this.nodes_by_output[input];
                    if(producers == null || producers.length == 0) continue;
                    for(const producer of producers){
                        stack.push(producer);
                    }
                }
            }
        };

        const nodeids_connected_to_model_input = new Set();
        for(const n of this.selected_nodes) {
            iter_to_model_input(n, nodeids_connected_to_model_input);
        }
        this.select_nodes_list({clear: true, current_node_id: this.selected_nodes_current ? this.selected_nodes_current.raw.idd : null}, Array.from(nodeids_connected_to_model_input));
    }

    /**
     * Expand the current selection into a self-contained partition
     * (f hotkey): BFS downstream to mark successors, BFS upstream to mark
     * predecessors and input-independent (constant) subgraphs, then select
     * every node that is both a predecessor and a successor/constant.
     */
    automatic_complete_select_nodes() {
        var node_input_dependent = new Set();
        var nodes_inst = {};
        var tensor_producer = {};
        var tensor_consumers = {};
        const nodes = this.nodes;
        for (const n of nodes) {
            for (const a of n.raw.input) {
                if (!(a in tensor_consumers)) {
                    tensor_consumers[a] = [];
                }
                tensor_consumers[a].push(n);
            }
            for (const a of n.raw.output) {
                tensor_producer[a] = n;
            }
        }
        
        for(const n of this.selected_nodes) {
            nodes_inst[n.raw.idd] = n;
        }

        var nodes_visited = new Set();
        var nodes_fifo = [];
        for (const v of this.inputs) {
            if (v.raw.name in tensor_consumers) {
                for (const nn of tensor_consumers[v.raw.name]) {
                    if (!nodes_visited.has(nn.raw.idd)) {
                        nodes_fifo.push(nn);
                    }
                }
            }
        }
        let fifo_head = 0;
        while (fifo_head < nodes_fifo.length) {
            var n = nodes_fifo[fifo_head++];
            node_input_dependent.add(n.raw.idd);
            if (!nodes_visited.has(n.raw.idd)) {
                nodes_visited.add(n.raw.idd);
                for (const a of n.raw.output){
                    if (a in tensor_consumers) {
                        for (const nn of tensor_consumers[a]) {
                            if (!nodes_visited.has(nn.raw.idd)) {
                                nodes_fifo.push(nn);
                            }
                        }
                    }
                }
            }
        }
    
        const PREDECESSOR = 1;
        const SUCCESSOR = 2;
        const CONSTANT = 4;
    
        var node_st = {};
    
        // search_down
        nodes_visited = new Set();
        nodes_fifo = Object.values(nodes_inst);
        fifo_head = 0;
        while (fifo_head < nodes_fifo.length) {
            var n = nodes_fifo[fifo_head++];
            if (!nodes_visited.has(n.raw.idd)) {
                nodes_visited.add(n.raw.idd);
                node_st[n.raw.idd] = ((node_st[n.raw.idd] || 0) | SUCCESSOR);
                for (const a of n.raw.output){
                    if (a in tensor_consumers) {
                        for (const nn of tensor_consumers[a]) {
                            if (!nodes_visited.has(nn.raw.idd)) {
                                nodes_fifo.push(nn);
                            }
                        }
                    }
                }
            }
        }
    
        // search_up_constant
        nodes_visited = new Set();
        nodes_fifo = Object.values(nodes_inst);
        fifo_head = 0;
        while (fifo_head < nodes_fifo.length) {
            var n = nodes_fifo[fifo_head++];
            if (!nodes_visited.has(n.raw.idd)) {
                nodes_visited.add(n.raw.idd);
                node_st[n.raw.idd] = ((node_st[n.raw.idd] || 0) | PREDECESSOR);
                if (!node_input_dependent.has(n.raw.idd)) {
                    node_st[n.raw.idd] = ((node_st[n.raw.idd] || 0) | CONSTANT);
                }
                for (const a of n.raw.input){
                    if (a in tensor_producer) {
                        const nn = tensor_producer[a];
                        if ((!((node_st[nn.raw.idd] || 0) & SUCCESSOR)) && node_input_dependent.has(nn.raw.idd)) {
                            continue;
                        }
                        if (!nodes_visited.has(nn.raw.idd)) {
                            nodes_fifo.push(nn);
                        }
                    }
                }
            }
        }
    
        var partition_nodes = {};
        for (const n of nodes) {
            const st = (node_st[n.raw.idd] || 0);
            if ((st & PREDECESSOR) && ((st & SUCCESSOR) || (st & CONSTANT))) {
                partition_nodes[n.raw.idd] = n;
            }
        }
        this.select_nodes_list({clear: true}, Object.values(partition_nodes).map((a)=>{return a.raw.idd;}));
    }

    /**
     * Remove the selection highlight from all selected tensor edges and
     * clear this.selected_tensors.
     */
    clean_selected_tensors(){
        for(const tensor of this.selected_tensors){
            if(tensor != null && tensor.line_element != null)
                tensor.line_element.classList.remove("g-node-link-selected");
        }
        this.selected_tensors = [];
    }

    /**
     * Highlight the given tensor edges as selected, optionally replacing the
     * previous tensor selection.
     * @param {Object} option - {clear: boolean} - when true, drop the previous selection list.
     * @param {...Object} edges - Edge objects (with line_element) to select.
     */
    select_tensors(option, ...edges){
        return this.select_tensors_list(option, edges);
    }

    /**
     * Array-parameter form of select_tensors - safe for arbitrarily large
     * edge lists (high fan-out tensors).
     * @param {Object} option - Same options as select_tensors.
     * @param {Array<Object>} edges - Edge objects to highlight.
     */
    select_tensors_list(option, edges){
        for(const tensor of this.selected_tensors){
            tensor.line_element.classList.remove("g-node-link-selected");
        }
        
        if(option.clear){
            this.selected_tensors = [];
        }

        for(const edge of edges){
            this.selected_tensors.push(edge);
            edge.line_element.classList.add("g-node-link-selected");
        }
    }

    /**
     * Core node-selection routine: updates highlight CSS classes (normal or
     * "compared" style), dedupes ids via a Set, tracks the current node,
     * recomputes total/compared latency for the selection summary, refreshes
     * the selection dialog, and encodes the selection into the URL hash.
     * @param {Object} option - {clear: boolean, current_node_id: ?number,
     *     render_style: ?string ("compared" for the compared color scheme),
     *     issue_id: ?number appended to the URL hash}.
     * @param {...number} node_ids - Node idd values to select; unknown ids are
     *     skipped. Callers with UNBOUNDED id lists must use select_nodes_list
     *     instead: spreading tens of thousands of arguments overflows the
     *     call stack (RangeError).
     */
    select_nodes(option, ...node_ids){
        return this.select_nodes_list(option, node_ids);
    }

    /**
     * Array-parameter form of select_nodes - safe for arbitrarily large id
     * lists (a myelin/fused profile can reference most of the graph).
     * @param {Object} option - Same options as select_nodes.
     * @param {Array<number>} node_ids - Node idd values to select; unknown ids
     *     are skipped. The array is mutated (current_node_id is pushed into it).
     */
    select_nodes_list(option, node_ids){
        // On clear, sweep EVERY node: an interrupted band drag can leave
        // preview highlights on nodes that never entered selected_nodes, and
        // 'c' must clear those too.
        const nodes_to_unpaint = option.clear ? this.nodes : this.selected_nodes;
        for(const node of nodes_to_unpaint){
            if(node == null || node.element == null) continue;
            node.element.classList.remove("g-node-focused");
            node.element.classList.remove("g-node-focused-highlight");
            node.element.classList.remove("g-node-focused-compared");
            node.element.classList.remove("g-node-focused-compared-highlight");
        }

        let focused_class_name = "g-node-focused";
        let focused_current_class_name = "g-node-focused-highlight";
        if(option.render_style == "compared"){
            focused_class_name = "g-node-focused-compared";
            focused_current_class_name = "g-node-focused-compared-highlight";
        }

        for(const node of this.current_preview_nodes)
            node.element.classList.remove(focused_current_class_name);

        if(option.clear){
            this.selected_nodes = [];
            this.selected_node_id_set = new Set();
            this.clean_selected_tensors();
        }
        if(this.selected_node_id_set == null){
            this.selected_node_id_set = new Set(this.selected_nodes.map((node)=>{return node.raw.idd;}));
        }

        if(!node_ids.includes(option.current_node_id)){
            node_ids.push(option.current_node_id);
        }

        let current_node_id = 0;
        if("current_node_id" in option && option.current_node_id != null){
            current_node_id = option.current_node_id;
        }

        let current_node = null;
        for(let i = 0; i < node_ids.length; ++i){
            const node_id = node_ids[i];
            if(!(node_id in this.node_mapping)) continue;
            const node = this.node_mapping[node_id];
            if(node_id == current_node_id){
                current_node = node;
            }
            // Set membership: indexOf over a growing array froze the tab when
            // selecting the whole graph (f/g hotkeys, box select).
            if(this.selected_node_id_set.has(node.raw.idd)) continue;
            this.selected_node_id_set.add(node.raw.idd);
            this.selected_nodes.push(node);
        }

        this.selected_nodes_current = current_node;
        for(const node of this.selected_nodes){
            if(node == current_node){
                node.element.classList.add(focused_current_class_name);
            }else{
                node.element.classList.add(focused_class_name);
            }
        }

        let selected_node_ids = [];
        let select_nodes_total_latency = 0;
        let select_nodes_total_compared_latency = 0;
        const repeated_mapping = {};
        const repeated_compared_mapping = {};
        for(const node of this.selected_nodes){
            if(node != current_node){
                selected_node_ids.push(node.raw.idd);
            }
            for(const profile of node.raw.profiles){
                if(profile.Name in repeated_mapping) continue;
                repeated_mapping[profile.Name] = true;
                select_nodes_total_latency += profile.Profile ? profile.Profile.averageMs : 0;
            }
            for(const profile of node.raw.profiles_compared){
                if(profile.Name in repeated_compared_mapping) continue;
                repeated_compared_mapping[profile.Name] = true;
                select_nodes_total_compared_latency += profile.Profile ? profile.Profile.averageMs : 0;
            }
        }

        this.viewer_ui.selected_nodes_summary.selected.total_nodes = this.selected_nodes.length;
        this.viewer_ui.selected_nodes_summary.selected.major_latency = select_nodes_total_latency;
        this.viewer_ui.selected_nodes_summary.selected.compared_latency = select_nodes_total_compared_latency;
        this.viewer_ui.update_select_dlg(this.selected_nodes);
        let url = [];
        if(selected_node_ids.length > 0)
            url.push("select=" + selected_node_ids.join(","));
        
        if(current_node)
            url.push("current=" + current_node.raw.idd);

        if(option.issue_id != null)
            url.push("issue=" + option.issue_id);
        
        if(url.length > 0){
            location.hash = url.join("&");
        }else{
            history.pushState("", document.title, window.location.pathname
                + window.location.search);
        }

        // Selection changes show up on the minimap immediately.
        if(this.bev != null && this.bev.refresh != null && this.viewer_ui.bird_eye_view.show)
            this.bev.refresh();
    }

    /**
     * Page-coordinate offset of the SVG screen's top-left corner (accounts
     * for the graph container's padding and horizontal centering); needed to
     * convert graph coordinates into window scroll targets.
     * @returns {{x: number, y: number}} Offset in page pixels.
     */
    screen_page_offset(){
        const sb = this.screen.getBoundingClientRect();
        return {x: sb.left + window.scrollX, y: sb.top + window.scrollY};
    }

    /**
     * Scroll the window so a tensor edge's label position is brought into view.
     * @param {Object} tensor - Edge object with layout x/y coordinates.
     * @param {string} [behavior="instant"] - window.scrollTo behavior ("instant"/"smooth").
     * @param {string} [pos="top"] - "top" leaves a small top gap, otherwise centers at 25% height.
     */
    scroll_to_tensor(tensor, behavior="instant", pos="top"){
        const topgap = pos == "top" ? Math.max(125, window.innerHeight * 0.2) : window.innerHeight * 0.25;
        const offset = this.screen_page_offset();
        window.scrollTo({
            left: tensor.x * this.screen_scale + offset.x - window.innerWidth * 0.5,
            top:  tensor.y * this.screen_scale + offset.y - topgap,
            behavior: behavior
        });
    }

    /**
     * Scroll the window so the node with the given id is brought into view,
     * accounting for the current zoom scale and the screen's page offset.
     * No-op for unknown ids.
     * @param {number} node_id - Node idd to scroll to.
     * @param {string} [behavior="instant"] - window.scrollTo behavior ("instant"/"smooth").
     * @param {string} [pos="top"] - "top" leaves a small top gap, otherwise centers at 25% height.
     */
    scroll_to(node_id, behavior="instant", pos="top"){
        if(!(node_id in this.node_mapping)) return;
        const node   = this.node_mapping[node_id];
        const topgap = pos == "top" ? Math.max(125, window.innerHeight * 0.2) : window.innerHeight * 0.25;
        const offset = this.screen_page_offset();
        window.scrollTo({
            left: node.x * this.screen_scale + offset.x - window.innerWidth * 0.5,
            top:  node.y * this.screen_scale + offset.y - topgap,
            behavior: behavior
        });
    }

    /**
     * Install pointerdown/pointermove/pointerup listeners on the SVG's parent
     * implementing two drag modes: panning the view (plain left-drag) and
     * rubber-band node selection (Ctrl/Cmd + left-drag). This is the owner's
     * v1 implementation ported as-is - do not restructure it. The only
     * adaptations are viewer_ui naming, explicit px units, keeping
     * selected_node_id_set in sync with the live splice, and a cleanup path
     * for cancelled gestures.
     */
    setup_pointer_move_event(){
        let screen_pointer = {down: false};
        /**
         * Left-button press on the graph background: starts a drag gesture.
         * With Ctrl/Cmd it begins box selection (snapshots the selected ids
         * for the drag, shows the rubber-band rect and the realtime summary),
         * otherwise it begins panning; captures the pointer and sets the
         * matching cursor.
         * @param {MouseEvent} e - Pointerdown event on the screen container.
         */
        this.screen.parentElement.addEventListener("pointerdown", (e)=>{
            if(!(e.button == 0 && e.buttons == 1)) return;

            const mode = e.metaKey || e.ctrlKey ? "select_nodes_by_bbox" : "move_screen";
            e.preventDefault();
            e.stopPropagation();
            // Clicking the graph takes the keyboard back: blur whichever
            // input currently holds the focus so the hotkeys (c/f/g/...)
            // work again.
            if(document.activeElement != null && document.activeElement !== document.body)
                document.activeElement.blur();

            const current_select_node_ids = {};
            for(const node of this.selected_nodes)
                current_select_node_ids[node.raw.idd] = true;

            screen_pointer = {
                x: e.x,
                y: e.y,
                scrollx: window.scrollX,
                scrolly: window.scrollY,
                down: true,
                mode: mode,
                floating_nodes: [],
                current_select_node_ids: current_select_node_ids
            };
            if(mode == "select_nodes_by_bbox"){
                this.select_nodes_bbox_element.style["left"] = e.x + "px";
                this.select_nodes_bbox_element.style["top"] = e.y + "px";
                this.select_nodes_bbox_element.style["width"] = "1px";
                this.select_nodes_bbox_element.style["height"] = "1px";
                this.select_nodes_bbox_element.style["display"] = "unset";
                this.viewer_ui.selected_nodes_summary.realtime.show = true;
            }
            this.screen.style["cursor"] = mode == "move_screen" ? "move" : "crosshair";
            this.screen.setPointerCapture(e.pointerId);
        });

        /**
         * Commit and end the box gesture: adds the floating set to the
         * selection, hides the rubber-band rect and realtime summary,
         * restores the cursor, releases the capture and clears the drag
         * flag. Shared by pointerup and by the lost-pointerup guard (a
         * pointermove arriving with no buttons pressed means the release
         * happened but its event never reached us - the user's selection
         * must still commit and the band must still disappear).
         * @param {MouseEvent} e - The pointer event ending the gesture.
         */
        const finish_gesture = (e)=>{
            if(screen_pointer.mode == "select_nodes_by_bbox"){
                const node_ids = [];
                for(const node of screen_pointer.floating_nodes){
                    node_ids.push(node.raw.idd);
                }
                this.select_nodes_list({clear: false}, node_ids);
                this.select_nodes_bbox_element.style["display"] = "none";
                this.viewer_ui.selected_nodes_summary.realtime.show = false;
            }
            this.screen.style["cursor"] = "auto";
            if(this.screen.hasPointerCapture(e.pointerId))
                this.screen.releasePointerCapture(e.pointerId);
            screen_pointer.down = false;
        };

        /**
         * Pointer drag on the graph background: in pan mode scrolls the
         * window with the pointer; in box-select mode this is the owner's v1
         * logic verbatim - previously-selected nodes in the floating set are
         * spliced out of the selection (sweep-to-deselect), then the floating
         * set is rebuilt from every node intersecting the current rectangle
         * and highlighted, and the realtime summary is refreshed.
         * @param {MouseEvent} e - Pointermove event on the screen container.
         */
        this.screen.parentElement.addEventListener("pointermove", (e)=>{
            if(!screen_pointer.down) return;
            e.preventDefault();
            e.stopPropagation();
            if(e.buttons == 0){
                finish_gesture(e);
                return;
            }
            // Releasing Cmd/Ctrl mid-drag ends the box gesture right away,
            // committing what the band currently covers - otherwise the band
            // keeps following the cursor without its modifier, which reads
            // as broken.
            if(screen_pointer.mode == "select_nodes_by_bbox" && !(e.metaKey || e.ctrlKey)){
                finish_gesture(e);
                return;
            }

            if(screen_pointer.mode == "move_screen"){
                window.scrollTo({
                    left: screen_pointer.x - e.x + screen_pointer.scrollx,
                    top: screen_pointer.y - e.y + screen_pointer.scrolly,
                });
            }else if(screen_pointer.mode == "select_nodes_by_bbox"){
                let left   = Math.min(screen_pointer.x, e.x) - 2;
                let top    = Math.min(screen_pointer.y, e.y) - 2;
                let width  = Math.abs(screen_pointer.x - e.x);
                let height = Math.abs(screen_pointer.y - e.y);
                let right  = left + width;
                let bottom = top  + height;
                this.select_nodes_bbox_element.style["left"]   = left + "px";
                this.select_nodes_bbox_element.style["top"]    = top + "px";
                this.select_nodes_bbox_element.style["width"]  = Math.max(width - 2, 0) + "px";
                this.select_nodes_bbox_element.style["height"] = Math.max(height - 2, 0) + "px";

                const sb = this.screen.getBoundingClientRect();
                const pb = this.screen.parentElement.getBoundingClientRect();
                const diff_x = sb.left - pb.left;
                const diff_y = sb.top - pb.top;
                left   = (left + window.scrollX - diff_x) / this.screen_scale;
                top    = (top + window.scrollY - diff_y) / this.screen_scale;
                right  = (right + window.scrollX - diff_x) / this.screen_scale;
                bottom = (bottom + window.scrollY - diff_y) / this.screen_scale;

                for(const node of screen_pointer.floating_nodes){
                    if(node.raw.idd in screen_pointer.current_select_node_ids){
                        const idx = this.selected_nodes.indexOf(node);
                        if(idx >= 0) this.selected_nodes.splice(idx, 1);
                        if(this.selected_node_id_set != null)
                            this.selected_node_id_set.delete(node.raw.idd);
                        if(this.selected_nodes_current === node)
                            this.selected_nodes_current = null;
                        delete screen_pointer.current_select_node_ids[node.raw.idd];
                    }
                    node.element.classList.remove("g-node-focused");
                    node.element.classList.remove("g-node-focused-highlight");
                    node.element.classList.remove("g-node-focused-compared");
                    node.element.classList.remove("g-node-focused-compared-highlight");
                }

                const select_nodes = [];
                let select_nodes_total_latency = 0;
                let select_nodes_total_compared_latency = 0;
                const repeated_mapping = {};
                const repeated_compared_mapping = {};
                for(const node of this.nodes){
                    const nleft = node.x - node.width * 0.5;
                    const ntop  = node.y - node.height * 0.5;
                    const nright  = nleft + node.width;
                    const nbottom = ntop + node.height;

                    const min_right  = Math.min(right, nright);
                    const min_bottom = Math.min(bottom,  nbottom);
                    const max_left   = Math.max(left, nleft);
                    const max_top    = Math.max(top, ntop);
                    if(min_right >= max_left && min_bottom >= max_top){
                        select_nodes.push(node);
                        node.element.classList.add("g-node-focused");
                        for(const profile of node.raw.profiles){
                            if(profile.Name in repeated_mapping) continue;
                            repeated_mapping[profile.Name] = true;
                            select_nodes_total_latency += profile.Profile ? profile.Profile.averageMs : 0;
                        }
                        for(const profile of node.raw.profiles_compared){
                            if(profile.Name in repeated_compared_mapping) continue;
                            repeated_compared_mapping[profile.Name] = true;
                            select_nodes_total_compared_latency += profile.Profile ? profile.Profile.averageMs : 0;
                        }
                    }
                }
                this.viewer_ui.selected_nodes_summary.realtime.total_nodes = select_nodes.length;
                this.viewer_ui.selected_nodes_summary.realtime.major_latency = select_nodes_total_latency;
                this.viewer_ui.selected_nodes_summary.realtime.compared_latency = select_nodes_total_compared_latency;
                screen_pointer.floating_nodes = select_nodes;
            }
        });
        /**
         * Pointer release ending a drag gesture: in box-select mode adds the
         * floating set to the selection (deselections already happened live
         * while dragging) and hides the rubber-band rect; always restores the
         * cursor and releases the capture.
         * @param {MouseEvent} e - Pointerup event on the screen container.
         */
        this.screen.parentElement.addEventListener("pointerup", (e)=>{
            if(!screen_pointer.down) return;
            e.preventDefault();
            e.stopPropagation();
            finish_gesture(e);
        });
        /**
         * Pointer cancellation: ends the drag without adding the floating
         * set. Unpaints floating nodes that are not selected so a cancelled
         * gesture cannot leave ghost highlights behind.
         * @param {MouseEvent} e - Pointercancel event on the screen container.
         */
        this.screen.parentElement.addEventListener("pointercancel", (e)=>{
            if(!screen_pointer.down) return;
            for(const node of screen_pointer.floating_nodes){
                if(this.selected_node_id_set != null && this.selected_node_id_set.has(node.raw.idd)) continue;
                node.element.classList.remove("g-node-focused");
            }
            this.select_nodes_bbox_element.style["display"] = "none";
            this.viewer_ui.selected_nodes_summary.realtime.show = false;
            this.screen.style["cursor"] = "auto";
            if(this.screen.hasPointerCapture(e.pointerId))
                this.screen.releasePointerCapture(e.pointerId);
            screen_pointer.down = false;
        });
    }

    /**
     * Install the global keydown handler for hotkeys: Ctrl/Cmd+f/e/g/u/i/q
     * toggle panels (search, bird-eye view, selection list, profile view,
     * compare view; i/q and u are removed when the matching report data is
     * absent), while bare c/f/g/y/u run selection actions and Escape closes
     * the topmost open panel. All of them are inactive while a modal dialog
     * (e.g. the fullscreen Subgraph Editor) is open.
     */
    setup_global_keys_event(){
        const _this = this;
        const allow_keys = {
            "f": ()=>{_this.viewer_ui.open_search_plane();},
            "e": ()=>{
                _this.viewer_ui.bird_eye_view.show = !_this.viewer_ui.bird_eye_view.show;
                if(_this.viewer_ui.bird_eye_view.show) _this.bev.refresh();
            },
            "g": ()=>{_this.viewer_ui.select_list_dlg.show = !_this.viewer_ui.select_list_dlg.show;},
            "u": ()=>{_this.viewer_ui.open_profile_view_plane();},
            "i": ()=>{_this.viewer_ui.open_compare_view_plane();},
            "q": ()=>{_this.viewer_ui.compare_view_plane_to_bottom();},
        };

        if(!_this.viewer_ui.with_kernel_match_report){
            delete allow_keys["i"];
            delete allow_keys["q"];
        }

        if(!_this.viewer_ui.with_profile_data){
            delete allow_keys["u"];
        }

        /**
         * Global keydown handler (inactive while a modal dialog is open).
         * With Ctrl/Cmd it dispatches to the
         * allow_keys panel togglers; without modifiers (and not while typing
         * in an input/textarea/text-editor/contenteditable) it runs: c = clear selection,
         * f = auto-complete selection, g = connect selection to model inputs,
         * y = copy selected names, u = subgraph preview, Escape = close the
         * first open dialog/panel in priority order.
         * @param {KeyboardEvent} e - The keydown event.
         */
        // Capture-phase guard: pressing the pointer anywhere on the render
        // surface takes the keyboard back from whichever input holds the
        // focus (chat box, search box, ...). Runs in the capture phase so a
        // child handler's stopPropagation cannot swallow it.
        // Node right-clicks open the selection menu; keep the browser's own
        // context menu away from them (empty graph areas keep the native menu).
        this.screen.parentElement.addEventListener("contextmenu", (e)=>{
            if(e.target != null && e.target.closest != null && e.target.closest(".g-node") != null)
                e.preventDefault();
        });
        document.addEventListener("pointerdown", (e)=>{
            const active = document.activeElement;
            if(active == null || active === document.body) return;
            if(!(active.localName == "input" || active.localName == "textarea" || active.isContentEditable)) return;
            if(e.target == null || e.target.closest == null) return;
            if(active.contains(e.target)) return;
            if(this.screen.parentElement.contains(e.target))
                active.blur();
        }, true);

        window.addEventListener("keydown", (e)=>{

            // Any editable surface counts as typing: native fields, monaco's
            // .text-editor and contenteditable hosts (the chat input).
            // Synthetic keydown events (browser autofill, password
            // managers, some IMEs) arrive without e.key - nothing to do.
            if(e.key == null)
                return;
            // A visible modal dialog (the fullscreen Subgraph Editor, any
            // modal el-dialog) owns the keyboard: the graph hotkeys and panel
            // shortcuts would act on the main graph hidden behind it ('u'
            // would even regenerate the editor's code), and Escape is handled
            // by the dialog itself. The overlay element can outlive a closed
            // dialog (hidden), so check VISIBILITY, not presence.
            const modal_overlay = document.querySelector(".v-modal");
            if(modal_overlay != null && modal_overlay.style.display != "none")
                return;
            const typing = e.target.localName == "input" || e.target.localName == "textarea"
                || (e.target.classList != null && e.target.classList.contains("text-editor"))
                || e.target.isContentEditable === true;
            if((e.metaKey || e.ctrlKey)){
                // Never hijack shortcuts while the user is typing in a field
                // (Ctrl+F in an input must keep its normal meaning).
                if(typing)
                    return;
                const key = e.key.toLowerCase();
                if(!(key in allow_keys))
                    return;

                e.preventDefault();
                e.stopPropagation();
                allow_keys[key]();
            }else{
                const key = e.key.toLowerCase();
                if(key != "escape" && typing)
                    return;

                const hotkey_actions = {
                    "c": ()=>{this.select_nodes({clear: true});},
                    "f": ()=>{this.automatic_complete_select_nodes();},
                    "g": ()=>{this.automatic_connect_nodes_to_model_input();},
                    "y": ()=>{this.copy_selected_nodes_name_to_clipboard();},
                    "u": ()=>{this.show_subgraph_preview();},
                };
                if(key in hotkey_actions){
                    e.preventDefault();
                    e.stopPropagation();
                    try{
                        hotkey_actions[key]();
                    }catch(err){
                        // A silent throw here leaves half-updated selection
                        // state behind ("random" selection failures).
                        console.error(err);
                        this.viewer_ui.$message({message: "Hotkey '" + key + "' failed: " + err.message, center: true, showClose: true, type: "error"});
                    }
                }else if(key == "escape"){
                    // Floating panels go through the window manager, which
                    // closes them in most-recently-focused order (like a
                    // desktop window manager); modal dialogs never get here.
                    if(this.viewer_ui.window_manager.close_top()){
                        e.preventDefault();
                        e.stopPropagation();
                    }
                }
            }
        });
    }

    /**
     * Parse the current location.hash ("#key=value&key2=value2") into a map.
     * @returns {Object} Key/value string pairs; empty object when there is no hash.
     */
    parse_hash(){
        if(!(location.hash && location.hash.length > 1))
            return {};

        const result = {};
        const vars   = location.hash.substring(1).split("&");
        for(const item of vars){
            const p = item.indexOf("=");
            if(p != -1){
                const key   = item.substring(0, p);
                const value = item.substring(p + 1);
                result[key] = value;
            }
        }
        return result;
    }

    /**
     * Apply the initial view state encoded in the URL hash: restore node
     * selection ("select"/"current"), scroll to the current node or to the
     * first model input, open an issue panel ("issue"), and open the panel
     * named by "show" (debugging, layerperf, perfcomparison, tree,
     * modelsummary, healthcheck, modelminimap), reporting
     * an error message for unknown panel names.
     */
    setup_default_view(){
        const hash_param = this.parse_hash();
        if("current" in hash_param)
            hash_param.current = parseInt(hash_param.current);

        const node_ids = "current" in hash_param ? [hash_param.current] : [];
        let do_not_need_scroll_to = false;
        if(hash_param.select != null){
            const node_ids_string = hash_param.select.split(",");
            for(const idd of node_ids_string){
                if(idd.length > 0)
                    node_ids.push(parseInt(idd));
            }
        }
        if(node_ids.length > 0){
            this.select_nodes_list({clear: true, current_node_id: hash_param.current}, node_ids);
            this.scroll_to(node_ids[0], "instant", "center");
            do_not_need_scroll_to = true;
        }

        if(this.inputs.length > 0 && !do_not_need_scroll_to)
            this.scroll_to(this.inputs[0].raw.idd, "instant", "top");

        if("issue" in hash_param){
            hash_param.issue = parseInt(hash_param.issue);
            this.viewer_ui.issuelist_view_plane_to_bottom(hash_param.issue);
        }

        if(hash_param.show == "debugging"){
            this.show_subgraph_preview();
        }else if(hash_param.show == "layerperf"){
            if(this.viewer_ui.with_profile_data){
                this.viewer_ui.function_button_click("open-profile-view");
            }else{
                this.viewer_ui.$message.error("Layer performance view is not available for this view, due to the model does not have layer info.");
            }
        }else if(hash_param.show == "perfcomparison"){
            if(this.viewer_ui.with_kernel_match_report){
                this.viewer_ui.function_button_click("open-compare-view");
            }else{
                this.viewer_ui.$message.error("Comparison view is not available for this view, due to the model does not have kernel match report.");
            }
        }else if(hash_param.show == "tree"){
            this.viewer_ui.function_button_click("open-tree-view");
        }else if(hash_param.show == "modelsummary"){
            this.viewer_ui.function_button_click("open-viewinfo-view");
        }else if(hash_param.show == "healthcheck"){
            this.viewer_ui.function_button_click("open-health-check-view");
        }else if(hash_param.show == "modelminimap"){
            this.viewer_ui.function_button_click("open-bird-eye-view");
        }else if(hash_param.show != null){
            this.viewer_ui.$message.error({message: "Unsupported panel name: [" + hash_param.show + "]. Valid options are: layerperf, perfcomparison, tree, modelsummary, healthcheck, modelminimap", duration: 5000});
        }
    }

    /**
     * Queue a zoom step centered at a viewport point and debounce its
     * application (10 ms) so rapid wheel events are batched into one resize.
     * @param {number} scale - Delta added to screen_scale (result clamped to [0.05, 1.5]).
     * @param {number} cx - Zoom center x in viewport pixels.
     * @param {number} cy - Zoom center y in viewport pixels.
     */
    zoom(scale, cx, cy){
        this.screen_scale_events.push([scale, cx, cy]);

        /**
         * Debounced zoom worker: drains all queued [scale, cx, cy] events,
         * accumulates the resulting scale and scroll offsets so the zoom
         * stays anchored at the cursor, then resizes the SVG and scrolls.
         */
        const zoom_implement = ()=>{
            let events = [];
            events = [this.screen_scale_events, this.screen_scale_events = events][0];

            if(events.length == 0) return;
            let new_width = 0;
            let new_height = 0;
            let ax = window.scrollX;
            let ay = window.scrollY;
            const sb = this.screen.getBoundingClientRect();
            const pb = this.screen.parentElement.getBoundingClientRect();
            const diff_x = sb.left - pb.left;
            const diff_y = sb.top - pb.top;

            for(const event of events){
                const [scale, cx, cy] = event;
                const old_scale = this.screen_scale;
                this.screen_scale = Math.max(0.05, Math.min(this.screen_scale + scale, 1.5));
                ax = (cx + ax - diff_x) / old_scale * this.screen_scale - cx + diff_x;
                ay = (cy + ay - diff_y) / old_scale * this.screen_scale - cy + diff_y;
                new_width  = this.size_config.content_width * this.screen_scale;
                new_height = this.size_config.content_height * this.screen_scale;
            }
            this.screen.setAttribute("width", new_width);
            this.screen.setAttribute("height", new_height);
            window.scrollTo({left: ax, top: ay});
        };

        if(this.zoom_timer)
            clearTimeout(this.zoom_timer);

        this.zoom_timer = setTimeout(zoom_implement, 10);
    }

    /**
     * Initialize the viewer once the graph JSON is loaded: set the document
     * title, render the graph, initialize the addition UI and bird-eye view,
     * wire pointer and keyboard events, close the loading overlay, and apply
     * the URL-hash default view.
     * @param {Object} graph - Full graph JSON including model_meta.
     * @returns {Promise<undefined>} Resolves when initialization finishes.
     */
    async initialize(graph){
        document.title = graph.model_meta.name;
        this.screen_scale = 1.0;
        this.screen_scale_events = [];
        this.parse_extra_functions(graph.extra_functions);
        this.render_graph(graph);
        this.viewer_ui.with_kernel_match_report = graph.model_meta.with_kernel_match_report;
        this.viewer_ui.with_profile_report      = graph.profile != null && graph.layerinfo != null;
        this.viewer_ui.initialize(this);
        this.bev.mount("bev-canvas");
        this.setup_pointer_move_event();
        this.loadingInstance.close();
        this.setup_default_view();
        this.setup_global_keys_event();
        // Signals "fully rendered and interactive" (nodes, links, key/pointer
        // handlers, default view) - tests and embedders wait on this instead
        // of polling this.nodes, which fills up before rendering completes.
        this.initialize_completed = true;
    }

    /**
     * Mount the renderer into the page: create the ViewerUI and BirdEyeView
     * helpers, grab the target SVG and selection-box elements, show a
     * fullscreen loading overlay, then asynchronously fetch the operator
     * metadata file and the graph JSON and initialize the view.
     * @param {string} screen_element_id - DOM id of the target SVG element.
     * @param {string} ui_element_id - DOM id of the ViewerUI container element.
     * @param {string} graph_url - URL of the graph JSON to fetch and render.
     */
    mount(screen_element_id, ui_element_id, graph_url){
        this.viewer_ui = new ViewerUI(this, ui_element_id);
        this.bev         = new BirdEyeView(this);
        this.screen      = document.getElementById(screen_element_id);
        this.graph_url   = graph_url;
        this.metadata    = {};
        this.select_nodes_bbox_element = document.getElementById("select-nodes-bbox");
        this.select_nodes_bbox_element.style["display"] = "none";

        this.loadingInstance = window.ELEMENT.Loading.service({ fullscreen: true });
        const metadata_ready = fetch(meta_data_file).then(async (rep)=>{
            let metadata = await rep.json();
            for(const item of metadata){
                this.metadata[item.name] = item;
            }
        });

        fetch(graph_url).then(async (rep)=>{
            // A missing graph file answers 404 with a parsable JSON body:
            // reject it here instead of initializing from that body.
            if(!rep.ok) throw new Error(("HTTP " + rep.status + " " + (rep.statusText || "")).trim());
            let graph = await rep.json();
            // The operator metadata feeds plugin classification during
            // initialize (unknown optypes count as plugins), so wait for it;
            // a failed metadata fetch must not block the graph.
            await metadata_ready.catch(()=>{});
            // Awaited so a failure while building the view also reaches the
            // handler below.
            await this.initialize(graph);
        }).catch((err)=>{
            // A failed graph fetch/parse/initialization must not leave the
            // fullscreen loading overlay up forever with no feedback.
            if(this.loadingInstance){ this.loadingInstance.close(); }
            window.ELEMENT.Message({ message: "Failed to load the graph: " + err, center: true, type: "error" });
        });
    }
};
