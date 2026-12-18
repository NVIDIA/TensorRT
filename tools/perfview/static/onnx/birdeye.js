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

// Minimap (bird's-eye view) canvas of the graph viewer.
import { getOS, node_color_formater } from "./constants.js";

/**
 * Bird's-eye (minimap) view of the whole graph rendered on a small canvas.
 * Nodes are drawn once (colored by optype like the main graph) and cached;
 * every refresh overlays the current selection and a viewport rectangle.
 * The user can click to jump, drag to pan continuously, and Ctrl/Cmd+wheel
 * anywhere to zoom the graph around the cursor.
 */
export class BirdEyeView{
    /**
     * Remember the owning renderer; drawing happens later in mount().
     * @param {ONNXRender} app - The graph renderer this minimap reflects.
     */
    constructor(app){
        this.app = app;
    }

    /**
     * Whether the dark theme is active (used to pick overlay accents).
     * @returns {boolean} True when the body carries the dark-theme class.
     */
    is_dark(){
        return document.body.classList.contains("onnx-dark-theme");
    }

    /**
     * Convert minimap pointer coordinates (CSS px) to graph coordinates.
     * @param {number} offset_x - Pointer offsetX inside the canvas.
     * @param {number} offset_y - Pointer offsetY inside the canvas.
     * @returns {{x: number, y: number}} Graph-space position.
     */
    canvas_to_graph(offset_x, offset_y){
        const ratio_x = this.canvas.width  / Math.max(1, this.canvas.clientWidth);
        const ratio_y = this.canvas.height / Math.max(1, this.canvas.clientHeight);
        return {
            x: (offset_x * ratio_x - this.canvas_cx) / this.scale + this.app.size_config.content_width * 0.5,
            y: (offset_y * ratio_y - this.canvas_cy) / this.scale + this.app.size_config.content_height * 0.5,
        };
    }

    /**
     * Convert a graph coordinate to canvas backing-store coordinates.
     * @param {number} graph_x - Graph-space x.
     * @param {number} graph_y - Graph-space y.
     * @returns {{x: number, y: number}} Canvas-space position.
     */
    graph_to_canvas(graph_x, graph_y){
        return {
            x: (graph_x - this.app.size_config.content_width * 0.5) * this.scale + this.canvas_cx,
            y: (graph_y - this.app.size_config.content_height * 0.5) * this.scale + this.canvas_cy,
        };
    }

    /**
     * Scroll the window so the given graph position is centered.
     * @param {number} graph_x - Graph-space x to center.
     * @param {number} graph_y - Graph-space y to center.
     * @param {string} [behavior="instant"] - window.scrollTo behavior.
     */
    center_on(graph_x, graph_y, behavior="instant"){
        const offset = this.app.screen_page_offset();
        window.scrollTo({
            left: graph_x * this.app.screen_scale + offset.x - window.innerWidth * 0.5,
            top: graph_y * this.app.screen_scale + offset.y - window.innerHeight * 0.5,
            behavior: behavior
        });
    }

    /**
     * Attach the minimap to a canvas element: draws every node scaled to fit
     * (colored by optype; model inputs/outputs in accent blue), caches the
     * image, defines this.refresh (selection overlay + viewport rectangle),
     * and installs the pointer (click-to-jump, drag-to-pan), scroll-redraw
     * and Ctrl/Cmd+wheel zoom handlers.
     * @param {string} canvas_id - DOM id of the target <canvas> element.
     */
    mount(canvas_id){
        this.canvas_id = canvas_id;
        this.canvas = document.getElementById(canvas_id);

        // Render at the device pixel ratio so the thumbnail stays crisp.
        const dpr = window.devicePixelRatio || 1;
        const css_width  = this.canvas.clientWidth  || 330;
        const css_height = this.canvas.clientHeight || 250;
        this.canvas.width  = Math.round(css_width * dpr);
        this.canvas.height = Math.round(css_height * dpr);

        const padding = 10 * dpr;
        this.canvas_context = this.canvas.getContext("2d");
        this.sx = (this.canvas.width - padding * 2)  / this.app.size_config.content_width;
        this.sy = (this.canvas.height - padding * 2) / this.app.size_config.content_height;
        this.scale = Math.min(this.sx, this.sy);
        this.canvas_cx = this.canvas.width * 0.5;
        this.canvas_cy = this.canvas.height * 0.5;

        /**
         * Draw one node rectangle in canvas space.
         * @param {Object} node - Layouted graph node.
         * @param {string} fill - Fill style.
         * @param {number} min_w - Minimum drawn width in canvas px.
         * @param {number} min_h - Minimum drawn height in canvas px.
         */
        const draw_node_rect = (node, fill, min_w, min_h)=>{
            const center = this.graph_to_canvas(node.x, node.y);
            const width  = Math.max(node.width * this.scale, min_w);
            const height = Math.max(node.height * this.scale, min_h);
            this.canvas_context.fillStyle = fill;
            this.canvas_context.fillRect(center.x - width * 0.5, center.y - height * 0.5, width, height);
        };

        // Base image: operations colored like the main graph, IO in accent blue.
        for(const node of this.app.nodes){
            if(node.type != "operation") continue;
            const formater = node_color_formater[node.raw.optype];
            draw_node_rect(node, formater != null ? formater.fill : "#8a8f98", 4 * dpr, 2.5 * dpr);
        }
        for(const node of this.app.nodes){
            if(node.type == "operation") continue;
            draw_node_rect(node, "#409EFF", 12 * dpr, 6 * dpr);
        }
        this.cache_image = this.canvas_context.getImageData(0, 0, this.canvas.width, this.canvas.height);

        /**
         * Redraw the minimap: cached node image, the selected nodes in the
         * selection red, then the visible-viewport rectangle in a light red
         * (clearly softer than the selection red, readable in both themes).
         */
        this.refresh = ()=>{
            const ctx = this.canvas_context;
            ctx.putImageData(this.cache_image, 0, 0);

            for(const node of this.app.selected_nodes){
                draw_node_rect(node, "#f5222d", 5 * dpr, 3 * dpr);
            }

            const offset = this.app.screen_page_offset();
            const view_left = (window.scrollX - offset.x) / this.app.screen_scale;
            const view_top  = (window.scrollY - offset.y) / this.app.screen_scale;
            const view_w = window.innerWidth  / this.app.screen_scale;
            const view_h = window.innerHeight / this.app.screen_scale;
            const p0 = this.graph_to_canvas(view_left, view_top);
            const rect_w = view_w * this.scale;
            const rect_h = view_h * this.scale;
            const accent = this.is_dark() ? "#ff9d9d" : "#f56c6c";
            ctx.strokeStyle = accent;
            ctx.lineWidth = 1.5 * dpr;
            ctx.fillStyle = this.is_dark() ? "rgba(255, 157, 157, 0.15)" : "rgba(245, 108, 108, 0.10)";
            ctx.fillRect(p0.x, p0.y, rect_w, rect_h);
            ctx.strokeRect(p0.x, p0.y, rect_w, rect_h);

            // On huge graphs the viewport shrinks below what an eye can find:
            // draw an enlarged locator ring around it (the exact viewport is
            // still painted solid inside as the precise marker).
            const min_marker = 18 * dpr;
            if(rect_w < min_marker || rect_h < min_marker){
                const center_x = p0.x + rect_w * 0.5;
                const center_y = p0.y + rect_h * 0.5;
                ctx.fillStyle = accent;
                ctx.fillRect(p0.x, p0.y, Math.max(rect_w, 2 * dpr), Math.max(rect_h, 2 * dpr));
                const ring_w = Math.max(rect_w, min_marker);
                const ring_h = Math.max(rect_h, min_marker);
                ctx.lineWidth = 2 * dpr;
                ctx.strokeRect(center_x - ring_w * 0.5, center_y - ring_h * 0.5, ring_w, ring_h);
                // Short crosshair ticks make the locator readable at a glance.
                const tick = 5 * dpr;
                ctx.beginPath();
                ctx.moveTo(center_x - ring_w * 0.5 - tick, center_y);
                ctx.lineTo(center_x - ring_w * 0.5, center_y);
                ctx.moveTo(center_x + ring_w * 0.5, center_y);
                ctx.lineTo(center_x + ring_w * 0.5 + tick, center_y);
                ctx.moveTo(center_x, center_y - ring_h * 0.5 - tick);
                ctx.lineTo(center_x, center_y - ring_h * 0.5);
                ctx.moveTo(center_x, center_y + ring_h * 0.5);
                ctx.lineTo(center_x, center_y + ring_h * 0.5 + tick);
                ctx.stroke();
            }
        };

        // Pointer: press-drag pans the viewport continuously; a short press
        // (below the drag threshold) jumps, snapping to a nearby node.
        let pointer = {down: false, moved: false, x: 0, y: 0};
        this.canvas.addEventListener("pointerdown", (e)=>{
            e.preventDefault();
            e.stopPropagation();
            pointer = {down: true, moved: false, x: e.offsetX, y: e.offsetY};
            this.canvas.setPointerCapture(e.pointerId);
        });
        this.canvas.addEventListener("pointermove", (e)=>{
            if(!pointer.down) return;
            if(Math.abs(e.offsetX - pointer.x) + Math.abs(e.offsetY - pointer.y) > 4)
                pointer.moved = true;
            if(!pointer.moved) return;
            const pos = this.canvas_to_graph(e.offsetX, e.offsetY);
            this.center_on(pos.x, pos.y);
        });
        this.canvas.addEventListener("pointerup", (e)=>{
            if(!pointer.down) return;
            pointer.down = false;
            if(this.canvas.hasPointerCapture(e.pointerId))
                this.canvas.releasePointerCapture(e.pointerId);
            if(pointer.moved){
                this.refresh();
                return;
            }

            const pos = this.canvas_to_graph(e.offsetX, e.offsetY);
            let list_nodes = [];
            for(const node of this.app.nodes){
                const addi_dist = node.type == "input" || node.type == "output" ? 0 : 10000;
                const dist = Math.sqrt((pos.x - node.x) * (pos.x - node.x) + (pos.y - node.y) * (pos.y - node.y));
                if(dist * this.scale < 20)
                    list_nodes.push([dist * this.scale + addi_dist, node]);
            }
            if(list_nodes.length > 0){
                list_nodes = list_nodes.sort((a, b)=>{return a[0] - b[0];}).map((x)=>{return x[1];});
                this.app.scroll_to(list_nodes[0].raw.idd, "instant", "center");
            }else{
                this.center_on(pos.x, pos.y);
            }
            this.refresh();
        });
        this.canvas.addEventListener("pointercancel", (e)=>{
            pointer.down = false;
        });

        // Scroll redraw, coalesced to one refresh per animation frame.
        let refresh_scheduled = false;
        window.addEventListener("scroll", (e)=>{
            if(!this.app.viewer_ui.bird_eye_view.show) return;
            if(refresh_scheduled) return;
            refresh_scheduled = true;
            requestAnimationFrame(()=>{
                refresh_scheduled = false;
                if(this.app.viewer_ui.bird_eye_view.show) this.refresh();
            });
        }, {passive: true});

        /**
         * Ctrl/Cmd + wheel anywhere in the window: zoom the graph around the
         * cursor position (finer step on MacOS trackpads). Uses the standard
         * "wheel" event (the legacy "mousewheel" never fires on Firefox) and
         * normalizes line-based deltas to approximate pixels.
         * @param {WheelEvent} e - The wheel event.
         */
        window.addEventListener("wheel", (e)=>{
            if(!(e.metaKey || e.ctrlKey)){
                return;
            }
            e.preventDefault();
            e.stopPropagation();

            const delta_y = e.deltaMode == 1 ? e.deltaY * 33 : e.deltaY;
            const scale_factory = getOS() == "MacOS" ? 0.005 : 0.001;
            this.app.zoom(-scale_factory * delta_y, e.x, e.y);
        }, {passive:false});
    }
};
