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

// Desktop-style focus/z-order management for the viewer's floating panels.

/** CSS class marking the focused (top-most) floating panel. */
const FOCUSED_CLASS = "plane-focused";

/**
 * Focus and z-order manager for the viewer's floating panels, mimicking
 * desktop window-manager semantics: panels stack in the order they were
 * opened or last focused, clicking anywhere on a panel raises it to the
 * front, and Escape closes the top-most (focused) panel first.
 *
 * The stack holds panel names ordered bottom to top; the last entry is the
 * focused panel. z-indexes are reassigned from base_z upwards on every
 * stack change, and the top panel is tagged with the plane-focused class.
 */
export class WindowManager{
    /**
     * Create an empty manager.
     * @param {number} base_z - z-index assigned to the bottom-most open panel;
     *     panels above it get base_z+1, base_z+2, ... (kept well below the
     *     Element-UI dialog range which starts around 2000).
     */
    constructor(base_z = 200){
        this.base_z = base_z;
        this.windows = {};
        this.stack = [];
    }

    /**
     * Register a floating panel and start raising it on pointerdown.
     * @param {string} name - Unique panel name.
     * @param {Object} spec - Panel bindings.
     * @param {HTMLElement} spec.element - The panel's root DOM element.
     * @param {Function} spec.is_open - Returns whether the panel currently
     *     counts as an open window (visible and not docked).
     * @param {Function} spec.close - Closes (or docks) the panel; used when
     *     Escape targets this panel.
     */
    register(name, spec){
        this.windows[name] = spec;
        // Capture phase so a click anywhere inside (header drags, table rows,
        // inputs) focuses the panel before the widget handles the event.
        spec.element.addEventListener("pointerdown", ()=>{this.focus(name);}, true);
    }

    /**
     * Notification that a panel just became open: it takes the focus.
     * @param {string} name - The panel that opened.
     */
    opened(name){
        this.focus(name);
    }

    /**
     * Notification that a panel closed (or docked): drop it from the stack;
     * focus falls back to the panel below it.
     * @param {string} name - The panel that closed.
     */
    closed(name){
        const index = this.stack.indexOf(name);
        if(index >= 0)
            this.stack.splice(index, 1);
        this.apply_order();
    }

    /**
     * Raise an open panel to the top of the stack and give it the focus
     * styling. Ignored for unregistered or currently-closed panels.
     * @param {string} name - The panel to raise.
     */
    focus(name){
        const spec = this.windows[name];
        if(spec == null || !spec.is_open())
            return;
        const index = this.stack.indexOf(name);
        if(index >= 0)
            this.stack.splice(index, 1);
        this.stack.push(name);
        this.apply_order();
    }

    /**
     * Name of the focused (top-most) open panel.
     * @returns {string|null} The top panel name, or null when none is open.
     */
    top(){
        return this.stack.length > 0 ? this.stack[this.stack.length - 1] : null;
    }

    /**
     * Close the focused panel (the way Escape works in a desktop window
     * manager: most recently used window goes first).
     * @returns {boolean} True when a panel was closed, false when none was open.
     */
    close_top(){
        const name = this.top();
        if(name == null)
            return false;
        this.windows[name].close();
        return true;
    }

    /**
     * Reassign z-indexes bottom-up along the stack and move the focused
     * styling to the top panel.
     */
    apply_order(){
        this.stack.forEach((name, index)=>{
            const spec = this.windows[name];
            spec.element.style.zIndex = this.base_z + index;
            spec.element.classList.toggle(FOCUSED_CLASS, index == this.stack.length - 1);
        });
        for(const name in this.windows){
            if(!this.stack.includes(name))
                this.windows[name].element.classList.remove(FOCUSED_CLASS);
        }
    }
}
