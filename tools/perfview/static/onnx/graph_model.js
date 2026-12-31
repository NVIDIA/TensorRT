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

// In-memory ONNX graph model: producer/consumer maps, QDQ fusing, topsort.
/**
 * In-memory model of an ONNX graph. Builds tensor producer/consumer maps,
 * fuses Q->DQ node pairs into single "QDQ" nodes (and applies op-type
 * aliases), and topologically sorts the nodes.
 */
export class Graph{
    /**
     * Build the graph model: stores the lookup maps, computes
     * producers/consumers, fuses QDQ pairs and topsorts the nodes.
     * @param {Array<Object>} nodes - Node wrappers ({type, raw: {idd, optype, input, output, ...}}).
     * @param {Object} initializer_map - Map of tensor name -> initializer (constant) info.
     * @param {Object} inputs_name_map - Map of graph input tensor names.
     * @param {Object} outputs_name_map - Map of graph output tensor names.
     */
    constructor(nodes, initializer_map, inputs_name_map, outputs_name_map){
        this.nodes_alias = {
            "QuantizeLinear": "Q",
            "DequantizeLinear": "DQ",
            // "BatchNormalization": "BN",
        };
        this.initializer_map = initializer_map;
        this.inputs_name_map = inputs_name_map;
        this.outputs_name_map = outputs_name_map;
        this.nodes           = nodes;
        this.build_consumer_producer(nodes);
        this.fuse_qdq();
        this.topsort();
    }

    /**
     * Replace QuantizeLinear->DequantizeLinear pairs that share the same
     * scale/zero-point inputs with a single fused "QDQ" node, and rename
     * remaining aliased op types (QuantizeLinear -> "Q", DequantizeLinear ->
     * "DQ"). Rebuilds this.nodes and the producer/consumer maps.
     */
    fuse_qdq(){
        const removed_nodes = new Set();
        const new_nodes = [];
        for(let i = 0; i < this.nodes.length; ++i){
            const node = this.nodes[i];
            if(node.raw.optype == "QuantizeLinear"){
                const next = this.consumer_list(node.raw.output[0]);
                if(next.length == 1 && next[0].raw.optype == "DequantizeLinear"){
                    if(node.raw.input[1] == next[0].raw.input[1] && node.raw.input[2] == next[0].raw.input[2]){
                        removed_nodes.add(next[0].raw.idd);
                        removed_nodes.add(node.raw.idd);
                        const new_node = Object.assign({}, node);
                        new_node.raw = Object.assign({}, node.raw);
                        new_node.raw.optype = "QDQ";
                        new_node.raw.input = [...node.raw.input];
                        new_node.raw.output = [...next[0].raw.output];
                        new_nodes.push(new_node);
                    }
                }
            }
        }

        for(let i = 0; i < this.nodes.length; ++i){
            const node = this.nodes[i];
            // Nodes already consumed by the Q/DQ fusion above must not also
            // be re-emitted as alias copies of the fused pair.
            if(removed_nodes.has(node.raw.idd)) continue;
            if(this.nodes_alias[node.raw.optype] != null){
                const new_node = Object.assign({}, node);
                new_node.raw = Object.assign({}, node.raw);
                new_node.raw.optype = this.nodes_alias[node.raw.optype];
                new_node.raw.input = [...node.raw.input];
                new_node.raw.output = [...node.raw.output];
                new_nodes.push(new_node);
                removed_nodes.add(node.raw.idd);
            }
        }

        const kept_nodes = [];
        for(const node of this.nodes){
            if(removed_nodes.has(node.raw.idd)) continue;
            kept_nodes.push(node);
        }

        for(const node of new_nodes){
            kept_nodes.push(node);
        }
        this.nodes = kept_nodes;
        this.build_consumer_producer(kept_nodes);
    }

    /**
     * Compute this.producers / this.consumers (tensor name -> array of nodes)
     * and this.inputs / this.outputs (Sets of graph boundary tensor names)
     * from the given node list. Initializer (constant) tensors are skipped.
     * @param {Array<Object>} nodes - Node wrappers to scan.
     */
    build_consumer_producer(nodes){
        // Plain maps: tensor names are often numeric strings, and writing
        // producers["482"] on an Array allocates a huge sparse array.
        let producers = Object.create(null);
        let consumers = Object.create(null);
        for(const node of nodes){
            if(node.type != "operation") continue;
            for(const inp of node.raw.input){
                if(inp == null || inp == "" || this.initializer_map[inp] != null)
                    continue
                if(consumers[inp] == null)
                    consumers[inp] = [];
                consumers[inp].push(node);
            }
            for(const out of node.raw.output){
                // An omitted optional output ("") is a position, not a tensor.
                if(out == null || out == "")
                    continue;
                if(producers[out] == null)
                    producers[out] = [];
                producers[out].push(node);
            }
        }

        const inputs  = new Set();
        const outputs = new Set();
        for(const node of nodes){
            for(const inp of node.raw.input){
                if(inp == null || inp == "" || this.initializer_map[inp] != null)
                    continue

                if(producers[inp] == null || this.inputs_name_map[inp] != null)
                    inputs.add(inp);
            }
            for(const out of node.raw.output){
                if(out == null || out == "")
                    continue;
                if(consumers[out] == null || this.outputs_name_map[out] != null)
                    outputs.add(out);
            }
        }

        this.inputs    = inputs;
        this.outputs   = outputs;
        this.producers = producers;
        this.consumers = consumers;
    }

    /**
     * Topologically order this.nodes so every node appears after the
     * producers of its inputs, using an iterative post-order DFS from the
     * graph outputs. Replaces this.nodes with the ordered list; nodes not
     * reachable from any output are dropped.
     */
    topsort(){
        const ready_mapping = new Set();
        const nodes_ordered = [];
        const nodes_emitted = new Set();
        // Iterative post-order DFS with the same emit order as the previous
        // recursive version (which overflowed the stack on deep graphs).
        const require_ready = (tensor)=>{
            const stack = [[tensor, 0, null]];
            while(stack.length > 0){
                const frame = stack[stack.length - 1];
                if(frame[1] == 0){
                    frame[1] = 1;
                    const t = frame[0];
                    if(ready_mapping.has(t)){ stack.pop(); continue; }
                    if(this.is_constant(t)){ ready_mapping.add(t); stack.pop(); continue; }
                    const producer = this.producer(t);
                    if(producer == null){ ready_mapping.add(t); stack.pop(); continue; }
                    frame[2] = producer;
                    for(let i = producer.raw.input.length - 1; i >= 0; --i)
                        stack.push([producer.raw.input[i], 0, null]);
                }else{
                    const producer = frame[2];
                    stack.pop();
                    for(const out of producer.raw.output)
                        ready_mapping.add(out);
                    if(!nodes_emitted.has(producer)){
                        nodes_emitted.add(producer);
                        nodes_ordered.push(producer);
                    }
                }
            }
        };

        for(const out of this.outputs)
            require_ready(out);
        
        this.nodes = nodes_ordered;
    }

    /**
     * Look up the initializer (constant) entry for a tensor.
     * @param {string} tensor_name - Tensor name to look up.
     * @returns {?Object} Initializer info, or undefined if the tensor is not a constant.
     */
    get_constant(tensor_name){
        return this.initializer_map[tensor_name];
    }

    /**
     * Test whether a tensor is a constant. Empty/absent names count as constant.
     * @param {?string} tensor_name - Tensor name (may be null or "").
     * @returns {boolean} True if the tensor is an initializer or empty.
     */
    is_constant(tensor_name){
        if(tensor_name == null || tensor_name == "") return true;
        return this.initializer_map[tensor_name] != null ? true : false;
    }

    /**
     * Get the node that produces a tensor.
     * @param {string} tensor_name - Tensor name.
     * @returns {?Object} The (first) producer node wrapper, or null if none.
     */
    producer(tensor_name){
        if(this.producers[tensor_name] == null) return null;
        return this.producers[tensor_name][0];
    }

    /**
     * Get all nodes that consume a tensor as input.
     * @param {string} tensor_name - Tensor name.
     * @returns {Array<Object>} Consumer node wrappers (empty array if none).
     */
    consumer_list(tensor_name){
        if(this.consumers[tensor_name] == null) return [];
        return this.consumers[tensor_name];
    }
};

