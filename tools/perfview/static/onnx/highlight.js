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

// Python syntax highlighting for markdown code blocks (marked renderer hook).
/**
 * Tokenize Python source code and wrap strings, comments, decorators, numbers,
 * keywords and builtins in HTML spans (hlpy-* classes) for syntax highlighting.
 * All text is HTML-escaped.
 * @param {string} code - Raw (unescaped) Python source code.
 * @returns {string} HTML string with highlighted tokens.
 */
function highlightPython(code) {
    const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    const keywords = new Set([
        'False','None','True','and','as','assert','async','await','break','class',
        'continue','def','del','elif','else','except','finally','for','from','global',
        'if','import','in','is','lambda','nonlocal','not','or','pass','raise',
        'return','try','while','with','yield','self', 'fp16', 'fp32', 'fp64', 'i8', 'u8', 'i32', 'i64', 'fp8'
    ]);
    const builtins = new Set([
        'print','len','range','int','str','float','list','dict','set','tuple','type',
        'isinstance','issubclass','hasattr','getattr','setattr','delattr','open','super',
        'enumerate','zip','map','filter','sorted','reversed','any','all','min','max',
        'sum','abs','round','input','format','repr','id','hex','oct','bin','chr','ord',
        'iter','next','property','staticmethod','classmethod','object','bool','bytes',
        'bytearray','memoryview','complex','frozenset','hash','callable','dir','vars',
        'globals','locals','exec','eval','compile','ValueError','TypeError',
        'KeyError','IndexError','AttributeError','RuntimeError','Exception',
        'StopIteration','NotImplementedError','OSError','IOError','FileNotFoundError', 'Tensor',
        'config_onnx', 'Input', 'Output', 'Reshape', 'QDQ', 'Q', 'DQ', 'Conv', 'BatchNormalization', 'Sigmoid', 'Mul',
        'Matmul', "Softmax", "TRT_FP8QuantizeLinear", "TRT_FP8DequantizeLinear"
    ]);
    const tokenRe = /(?:[brufBRUF]{1,2})?"""[\s\S]*?"""|(?:[brufBRUF]{1,2})?'''[\s\S]*?'''|(?:[brufBRUF]{1,2})?"(?:[^"\\\n]|\\.)*"|(?:[brufBRUF]{1,2})?'(?:[^'\\\n]|\\.)*'|#.*|@\w+|\b[a-zA-Z_]\w*\b|\d+\.?\d*(?:e[+-]?\d+)?j?/g;
    let result = '', lastIndex = 0, match;
    while ((match = tokenRe.exec(code)) !== null) {
        if (match.index > lastIndex) result += esc(code.slice(lastIndex, match.index));
        const tok = match[0];
        if (/^(?:[brufBRUF]{0,2})["']/.test(tok))       result += '<span class="hlpy-s">' + esc(tok) + '</span>';
        else if (tok[0] === '#')                          result += '<span class="hlpy-c">' + esc(tok) + '</span>';
        else if (tok[0] === '@')                          result += '<span class="hlpy-d">' + esc(tok) + '</span>';
        else if (/^\d/.test(tok))                         result += '<span class="hlpy-n">' + esc(tok) + '</span>';
        else if (keywords.has(tok))                       result += '<span class="hlpy-k">' + esc(tok) + '</span>';
        else if (builtins.has(tok))                       result += '<span class="hlpy-b">' + esc(tok) + '</span>';
        else                                              result += esc(tok);
        lastIndex = tokenRe.lastIndex;
    }
    if (lastIndex < code.length) result += esc(code.slice(lastIndex));
    return result;
}

marked.use({
    tokenizer: {
        /**
         * Strikethrough tokenizer accepting ONLY double tildes: GFM's single
         * tilde form turns range marks like "0.2~0.5 ... 12~42" into
         * accidental deletions.
         * @param {string} src - Remaining markdown source at the cursor.
         * @returns {Object|undefined} A del token for ~~text~~, else undefined.
         */
        del(src) {
            const match = /^~~(?=\S)([\s\S]*?\S)~~/.exec(src);
            if (match) {
                return { type: 'del', raw: match[0], text: match[1],
                         tokens: this.lexer.inlineTokens(match[1]) };
            }
            return undefined;
        }
    },
    renderer: {
        /**
         * Custom marked code-block renderer: highlights Python-family blocks
         * with highlightPython, otherwise emits HTML-escaped plain code.
         * @param {Object} token - Marked code token with `text` (code body) and `lang` (language tag).
         * @returns {string} HTML <pre><code> block.
         */
        code({ text, lang }) {
            if (lang === 'python' || lang === 'py' || lang === 'python-dsl') {
                return '<pre><code class="language-' + lang + '">' + highlightPython(text) + '</code></pre>\n';
            }
            const escaped = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
            // Keep the language class: downstream features select on it
            // (e.g. the chat agent turns code.language-chart into a chart).
            const safe_lang = typeof lang === 'string' ? lang.replace(/[^\w-]/g, '') : '';
            const class_attr = safe_lang !== '' ? ' class="language-' + safe_lang + '"' : '';
            return '<pre><code' + class_attr + '>' + escaped + '</code></pre>\n';
        }
    }
});

export { highlightPython };
