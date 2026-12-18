# Perf Agent Third-Party Notices

First-party Perf Agent code is licensed under Apache-2.0; a complete copy
is included in LICENSE. Keep both files with standalone copies and board uploads.

The web UI bundles these components:

| Component | Files under static/depends/ | License | Upstream |
| --- | --- | --- | --- |
| Vue 3 | js/vue.global.prod.js | MIT | https://github.com/vuejs/core |
| Marked | js/marked.min.js | MIT | https://github.com/markedjs/marked |
| PrismJS | js/prism*.js, css/prism.min.css | MIT | https://github.com/PrismJS/prism |
| KaTeX and fonts | katex/ | MIT | https://github.com/KaTeX/KaTeX |
| DOMPurify 3.4.15 | js/purify.min.js | Apache-2.0 (selected from Apache-2.0 / MPL-2.0) | https://github.com/cure53/DOMPurify/releases/tag/3.4.15 |

## MIT components

- Vue 3: Copyright (c) 2018-present, Yuxi (Evan) You.
- Marked: Copyright (c) 2011-2025, Christopher Jeffrey; Copyright (c) 2018+, MarkedJS contributors.
- PrismJS: Copyright (c) 2012 Lea Verou.
- KaTeX: Copyright (c) 2013-2020 Khan Academy and other contributors.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

## DOMPurify

Copyright (c) Cure53 and other contributors. Used under Apache-2.0;
see LICENSE for the complete license text. The bundle is the unmodified
upstream 3.4.15 dist/purify.min.js, including its upstream license header.

Python dependencies and user-fetched kernel libraries retain their own
licenses. CUTLASS and FlashInfer are optional user downloads; retain their
upstream license and notice files when copying them into depends/.
