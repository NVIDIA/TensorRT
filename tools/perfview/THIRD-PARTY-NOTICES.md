# Third-Party Notices

PerfView is released under the Apache License 2.0 (see LICENSE). This file collects
the license notices of the third-party components BUNDLED in this repository
under `static/depends/` and `depends/perf-agent/static/depends/` (python
dependencies are installed from PyPI and keep their own upstream licenses;
`depends/trex` is NVIDIA code under Apache-2.0 headers).

## Components

| Component | Bundled files | License | Project |
|-----------|---------------|---------|---------|
| Vue.js 2 | `static/depends/vue.js` | MIT | https://github.com/vuejs/vue |
| Element UI (incl. element-icons font) | `static/depends/element-ui.js, static/depends/element-ui.css, static/depends/element-icons.woff` | MIT | https://github.com/ElemeFE/element |
| Monaco Editor | `static/depends/monaco/` | MIT | https://github.com/microsoft/monaco-editor |
| KaTeX (incl. fonts) | `static/depends/katex/, depends/perf-agent/static/depends/katex/` | MIT | https://github.com/KaTeX/KaTeX |
| Marked | `static/depends/marked.min.js, depends/perf-agent/static/depends/js/marked.min.js` | MIT | https://github.com/markedjs/marked |
| Dagre layout (Netron's bundled rewrite) | `static/depends/graph.js` | MIT | https://github.com/dagrejs/dagre · https://github.com/lutzroeder/netron |
| Apache ECharts | `static/depends/echarts.min.js` | Apache-2.0 | https://github.com/apache/echarts |
| ONNX operator metadata | `static/onnx-metadata.json, static/metadata.json` | Apache-2.0 (content) via MIT Netron | https://github.com/onnx/onnx · https://github.com/lutzroeder/netron |
| SparkMD5 | `static/depends/spark-md5.js` | MIT | https://github.com/satazor/js-spark-md5 |
| Vue.js 3 | `depends/perf-agent/static/depends/js/vue.global.prod.js` | MIT | https://github.com/vuejs/core |
| PrismJS (incl. python component and theme) | `depends/perf-agent/static/depends/js/prism.min.js, depends/perf-agent/static/depends/js/prism-python.min.js, depends/perf-agent/static/depends/css/prism.min.css` | MIT | https://github.com/PrismJS/prism |
| DOMPurify 3.4.15 (dual Apache-2.0 / MPL-2.0; used under Apache-2.0) | `static/depends/purify.min.js, depends/perf-agent/static/depends/js/purify.min.js` | Apache-2.0 | https://github.com/cure53/DOMPurify/releases/tag/3.4.15 |
| IcoMoon Free icon subset (generated with the IcoMoon app) | `static/icons/` (icomoon.eot/svg/ttf/woff + style.css) | CC BY 4.0 (dual GPL / CC BY 4.0; used under CC BY 4.0) | https://github.com/Keyamoon/IcoMoon-Free |

## MIT License

The following components are used under the MIT license:

- Vue.js 2 — Copyright (c) 2013-present, Yuxi (Evan) You
- Element UI (incl. element-icons font) — Copyright (c) 2016-present ElemeFE
- Monaco Editor — Copyright (c) Microsoft Corporation
- KaTeX (incl. fonts) — Copyright (c) 2013-2020 Khan Academy and other contributors
- Marked — Copyright (c) 2011-2025, Christopher Jeffrey; Copyright (c) 2018+, MarkedJS contributors
- Dagre layout (Netron's bundled rewrite) — Copyright (c) 2012-2014 Chris Pettitt; Copyright (c) Lutz Roeder
- Vue.js 3 — Copyright (c) 2018-present, Yuxi (Evan) You
- PrismJS (incl. python component and theme) — Copyright (c) 2012 Lea Verou

```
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
```

## Apache License 2.0

The following components are used under the Apache License, Version 2.0:

- Apache ECharts — Copyright the Apache Software Foundation
- ONNX operator metadata — Copyright the ONNX contributors / Lutz Roeder
- DOMPurify (dual Apache-2.0 / MPL-2.0; used under Apache-2.0) — Copyright (c) Cure53 and other contributors

```
Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

## Apache ECharts NOTICE

The bundled ECharts 5.6.0 distribution carries this
[upstream NOTICE](https://github.com/apache/echarts/blob/5.6.0/NOTICE):

```
Apache ECharts
Copyright 2017-2024 The Apache Software Foundation

This product includes software developed at
The Apache Software Foundation (https://www.apache.org/).
```

DOMPurify's two bundles are unmodified copies of the upstream 3.4.15
`dist/purify.min.js`. When updating either copy, update both and preserve
the license header. The standalone Perf Agent carries its own
`LICENSE` and `THIRD-PARTY-NOTICES.md`; its upload allowlist includes them.

## CC BY 4.0

The following components are used under the Creative Commons Attribution 4.0
International license (https://creativecommons.org/licenses/by/4.0/):

- IcoMoon Free icon subset — Copyright (c) Keyamoon (Keyamoon.com). A subset
  of the IcoMoon Free icon pack, packaged as a web font with the IcoMoon app
  (https://icomoon.io). IcoMoon Free is dual-licensed under GPL and
  CC BY 4.0; this project uses it under CC BY 4.0.