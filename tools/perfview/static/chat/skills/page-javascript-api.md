# Skill: page-javascript-api

Extended reference for run_js. Your code runs as an async function body in
the page; `return` a JSON-serializable value (it becomes the tool result).
The stable helper API is the global `pv`:

## pv quick API (also in the system prompt)
Every pv.* function is SYNCHRONOUS (returns the value directly) except the
ones documented as (async) - never call .then() on the synchronous ones.

- pv.graph_summary() / pv.find_nodes(query, limit) / pv.node_info(id)
- pv.get_selection() / pv.select(ids, clear) / pv.clear_selection()
- pv.scroll_to(id) / pv.open_panel(name) / pv.profile_top(n) / pv.toast(msg)

## Lower-level objects (advanced)
- `pv.render` - the ONNXRender instance:
  - `pv.render.nodes` - all rendered nodes; each has `.raw` (idd, name,
    optype, domain, attrs, input, output, profiles, profiles_compared),
    `.x/.y/.width/.height` and `.element` (SVG group).
  - `pv.render.node_mapping[idd]` - node lookup by id.
  - `pv.render.select_nodes_list({clear, current_node_id}, ids_array)` -
    low-level selection taking an ARRAY (prefer pv.select). Never call the
    spread form `select_nodes(opts, ...ids)` with a large list - spreading
    tens of thousands of arguments overflows the call stack.
  - `pv.render.scroll_to(idd, "smooth", "center")`.
  - `pv.render.automatic_complete_select_nodes()` - "F" (close the subgraph).
  - `pv.render.automatic_connect_nodes_to_model_input()` - "G".
  - `pv.render.show_subgraph_preview()` - "U" (open the Subgraph Editor).
  - `pv.open_subgraph_editor(tab, view)` - open the editor AND switch its
    code tab / right-side view tab (async; returns {tab, view, files}).
  - `pv.render.get_subgraph_codelines_python()` - python code lines that
    rebuild the selected subgraph.
- `pv.ui` - the Vue view-model (`pv.render.viewer_ui`): every panel's state
  lives here (e.g. `pv.ui.search_plane`, `pv.ui.select_list_dlg`,
  `pv.ui.compare_view_plane`). Panels open by setting `.show = true`.
- `pv.ui.query(url, body, pre, post, final)` - the page's enveloped XHR
  helper (POST JSON) if you need an API call with UI error handling.

## Rules
- Keep snippets small and return aggregated data instead of huge arrays.
- Do not redefine globals or attach timers/intervals.
- Selection ids are 1-based `raw.idd` values, the same ids the REST API uses.
- Ids come ONLY from `raw.idd` (or the `id` field of pv results). Never
  guess an id from a node/profile name or a position - resolve names via
  `pv.find_nodes(name)` or `pv.render.node_name_lookup_table[name].raw.idd`.
- The user watches the page: visible actions (select, scroll, open panels)
  are good feedback; destructive DOM edits are not allowed.
