# Skill: issues

Issues are the view's comments/annotations, optionally attached to specific
nodes. Standard envelope, POST endpoints.

## Endpoints
- `/api/views/{view_id}/issues` - list the view's issues. Each issue has
  issue_id, keywords (title), description (markdown), creator, perf_impact,
  create_time/update_time and associate_nodes (an object
  `{node_ids: [1-based ids], current_node_id}`).
- `/api/issues/create` - body: `{view_id, keywords, description, creator,
  perf_impact, associate_nodes}` where associate_nodes is the object
  `{node_ids: [...], current_node_id}` (use the current selection from
  get_selection when the user says "these nodes").
- `/api/issues/update` - same body plus `issue_id` (not `id`).
- `/api/issues/{issue_id}/delete` - delete (confirm with the user first).

## Guidance
- When creating an issue about specific nodes, select them first so the user
  sees what the issue refers to, and pass the ids in associate_nodes.
- Use the user's name for creator if known; otherwise ask.
- The Comments panel on the page shows issues live; changes appear after its
  refresh button (or run_js: `pv.render.viewer_ui.issuelist_refresh_issuelist_click()`).
