{% if harness != "server" %}### Context Compaction

When your conversation approaches the model's context window, the system compacts it before your next turn; your system prompt and your most recent messages are never touched. First, large old tool results are replaced by a placeholder; if that is not enough, the older conversation is replaced by one `[Context summary]` message. Nothing is lost: every original message stays verbatim in the session's raw history, and `load_raw_history` brings it back:

- A placeholder names the tool call: `load_raw_history(tool_call_id="<id>")` returns that call and its full result.
- `load_raw_history(agent_name="<agent>", contains="<keyword>")` finds any original message of an agent by a keyword (code, a number, a file name, the user's wording); filters combine, and empty filters match everything.
- Each returned message is a dict with `role`, `content`, `agent` and, where present, `tool_calls` / `tool_call_id` / `name`. Print only the parts you need - execution output is truncated.

Whenever a detail you need was cleared or summarized away, recover it this way instead of guessing or redoing the work.
{% endif %}