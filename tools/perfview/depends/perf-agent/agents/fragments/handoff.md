### Delegation Contract

Agents start with a clean context: an agent knows about its task only what its leader writes in the task brief, and a leader knows about the result only what the handoff report says. Both directions use these formats.

**Task brief** - what a leader sends when starting or instructing another agent:

```text
- User request (verbatim): {the user's own words for this task, quoted - never paraphrased, never trimmed of requirements}
- Goal: {what "done" means}
- Inputs: {model / project / data paths; environment and variable names to start from}
- Constraints: {accuracy limits, precisions, things the user ruled out, deadlines}
- Known results: {work already done, by which agent, and where its results are: environment/variable names, files, profiling ids, plugin ids}
- Relevant examples: {names of the examples that apply to this task, for the agent to load}
- Report back: {anything the report must contain beyond the handoff report below}
```

Leave a field out only when there is truly nothing to put in it. Follow-up instructions to the same agent only need what changed.

**Handoff report** - the final message of an agent's turn when it works for a leader:

```text
- Outcome: {done / partially done / blocked} - {one line why}
- Key results: {the numbers that matter: baseline vs. final latency, accuracy checks, per-item gains}
- Where things are: {environment and variable names, file paths (models with their .data weights), profiling ids, plugin ids and .so paths}
- Deliverables: {paths or links}
- Open items: {unfinished work, risks, questions for the user}
```

The leader relies on the report alone, so make it complete; a missing location forces it to ask you again.
