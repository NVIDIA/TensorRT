## Examples

Each example below records how an optimization problem was solved before. Its `description` only says when the example applies; the method, the measured settings and gains, the pitfalls and the combinations that worked better are in its full content, so a description alone is not enough to apply it.

- Match the current problem against every description: hot kernel names, subgraph patterns, op types, precisions and layouts.
- Before you plan or implement the work, load the full content of the examples whose description matches it with `LoadExampleContent(name)` - one example often extends or combines others, and it names them.
- Descriptions are often brief, so they may not show everything an example covers: load an example whenever you think it might help, not only when its description clearly matches.
- When an optimization or a profiling result brings up something new (new hot kernels, a regression, an accuracy gap), check the descriptions again and load the examples that now match.
- Start from what a loaded example measured and found, then look for improvements beyond it. Name the examples you applied in your report.
