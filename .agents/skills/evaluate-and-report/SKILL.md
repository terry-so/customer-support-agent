---
name: evaluate-and-report
description: Evaluate retrieval, analytics, or agent behavior against verified cases and report measured results.
---

Define the question, unit of evaluation, success rule, and denominator before running cases. Use the relevant project interface, such as a function, test suite, evaluation script, or graph, and record which one was exercised. Verify expected results independently using policy passages or matching order records. For RAG score retrieval and answer grounding separately. For analytics use justified numerical tolerances. For agents specify required, allowed, and prohibited actions while allowing valid alternative orders.

For comparisons hold cases, tools, data, and model settings constant where possible. Record versions, unavailable cases, errors, latency and usage when available. Report counts with denominators and concrete failures. Label manual judgments and unrun checks. Keep tuning cases separate from held-out cases when making generalization claims.

Example requests:
- Run the evaluation script and explain which verified cases failed.
- Compare routing and answer accuracy across the two architectures.
