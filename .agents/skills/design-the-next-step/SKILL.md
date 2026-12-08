---
name: design-the-next-step
description: Help the learner plan one implementable behavior with a clear interface and acceptance check.
---

Read the nearest existing caller and identify the smallest useful outcome in the current milestone. Write a concrete input, expected output, and one boundary case. Sketch the interface that fits the caller, such as a function signature, CLI argument, or graph state update. Describe the few operations it needs and where the implementation belongs. Compare alternatives only when their trade-off matters here.

Leave the user one coding exercise, one useful hint, and a way to check their attempt. Keep project files unchanged for a design-only request.

Example requests:
- Help me design how a graph node returns a result to the supervisor.
- Help me design a deterministic score comparison.
