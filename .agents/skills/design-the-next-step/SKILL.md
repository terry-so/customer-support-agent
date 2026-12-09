---
name: design-the-next-step
description: Plan one implementable change with a clear deliverable, actionable steps in plain English, and a way to verify it.
---

Read the nearest existing caller and identify the smallest useful outcome in the current milestone. Write a plan Codex can implement, using plain English and these sections.

- **Deliverable.** Start with one sentence that says what Codex will build and what it will do when finished.
- **Steps.** Give a short numbered list in implementation order. Start each step with a verb and say what to change and where. Name the relevant file or function when known. Include a function signature, CLI argument, or graph state update if it makes the work easier to start, and explain it in plain English.
- **How to check it.** Give a concrete input, the expected result, and one relevant boundary case. Specify how Codex should run or observe the check.

Compare alternatives only when the choice affects this step. Keep project files unchanged for a design-only request.

Example requests:
- Help me design how a graph node returns a result to the supervisor.
- Help me design a deterministic score comparison.
