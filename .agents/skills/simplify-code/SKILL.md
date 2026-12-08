---
name: simplify-code
description: Refactor existing project code for readability while preserving observable behavior.
---

Find callers across the repository, including other modules, scripts, tests, and notebooks where relevant. Capture a representative input and output before editing. Identify the specific reading obstacle, such as nested branches or a helper that hides one straightforward operation. Prefer clear local names and ordinary Python control flow. Keep abstractions that own meaningful behavior.

Make the smallest readability improvement and repeat the example or existing tests. Preserve return types, ordering, metadata and error behavior where callers rely on them. Flag discovered behavior changes for separate consideration.

Example requests:
- Simplify a source module while preserving the interface used by its callers.
- Simplify the supervisor routing function.
