---
name: explain-my-code
description: Teach how an existing implementation works by tracing a concrete input through the repository.
---

Locate the relevant entry point and follow imports and calls across files as needed. Choose a small input to the function, command, test, graph, or notebook being explained. Walk through the relevant calls in execution order, naming the value and shape passed at each important boundary. Show where the user can inspect an intermediate result. Label illustrative values and distinguish observed behavior from intended behavior.

Explain one design choice and one plausible failure in this path. Finish with a prediction question the user can answer by changing the input. Keep an explanation request read-only.

Example requests:
- Trace a CLI request through the modules it calls.
- Show how an order record contributes to a support decision.
