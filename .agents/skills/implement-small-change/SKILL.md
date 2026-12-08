---
name: implement-small-change
description: Implement a requested behavior in a small, readable change through an existing project entry point.
---

Identify one observable input and expected output. Inspect its caller and the closest existing implementation. Follow the data through plain functions with descriptive names and explicit inputs. Introduce a helper or dependency only for a concrete need.

Start from the relevant repository entry point, such as a module, script, CLI command, graph, or notebook. Make the change where the behavior belongs and verify it through the caller that uses it. Preserve relevant metadata and existing callers. Show the smallest runnable example and explain the decision the user needs to maintain it. If the user wants to attempt the code, give the target, one hint, and a check, then leave implementation to them. Keep every changed line traceable to the requested behavior. Leave unrelated code unchanged.

Example requests:
- Include page labels in retrieved context.
- Add a dataset filter to the analytics tool and verify it through its public function.
