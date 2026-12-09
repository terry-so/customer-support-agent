---
name: implement-small-change
description: Implement a requested behavior in a small, readable change through an existing project entry point.
---

Use the requested next step or outcome to define an observable input and expected result. Inspect the existing entry point and the closest implementation. Implement the change through that entry point, reusing existing logic and adding only the code needed to deliver the requested behavior.

Use descriptive names, explicit inputs, and straightforward control flow. Add a helper when it makes the flow easier to follow. Add dependencies, options, or configuration only when the requested behavior requires them. Keep unrelated cleanup and speculative features out of the change.

Verify the behavior through the existing caller and preserve what current callers rely on. Report what you implemented, how you verified it, and any decision the user needs to maintain the change.

Example requests:
- Include page labels in retrieved context.
- Add a dataset filter to the analytics tool and verify it through its public function.
