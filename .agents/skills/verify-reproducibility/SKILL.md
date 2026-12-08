---
name: verify-reproducibility
description: Check whether another developer can reproduce a documented project result from a clean starting point.
---

Select one documented outcome and record the revision, working directory, interpreter, dependency instructions, required inputs and model settings. Inspect startup code for downloads, tracing, and API calls before execution. Use a fresh isolated environment or checkout where feasible and preserve the working environment.

Follow the documented steps as written through the relevant command, script, test suite, evaluation runner, or notebook. Record the first missing prerequisite or divergent output. Distinguish steps actually run from inspection. If fixes are requested, correct the smallest setup gap and rerun the failed step. Reference credentials by variable name only.

Example requests:
- Can a reviewer run the documented demo from a fresh clone?
- Check whether the evaluation instructions work from a fresh environment.
