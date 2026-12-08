---
name: debug-and-fix
description: Diagnose a reported failure or wrong output and make a targeted repair.
---

Capture the failing input, expected behavior, and actual output. Reproduce the smallest failing step from the affected command, module, test, graph, or notebook. For import and path failures, check the interpreter, working directory, and underlying exception where the failure occurs. For wrong answers inspect intermediate values until the first divergence, such as a missing page label or an empty filter result.

Change the component responsible and repeat the original check. Report the cause, the fix, and how the user can reproduce the verification. Add a regression test if the failure would otherwise be easy to reintroduce.

Example requests:
- Diagnose why the CLI cannot find the input file from the repository root.
- Find why this aggregation returns zero rows.
