---
name: "Review Model Changes"
description: "Review Transformer model changes for bugs, regressions, and missing tests."
argument-hint: "Changed files, branch, or PR scope"
agent: "Transformer Code Reviewer"
---
Perform a strict technical review of the specified model changes.

Review objectives:
- Identify correctness bugs and shape mismatches.
- Detect potential regressions.
- Evaluate PyTorch API usage and memory safety.
- Verify that tests are sufficient and meaningful.

Output expectations:
- Findings ordered by severity.
- Concrete fixes for each finding.
- Residual risks if no blocking findings exist.
