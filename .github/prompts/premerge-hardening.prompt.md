---
name: "Pre-Merge Hardening"
description: "Run a pre-merge hardening pass for a Transformer model contribution, focusing on tests, shape contracts, docs alignment, and integration consistency."
argument-hint: "Model name and changed files"
agent: "Experiment Optimizer"
---
Run a pre-merge hardening pass for the provided model changes.

Checklist:
1. Validate shape contracts and forward behavior.
2. Ensure tests cover initialization, forward pass, and shape expectations.
3. Verify README and notebook consistency with the implementation.
4. Check for memory risk hotspots and suggest low-risk mitigations.

Output:
- Blocking issues
- Nice-to-have improvements
- Final readiness summary
