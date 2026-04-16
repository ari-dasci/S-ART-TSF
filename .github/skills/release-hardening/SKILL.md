---
name: release-hardening
description: "Harden Transformer contributions before merge by validating tests, shape contracts, docs coherence, and memory-risk hotspots. Use as a final quality gate."
argument-hint: "Model name and changed files"
---
# Release Hardening Skill

## When To Use
- You are preparing a model contribution for merge.
- You need a repeatable quality gate before PR approval.

## Procedure
1. Run targeted test validation and inspect failures.
2. Verify shape contracts in model forward paths and tests.
3. Check notebook and README consistency against actual API.
4. Identify memory pressure risks and suggest low-risk mitigations.

## Resources
- [Release Checklist](./assets/release_checklist.md)
