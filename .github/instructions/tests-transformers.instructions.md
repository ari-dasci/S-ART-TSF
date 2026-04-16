---
description: "Use when creating or updating tests for Transformer models in tests/test_*.py. Covers init checks, forward execution, strict shape assertions, and regression-safe testing patterns."
name: "Transformer Testing Standards"
applyTo: "tests/test_*.py"
---
# Transformer Testing Standards

## Required Coverage
- Test model initialization with representative config values.
- Test at least one successful forward pass.
- Assert exact output tensor shapes expected by the task.

## Test Design
- Prefer small deterministic tensor sizes for fast execution.
- Keep tests focused on one behavior per test function.
- Cover edge-safe cases that often fail silently, such as sequence length changes or channel dimension mismatches.

## Reliability
- Avoid flaky randomness where possible.
- Ensure failures produce clear assertion messages.
- Keep runtime practical so targeted test files can run quickly during development.
