---
description: "Use when creating or editing example notebooks under examples for model demos. Covers GPU-safe execution, dummy data setup, forward-pass validation, and concise educational structure."
name: "Notebook Demo Standards"
applyTo: "examples/**/*.ipynb"
---
# Notebook Demo Standards

## Minimum Notebook Flow
1. Import the model and config.
2. Select device dynamically using CUDA availability.
3. Create dummy tensors matching expected input signatures.
4. Run a forward pass and display resulting shapes.
5. Add one lightweight metric or visualization where relevant.

## Practical Constraints
- Keep notebook runtime short for quick validation.
- Avoid heavy training loops unless explicitly requested.
- Use comments to explain only non-obvious steps.

## Consistency
- Follow naming style used by existing quickstart notebooks.
- Keep examples aligned with current model API and configuration fields.
