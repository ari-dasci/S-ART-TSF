---
description: "Use when implementing or refactoring Transformer models, layers, configs, or interfaces in src/models, src/interfaces, and src/config. Includes architecture layout, memory efficiency, and shape-safe forward contracts."
name: "Transformer Model Implementation"
applyTo:
  - "src/models/**/*.py"
  - "src/interfaces/**/*.py"
  - "src/config/**/*.py"
---
# Transformer Model Implementation

## File And Module Structure
- Keep each model inside src/models/<model_name>/.
- Split logic into focused modules such as config.py, attention.py, blocks.py, and model.py.
- Keep model-specific configuration local to the model directory.

## PyTorch Requirements
- Prefer torch.nn.functional.scaled_dot_product_attention for standard attention.
- Keep all tensor operations device agnostic.
- Avoid hardcoded CUDA device assignments.
- Add optional mixed precision or gradient checkpointing when memory pressure is likely.

## API And Type Safety
- Preserve stable constructor and forward signatures unless task requires a change.
- Use explicit tensor type hints where possible.
- Validate assumptions on tensor rank and shape near entry points.

## Reuse First
- Reuse utilities from src/data/ and src/utils/ before creating new helpers.
- Do not duplicate masking, metrics, scaling, or time-feature logic.

## Delivery Checklist
- Model implementation compiles and forwards with expected shapes.
- New config fields have safe defaults.
- Public behavior is documented in code comments only where non-obvious.
