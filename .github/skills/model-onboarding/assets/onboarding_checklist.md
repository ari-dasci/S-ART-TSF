# Onboarding Checklist

## Inputs
- Model name
- Paper URL
- Reference repository URL
- Forecasting task and horizon details
- Expected input/output shape contract

## Repository Mapping
- src/models/<model_name>/config.py
- src/models/<model_name>/attention.py
- src/models/<model_name>/blocks.py
- src/models/<model_name>/model.py
- tests/test_<model_name>.py
- examples/<model_name>_demo.ipynb
- README.md updates

## Technical Constraints
- Native PyTorch APIs preferred
- Device-agnostic tensor handling
- Memory-aware options for 8GB VRAM GPUs
- Reuse src/data and src/utils helpers first

## Definition Of Ready
- Scope and interfaces are clear
- File map agreed
- Test and demo plan drafted
