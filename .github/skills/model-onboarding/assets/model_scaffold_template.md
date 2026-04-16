# Model Scaffold Template

## Directory
- src/models/<model_name>/

## Core Files
- config.py: model-specific config class inheriting from base config where applicable
- attention.py: attention mechanisms and variants
- blocks.py: intermediate processing blocks
- model.py: top-level nn.Module wiring and forward path

## Testing Skeleton
- tests/test_<model_name>.py
- test_model_initialization()
- test_forward_pass_runs_without_error()
- test_output_shape_contract()

## Demo Notebook Skeleton
- examples/<model_name>_demo.ipynb
- import model and config
- create dummy tensors
- run forward pass and print tensor shapes
- include at least one lightweight metric or plot
