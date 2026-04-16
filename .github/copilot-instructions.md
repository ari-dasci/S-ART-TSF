# Project Guidelines

## Mission
- Implement state-of-the-art Transformer models for time series forecasting based on provided papers and reference repositories.
- Prioritize correctness, reproducibility, and maintainability over speculative optimizations.

## Stack And Runtime
- PyTorch 2.5.1+cu124 is the baseline framework.
- Conda environment is torch_env.
- Target hardware is 2x RTX 3070 Ti (8GB each), so memory-aware implementations are required.

## Architecture Rules
- Put each model under src/models/<model_name>/.
- Split model code by responsibility, typically config.py, attention.py, blocks.py, model.py.
- Keep model-specific config inside the model folder, not in src/config/.
- Reuse existing utilities from src/data/ and src/utils/ before adding new helpers.

## Implementation Rules
- Prefer native modern PyTorch APIs.
- Use torch.nn.functional.scaled_dot_product_attention unless the paper requires a non-standard attention variant.
- Keep code device agnostic. Do not hardcode cuda device ids.
- Add optional mixed precision or gradient checkpointing when model size may exceed available VRAM.
- Use strict type hints for tensors and public interfaces.

## Required Workflow For New Models
1. Analyze paper and reference implementation.
2. Implement model modules in src/models/<model_name>/.
3. Add tests in tests/test_<model_name>.py for init, forward pass, and shape checks.
4. Add usage notebook in examples/<model_name>_demo.ipynb with dummy inputs and a successful forward pass.
5. Update README.md with model entry, paper link, usage snippet, alphabetical ordering, and updated total model count.

## Testing And Validation
- Run targeted tests for touched modules first, then broader tests as needed.
- Validate tensor shape contracts explicitly in tests.
- Avoid introducing breaking API changes unless explicitly requested.

## Documentation And Dependencies
- If new dependencies are required, ask before assuming installation.
- Keep README model listings and model-specific sections sorted alphabetically.
