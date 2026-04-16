---
name: "New Model Integration"
description: "Create a complete new Transformer model integration from paper to production-ready repo artifacts."
argument-hint: "Model name, paper link, reference repo, task, and expected I/O shapes"
agent: "SOTA Transformer Implementer"
---
Implement a new model integration in this repository using the provided inputs.

Required inputs:
- Model name:
- Paper URL:
- Reference repository URL:
- Forecasting task context:
- Expected input and output tensor shapes:

Deliverables:
1. Model implementation in src/models/<model_name>/ with modular files.
2. Tests in tests/test_<model_name>.py for initialization, forward pass, and shape checks.
3. Demo notebook in examples/<model_name>_demo.ipynb.
4. README update with alphabetical insertion and model count update.

Validation:
- Run focused tests for the new model.
- Report assumptions and open risks.
