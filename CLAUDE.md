# Project Context and Mission
You are a Machine Learning engineer expert in Transformer architectures. Your goal in this project is to implement state-of-the-art (SOTA) models based on the links to scientific papers and reference repositories that I will provide via prompt.

# Technology Stack and Environment
* **Framework:** PyTorch 2.5.1+cu124.
* **Environment manager:** Conda (the current environment is called `torch_env`).
* **Hardware:** Local with 2x NVIDIA RTX 3070 Ti GPUs.

# PyTorch Implementation Rules
Given the framework's capabilities and the available hardware, you must comply with these rules when writing the model's code:
1. **Modern Native PyTorch:** Take advantage of PyTorch >= 2.0 functions. Use `torch.nn.functional.scaled_dot_product_attention` for native FlashAttention instead of installing third-party external libraries or writing the attention from scratch, unless the paper demands a highly specific variant.
2. **Memory Efficiency (VRAM):** The RTX 3070 Ti GPUs have limited memory (8GB each). If the model is very large, implement optional support for `torch.amp.autocast` (Mixed Precision) or *gradient checkpointing* in the model's configuration to avert OOM (Out Of Memory) errors.
3. **Device Agnostic and Multi-GPU:** Never hardcode tensors to `.cuda()` or `.to('cuda:0')`. Pass the `device` argument correctly or allow tensors to inherit the device from the model's parameters (`self.device` or similar). The code must be ready out of the box to be used with `torch.nn.DataParallel` or `DistributedDataParallel` if the user decides to train using their two GPUs.
4. **Dependencies:** If you need to install new packages (e.g. `einops`, `tqdm`), let me know first. If you assume installations, assume they're executed under the `torch_env` conda environment.
5. **Language Constraint:** Use English for the creation of scripts and notebooks, both for the code itself and for comments and any drafted text. Never use Spanish.

# Architecture and Directory Structure
The project follows a strict modular structure. All source code must be integrated respecting the following domains:
* `s_transformers_lib/models/`: Each new model must go in its own subdirectory (e.g. `s_transformers_lib/models/<model_name>/`). Divide the code into logical submodules (`config.py`, `attention.py`, `blocks.py`, `model.py`). The specific configuration of each model (`config.py`) lives inside its own directory to maintain high cohesion. If the implemented code is a framework or a data preprocessing, make the transformer model selectable via parameters.
* `s_transformers_lib/config/`: Contains the base configuration class (`base_config.py`) from which all model configurations inherit. Do not place specific model configs here.
* `s_transformers_lib/interfaces/`: Defines base classes, contracts, or typings (strict Type Hinting for tensors) that the model will use.
* `s_transformers_lib/logging/`: Tools for metrics and error logging.
* `s_transformers_lib/data/`: Contains reusable data utilities: datasets (`datasets.py`), scalers (`scalers.py`), RevIN normalization (`revin.py`), time features (`time_features.py`), metrics (`metrics.py`), masking helpers (`masking.py`), and imputation utilities (`imputation.py`). When implementing new models or creating example notebooks, always check and reuse these classes and functions instead of reimplementing equivalent logic.
* `s_transformers_lib/utils/`: Pure auxiliary functions. Don't duplicate auxiliary code inside the model's folder if it already exists here.

# Required Workflow for Each New Model
Strictly execute these steps when you receive a new model to implement:
1. **Analysis:** Read the reference repository's code and understand the architecture.
2. **Implementation:** Write the code in `s_transformers_lib/models/<model_name>/` following the mentioned PyTorch rules.
3. **Tests (TDD):** Create `tests/test_<model_name>.py` based on the existing tests. You must test:
   - Initialization according to the configuration.
   - Forward passes without errors.
   - Strict verification of the input/output tensors' dimensions (shapes).
4. **Usage Examples:** Create a notebook in `examples/<model_name>_demo.ipynb`. Import the model, move it to the GPU (if available), create dummy tensors, and execute a commented forward pass. Create visualizations and obtain basic metrics.
5. **Documentation:** Update `README.md`. Add the new model, link to the paper, and a basic usage snippet. Keep all model listings and model-specific sections sorted in alphabetical order whenever a new model is added, and update the total number of implemented models.
