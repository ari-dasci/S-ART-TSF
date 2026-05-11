# PyPI Hardening Guide (API/UX Focus)

## Status Legend
- [x] Completed
- [ ] Pending
- [~] In progress / partially addressed

## Findings And Actions

### 1) Public import is fragile due to eager imports in models __init__
- Problem: importing `src.models` loaded all models and coupled optional deps.
- Action: switch to lazy imports and avoid eager loading.
- Status: [x] Completed
- Implemented:
  - Replaced eager imports in `src/models/__init__.py` with module-level `__getattr__` lazy loading.
  - Added backward-compatible alias handling for historical typo names.

### 2) Hard coupling to `src` namespace in internal imports
- Problem: pervasive absolute `from src...` imports reduce namespace flexibility.
- Action: progressively migrate internal imports to relative imports and define stable external namespace.
- Status: [x] Completed
- Implemented:
  - Migrated internal imports under `src/models`, `src/interfaces`, and `src/config` away from `from src...` to package-relative imports.
  - Verified that no internal `from src.` imports remain in the core package surface.
  - Preserved the public external namespace through `src/__init__.py` and the lazy `src.models` API.

### 3) Public export inconsistency (`ETSFormerConfig` typo in __all__)
- Problem: `__all__` had `ETSFormerConfig` while symbol is `ETSformerConfig`.
- Action: fix public export and keep compatibility alias.
- Status: [x] Completed
- Implemented:
  - Corrected public export to `ETSformerConfig`.
  - Added compatibility alias `ETSFormerConfig -> ETSformerConfig` in lazy API layer.

### 4) Forward contract heterogeneity across models
- Problem: `forward` signatures differ significantly model-to-model.
- Action: provide unified user-facing inference entry point (`predict(batch)`).
- Status: [x] Completed
- Implemented:
  - Added `predict(batch, device="cpu")` in `BaseTransformerModel` supporting common batch patterns:
    - seq2seq (`x`, `x_mark`, `y_mark`, optional `y_full`/`y`)
    - encoder-only (`x` and optional `x_mark`)
    - irregular TS (`x`, `x_time`, `x_mask`, `pred_time`)

### 5) NST optional decoder input can crash when None
- Problem: `decoder_input_ids` was optional in signature but used unguarded.
- Action: explicit validation and safe fallback construction.
- Status: [x] Completed
- Implemented:
  - Added fallback decoder input creation when `decoder_input_ids is None`.
  - Added explicit length validation (`len >= pred_len`) with clear error message.

### 6) Inconsistent public naming conventions
- Problem: mixed naming style (`tPatchGNN`, `Spacetimeformer`, etc.) in API surface.
- Action: normalize naming policy and keep aliases for backward compatibility.
- Status: [x] Completed
- Implemented:
  - Added compatibility aliases in `src/models/__init__.py`:
    - `SpaceTimeFormer` -> `Spacetimeformer`
    - `TPatchGNN` -> `tPatchGNN`
    - `ITransformer` -> `iTransformer`
    - `ETSFormerConfig` -> `ETSformerConfig`
  - Added model name aliases in `src/models/registry.py` for ergonomic factory usage.
  - Added `DeprecationWarning` emissions on alias access so the public API keeps backward compatibility while steering users toward canonical names.

### 7) BaseConfig mixes NLP-style generic fields with TS forecasting usage
- Problem: confusing defaults and fields for third-party users.
- Action: introduce a minimal forecasting-oriented base config and keep legacy optional.
- Status: [x] Completed
- Implemented:
  - Added `src/config/forecast_base_config.py` with forecasting-oriented shared fields.
  - Migrated model configs to inherit from `ForecastBaseConfig`.
  - Kept `BaseConfig` as legacy compatibility layer.

## New Infrastructure Added
- [x] `src/models/registry.py`
  - `MODEL_REGISTRY`, `CONFIG_REGISTRY`
  - `get_model_class`, `get_config_class`, `create_model`, `list_models`
- [x] `src/models/__init__.py` now exposes lazy API + registry helpers
- [x] `src/__init__.py` now exposes stable root entry points for third-party usage:
  - `create_model`, `get_model_class`, `get_config_class`, `list_models`
- [x] `src/config/forecast_base_config.py` introduced for forecasting-first config design

## Forecasting Scope Verification
- [x] All model implementations currently exposed under `src/models/` are time-series forecasting models.
- [x] No classification/NLP-only model APIs are exposed in the public model registry.
- [~] Keep this check as a release gate for future model additions.

## Tests Added
- [x] `tests/test_public_api.py`
  - validates root exports and factory usage
  - validates registry aliases
  - validates lazy API compatibility aliases
  - validates deprecation warnings for historical alias names

## Compatibility Follow-Ups Completed
- [x] Restored legacy config fields still required by existing public model/tests in `FEDformerConfig`.
- [x] Restored legacy config fields still required by existing public model/tests in `InformerConfig`.
- [x] Verified that the forecasting-oriented config migration did not break the existing public constructors for those models.

## Validation
- [x] Focused API validation: `tests/test_public_api.py`
- [x] Focused compatibility validation: `tests/test_fedformer.py`
- [x] Focused compatibility validation: `tests/test_informer.py`
- [x] Full repository suite: `1500 passed`

## Recommended Next Steps
1. Revisar los `FutureWarning` restantes de PyTorch en carga de checkpoints y `weight_norm` antes de un release público.
2. Añadir smoke tests de instalación/importación desde wheel o sdist si el siguiente paso es publicar en PyPI.
