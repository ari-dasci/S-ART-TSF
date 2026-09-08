#!/usr/bin/env bash
# Set up a dedicated environment for the Toto 2.0 (`toto2`) model.
#
# Toto 2.0's upstream package (`toto-2`, distributed as `toto-models` on PyPI)
# requires Python >=3.12, which is incompatible with this library's main
# development/benchmark environment (Python 3.10/3.11). This script builds an
# isolated venv with `uv` (recipe verified end-to-end: real weight download +
# forecast). Run it from the repository root:
#
#   bash scripts/setup_toto2_env.sh [venv_dir] [torch_index_url] [torch_version]
#
# Defaults: venv_dir=.venv-toto2, torch_index_url=cu124, torch_version=2.6.0.
# For a CPU-only environment (e.g. a quick local check with no GPU):
#
#   bash scripts/setup_toto2_env.sh .venv-toto2 https://download.pytorch.org/whl/cpu 2.7.0
#
# See README.md "Toto 2.0 environment setup" for the full explanation,
# including why `pip install toto-ts` is the WRONG package (that is Toto 1.0).

set -euo pipefail

VENV_DIR="${1:-.venv-toto2}"
TORCH_INDEX="${2:-https://download.pytorch.org/whl/cu124}"
TORCH_VERSION="${3:-2.6.0}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

command -v uv >/dev/null 2>&1 || {
    echo "error: 'uv' is required (https://docs.astral.sh/uv/). Not found in PATH." >&2
    exit 1
}

echo "[1/4] Creating Python 3.12 environment at ${VENV_DIR} ..."
uv venv "${VENV_DIR}" --python 3.12

echo "[2/4] Installing torch==${TORCH_VERSION} from ${TORCH_INDEX} (--no-config: ignore this repo's pinned index) ..."
uv pip install --no-config --python "${VENV_DIR}/bin/python" "torch==${TORCH_VERSION}" \
    --index-url "${TORCH_INDEX}"

echo "[3/4] Installing toto-models (Toto 2.0; NOT toto-ts, which is Toto 1.0) ..."
uv pip install --no-config --python "${VENV_DIR}/bin/python" toto-models

echo "[4/4] Installing s-transformers-lib (editable, --no-deps: torch/numpy/pandas already satisfied) ..."
uv pip install --no-config --python "${VENV_DIR}/bin/python" --no-deps -e "${REPO_ROOT}"

echo ""
echo "Done. Verify with a real forecast (downloads Toto-2.0-4m, the smallest checkpoint):"
echo ""
echo "  ${VENV_DIR}/bin/python -c \""
echo "from s_transformers_lib.models import create_model, get_config_class"
echo "from s_transformers_lib.interfaces import ForecastInput"
echo "import torch"
echo "cfg = get_config_class('toto2')(seq_len=256, pred_len=48, enc_in=3, c_out=3, model_id='Datadog/Toto-2.0-4m')"
echo "model = create_model('toto2', config=cfg)"
echo "out = model.predict(ForecastInput(x=torch.randn(2, 256, 3)))"
echo "print(out.prediction.shape)  # (2, 48, 3)"
echo "\""
