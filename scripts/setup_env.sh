#!/usr/bin/env bash
# Set up one Python 3.12 environment that runs all 32 models of the library.
#
# Python 3.12 is what Toto 2.0 (`toto2`) needs: its upstream package (`toto-2`,
# distributed as `toto-models` on PyPI) requires Python >=3.12, and the
# `pretrained` extra installs it only there. Every other model runs on 3.12 as
# well, so a single environment serves the whole catalogue (verified with the
# full test suite). TimesFM 3.0 is not on PyPI and is installed from GitHub.
# Run it from the repository root:
#
#   bash scripts/setup_env.sh [venv_dir] [extras]
#
# Defaults: venv_dir=.venv, extras=pretrained,agent,test. pyproject.toml points
# uv at the CUDA 12.4 build of torch.
#
# See README.md "One environment for every model", including why
# `pip install toto-ts` is the WRONG package (that is Toto 1.0).

set -euo pipefail

VENV_DIR="${1:-.venv}"
EXTRAS="${2:-pretrained,agent,test}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

command -v uv >/dev/null 2>&1 || {
    echo "error: 'uv' is required (https://docs.astral.sh/uv/). Not found in PATH." >&2
    exit 1
}

echo "[1/3] Creating Python 3.12 environment at ${VENV_DIR} ..."
uv venv "${VENV_DIR}" --python 3.12

echo "[2/3] Installing s-transformers-lib[${EXTRAS}] (editable; toto-models comes with 'pretrained') ..."
uv pip install --python "${VENV_DIR}/bin/python" -e ".[${EXTRAS}]"

echo "[3/3] Installing TimesFM 3.0 from GitHub (not in the PyPI release of timesfm) ..."
uv pip install --python "${VENV_DIR}/bin/python" \
    "timesfm[torch] @ git+https://github.com/google-research/timesfm"

echo ""
echo "Done. Check that every model's runtime is importable:"
echo ""
echo "  ${VENV_DIR}/bin/python -c \"import toto2, timesfm3, chronos; print('all pretrained runtimes OK')\""
