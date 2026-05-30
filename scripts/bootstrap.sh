#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PATH="${PROJECT_ROOT}/.venv"

python3 -m venv "${VENV_PATH}"
"${VENV_PATH}/bin/python" -m pip install --upgrade pip
# Install the pinned lock first for a reproducible environment, then register
# the package itself (editable). Deps are already satisfied by the lock, so the
# editable step only wires up the `src` package.
"${VENV_PATH}/bin/pip" install -r "${PROJECT_ROOT}/requirements-lock.txt"
"${VENV_PATH}/bin/pip" install -e "${PROJECT_ROOT}"

echo "Bootstrap completed. Use:"
echo "  source .venv/bin/activate"
echo "  python scripts/run_pipeline.py --config configs/default.yaml"

