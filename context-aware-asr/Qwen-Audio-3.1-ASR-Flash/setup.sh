#!/usr/bin/env bash
# One-shot environment bootstrap (creates .venv in this model folder).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install -r requirements.txt
echo "Done. Activate with: source .venv/bin/activate  (or call .venv/bin/python directly)"
