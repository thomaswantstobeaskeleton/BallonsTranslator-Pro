#!/usr/bin/env bash
# Run from any directory, including paths containing spaces.
set -euo pipefail
cd -- "$(dirname -- "$0")"
venv="${BT_VENV:-$PWD/venv}"
if [[ ! -x "$venv/bin/python" ]]; then
    bash ./setup.sh
fi
exec "$venv/bin/python" launch.py "$@"
