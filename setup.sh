#!/usr/bin/env bash
# Keep the application's dependencies separate from system Python.
set -euo pipefail
cd -- "$(dirname -- "$0")"
venv="${BT_VENV:-$PWD/venv}"
if [[ ! -x "$venv/bin/python" ]]; then
    "${PYTHON:-python3}" -m venv "$venv"
fi
"$venv/bin/python" -m pip install --upgrade pip
"$venv/bin/python" -m pip install -r requirements.txt
echo "Installed in $venv. Run bash launch.sh to open the editor."
