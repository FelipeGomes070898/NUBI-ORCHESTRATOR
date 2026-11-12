#!/usr/bin/env bash
# Nubi no terminal (macOS/Linux) — só CPU. Precisa do Python 3.10+.   Rode:  bash tools/iniciar_nubi_mac_linux.sh
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
. .venv/bin/activate
python -c "import numpy, httpx" 2>/dev/null || python -m pip install --quiet --upgrade pip numpy httpx
# Para guardar o cérebro numa pasta sua (ex.: Google Drive):  export NUBI_HOME="$HOME/Drive/nubi"
exec python -m nubi "$@"
