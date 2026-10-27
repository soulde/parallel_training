#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
source /home/jvwei/env_isaaclab/bin/activate
# The user's shell prepends Isaac Sim's USD 25.11. The standalone importer
# and usd-exchange are built together against USD 25.5; isolate this process.
unset PYTHONPATH
export PYTHONPATH="$ROOT/src/parallel_training:$ROOT/src/parallel_asset"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
exec python scripts/probe_parallel_newton.py "$@"
