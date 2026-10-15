#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PARALLEL_DEBUG_NAN=1
exec "$ROOT/scripts/pueue_direct_motor_amp_no_lateral_10k.sh" formal
