#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$PACKAGE_ROOT"
exec "${PYTHON_BIN:-python3}" -m robot_learning_lab_sim_infer.sim_hardware_node --config-path "$PACKAGE_ROOT" --config-name sim2sim
