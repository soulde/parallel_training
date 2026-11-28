#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$PACKAGE_ROOT"
exec "${RDEPLOY_BIN:-rdeploy}" daemon --config "$PACKAGE_ROOT/sim_deployment.yaml" --foreground
