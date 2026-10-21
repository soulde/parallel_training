#!/usr/bin/env bash
set -euo pipefail

RSL_RL_SOURCE_DIR="${RSL_RL_SOURCE_DIR:-/opt/rsl_rl}"
RSL_RL_RUNTIME_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/rsl_rl"
RSL_RL_INSTALL_TARGET="$RSL_RL_RUNTIME_DIR/site-packages"
export VIRTUAL_ENV="${VIRTUAL_ENV:-/opt/isaaclab-venv}"
export PATH="$VIRTUAL_ENV/bin:$PATH"
ISAAC_PYTHON_SH="${ISAAC_PYTHON_SH:-$VIRTUAL_ENV/bin/python}"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
if [[ ! -x "$ISAAC_PYTHON_SH" ]]; then
    printf 'Error: Isaac Lab Python environment is missing or not executable: %s\n' "$ISAAC_PYTHON_SH" >&2
    exit 2
fi
if [[ ! -x "$ISAACLAB_SH" ]]; then
    printf 'Error: Isaac Lab launcher is missing or not executable: %s\n' "$ISAACLAB_SH" >&2
    exit 2
fi

if [[ ! -f "$RSL_RL_SOURCE_DIR/pyproject.toml" ]]; then
    printf 'Error: mounted rsl_rl source is missing its pyproject.toml: %s\n' "$RSL_RL_SOURCE_DIR" >&2
    exit 2
fi

mkdir -p -- "$RSL_RL_RUNTIME_DIR" "$RSL_RL_INSTALL_TARGET"
RSL_RL_STAGE_DIR="$(mktemp -d "$RSL_RL_RUNTIME_DIR/.build.XXXXXX")"
RSL_RL_BUILD_SOURCE="$RSL_RL_STAGE_DIR/source"
cleanup_stage() {
    if [[ -n "$RSL_RL_STAGE_DIR" && -d "$RSL_RL_STAGE_DIR" ]]; then
        rm -rf -- "$RSL_RL_STAGE_DIR"
    fi
}
trap cleanup_stage EXIT

"$ISAAC_PYTHON_SH" -c \
    'import shutil, sys; shutil.copytree(sys.argv[1], sys.argv[2], ignore=shutil.ignore_patterns(".git", ".venv", "tests", "docs", "__pycache__", ".pytest_cache", ".ruff_cache"))' \
    "$RSL_RL_SOURCE_DIR" "$RSL_RL_BUILD_SOURCE"
"$ISAAC_PYTHON_SH" -m pip install \
    --disable-pip-version-check \
    --no-build-isolation \
    --no-deps \
    --target "$RSL_RL_INSTALL_TARGET" \
    "$RSL_RL_BUILD_SOURCE"

cleanup_stage
RSL_RL_STAGE_DIR=""
trap - EXIT

# Install the two mounted project distributions in dependency order. Their
# sources remain mounted in the workspace and are not copied into image layers.
"$ISAAC_PYTHON_SH" -m pip install --disable-pip-version-check --no-deps --editable \
    /workspace/parallel_training/source/parallel_asset
"$ISAAC_PYTHON_SH" -m pip install --disable-pip-version-check --no-deps --editable \
    /workspace/parallel_training/source/parallel_training

# Newton's standalone importers use the usd-exchange runtime, not Kit's USD build.
export PYTHONPATH="$RSL_RL_INSTALL_TARGET${PYTHONPATH:+:$PYTHONPATH}"
case "${1-}" in
    train)
        shift
        exec "$ISAAC_PYTHON_SH" -m parallel_training.scripts.train "$@"
        ;;
    play)
        shift
        exec "$ISAAC_PYTHON_SH" -m parallel_training.scripts.play "$@"
        ;;
esac
exec "$ISAACLAB_SH" "$@"
