#!/usr/bin/env bash
set -euo pipefail

RSL_RL_SOURCE_DIR="${RSL_RL_SOURCE_DIR:-/opt/rsl_rl}"
RSL_RL_RUNTIME_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/rsl_rl"
RSL_RL_INSTALL_TARGET="$RSL_RL_RUNTIME_DIR/site-packages"
ISAAC_PYTHON_SH="${ISAAC_PYTHON_SH:-/isaac-sim/python.sh}"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
OMNI_USD_LIBS_DIR="${OMNI_USD_LIBS_DIR:-}"

if [[ -z "$OMNI_USD_LIBS_DIR" ]]; then
    usd_libs_candidates=()
    for candidate in /isaac-sim/extscache/omni.usd.libs-*; do
        [[ -d "$candidate/pxr" && -d "$candidate/bin" ]] && usd_libs_candidates+=("$candidate")
    done
    if ((${#usd_libs_candidates[@]} != 1)); then
        printf 'Error: expected one Isaac Sim omni.usd.libs extension, found %s\n' "${#usd_libs_candidates[@]}" >&2
        exit 2
    fi
    OMNI_USD_LIBS_DIR="${usd_libs_candidates[0]}"
fi
if [[ ! -d "$OMNI_USD_LIBS_DIR/pxr" || ! -d "$OMNI_USD_LIBS_DIR/bin" ]]; then
    printf 'Error: invalid omni.usd.libs directory: %s\n' "$OMNI_USD_LIBS_DIR" >&2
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

export PYTHONPATH="$RSL_RL_INSTALL_TARGET:$OMNI_USD_LIBS_DIR${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$OMNI_USD_LIBS_DIR/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$ISAACLAB_SH" "$@"
