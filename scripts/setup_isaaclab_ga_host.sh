#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ISAACLAB_SRC="${ISAACLAB_GA_SRC:-/home/jvwei/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_GA_ENV:-/home/jvwei/env_isaaclab}"
BACKUP_ENV="${ISAACLAB_2X_BACKUP:-/home/jvwei/env_isaaclab_2x_backup_20261021}"
UV_BIN="${UV_BIN:-/home/jvwei/.local/bin/uv}"
PYTHON_BIN="${ISAACLAB_PYTHON_312:-/home/jvwei/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12}"

[[ -x "$UV_BIN" ]] || { echo "uv not found: $UV_BIN" >&2; exit 1; }
[[ -x "$PYTHON_BIN" ]] || { echo "Python 3.12 not found: $PYTHON_BIN" >&2; exit 1; }
[[ -f "$ISAACLAB_SRC/pyproject.toml" ]] || { echo "Isaac Lab source not found: $ISAACLAB_SRC" >&2; exit 1; }
[[ "$(git -C "$ISAACLAB_SRC" describe --tags --exact-match 2>/dev/null || true)" == "v3.0.0" ]] || {
    echo "Expected official Isaac Lab v3.0.0 checkout at $ISAACLAB_SRC" >&2
    exit 1
}

if [[ -d "$ISAACLAB_ENV" ]]; then
    [[ ! -e "$BACKUP_ENV" ]] || { echo "Backup path already exists: $BACKUP_ENV" >&2; exit 1; }
    mv -- "$ISAACLAB_ENV" "$BACKUP_ENV"
fi

export UV_PROJECT_ENVIRONMENT="$ISAACLAB_ENV"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-4}"
export UV_CONCURRENT_INSTALLS="${UV_CONCURRENT_INSTALLS:-2}"

"$UV_BIN" sync --project "$ISAACLAB_SRC" --python "$PYTHON_BIN" --locked \
    --extra isaacsim --extra rsl-rl --extra viser

"$UV_BIN" pip install --python "$ISAACLAB_ENV/bin/python" \
    --editable "$ROOT/source/parallel_asset[isaaclab]" \
    --editable "$ROOT/source/parallel_training"

# Preserve the task's AMP extensions carried by the pinned local fork.
[[ "$(git -C /home/jvwei/rsl_rl rev-parse HEAD)" == "71bcfc17521a89acf71eaa6ef3be7264ce981a60" ]] || {
    echo "The expected AMP RSL-RL revision is not checked out at /home/jvwei/rsl_rl" >&2
    exit 1
}
"$UV_BIN" pip install --python "$ISAACLAB_ENV/bin/python" --no-deps --editable /home/jvwei/rsl_rl

"$ISAACLAB_ENV/bin/python" -c 'import importlib.metadata as m, sys; print(sys.version); print("isaaclab", m.version("isaaclab")); print("isaacsim", m.version("isaacsim")); print("rsl-rl-lib", m.version("rsl-rl-lib")); print("parallel_training", m.version("parallel_training"))'
