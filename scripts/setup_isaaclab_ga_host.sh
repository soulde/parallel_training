#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ISAACLAB_SRC="${ISAACLAB_GA_SRC:-$HOME/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_GA_ENV:-$HOME/env_isaaclab}"
BACKUP_ENV="${ISAACLAB_2X_BACKUP:-${ISAACLAB_ENV}_backup}"
RSL_RL_SRC="${RSL_RL_SRC:-$HOME/rsl_rl}"
UV_BIN="${UV_BIN:-$(command -v uv || true)}"

[[ -n "$UV_BIN" && -x "$UV_BIN" ]] || { echo "uv not found; set UV_BIN or add uv to PATH" >&2; exit 1; }
[[ -f "$ISAACLAB_SRC/pyproject.toml" ]] || { echo "Isaac Lab source not found: $ISAACLAB_SRC (set ISAACLAB_GA_SRC)" >&2; exit 1; }
[[ "$(git -C "$ISAACLAB_SRC" describe --tags --exact-match 2>/dev/null || true)" == "v3.0.0" ]] || {
    echo "Expected official Isaac Lab v3.0.0 checkout at $ISAACLAB_SRC" >&2
    exit 1
}

PYTHON_BIN="${ISAACLAB_PYTHON_312:-$("$UV_BIN" python find 3.12)}"
[[ -x "$PYTHON_BIN" ]] || { echo "Python 3.12 not found: $PYTHON_BIN" >&2; exit 1; }
[[ -d "$RSL_RL_SRC/.git" ]] || { echo "RSL-RL checkout not found: $RSL_RL_SRC (set RSL_RL_SRC)" >&2; exit 1; }
[[ "$(git -C "$RSL_RL_SRC" rev-parse HEAD)" == "80cb4ee4edde948445700c80da0a03816c81470" ]] || {
    echo "Expected AMP RSL-RL revision 80cb4ee4edde948445700c80da0a03816c81470 at $RSL_RL_SRC" >&2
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
    --extra isaacsim --extra importers --extra rsl-rl --extra viser

"$UV_BIN" pip install --python "$ISAACLAB_ENV/bin/python" \
    --editable "$ROOT/src/parallel_asset[isaaclab]" \
    --editable "$ROOT/src/parallel_training"

"$UV_BIN" pip install --python "$ISAACLAB_ENV/bin/python" --no-deps --editable "$RSL_RL_SRC"

"$ISAACLAB_ENV/bin/python" -c 'import importlib.metadata as m, sys; print(sys.version); print("isaaclab", m.version("isaaclab")); print("isaacsim", m.version("isaacsim")); print("rsl-rl-lib", m.version("rsl-rl-lib")); print("parallel_training", m.version("parallel_training"))'
