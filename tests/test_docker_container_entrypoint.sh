#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ENTRYPOINT="$ROOT/docker/container_entrypoint.sh"
TMP_DIR="$(mktemp -d)"
STUB_BIN="$TMP_DIR/bin"
mkdir -p "$STUB_BIN" "$TMP_DIR/source"
mkdir -p "$TMP_DIR/usd/pxr" "$TMP_DIR/usd/bin"
trap 'rm -rf -- "$TMP_DIR"' EXIT
printf '[project]\nname = "rsl-rl-lib"\nversion = "5.4.2"\n' > "$TMP_DIR/source/pyproject.toml"
mkdir -p "$TMP_DIR/source/.venv/bin"
ln -s "$TMP_DIR/missing-python" "$TMP_DIR/source/.venv/bin/python"

fail() {
    printf 'FAIL: %s\n' "$1" >&2
    exit 1
}

cat > "$STUB_BIN/python.sh" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
if [[ "$1 $2 $3" == '-m pip install' ]]; then
    shift 3
    if [[ " $* " == *" --editable "* ]]; then
        package=""
        while (($#)); do
            if [[ "$1" == "--editable" ]]; then
                package="$2"
                shift 2
            else
                shift
            fi
        done
        [[ "$package" == /workspace/parallel_training/source/parallel_asset || \
            "$package" == /workspace/parallel_training/source/parallel_training ]] || exit 6
        printf '%s\n' "$package" >> "$PACKAGE_INSTALL_LOG"
        exit 0
    fi
    [[ " $* " == *" --no-build-isolation "* ]] || exit 5
    target=""
    while (($#)); do
        if [[ "$1" == "--target" ]]; then
            target="$2"
            shift 2
        else
            source="$1"
            shift
        fi
    done
    [[ "$source" != "$RSL_RL_SOURCE_DIR" && -f "$source/pyproject.toml" && ! -e "$source/.venv" && ! -L "$source/.venv" && -n "$target" ]] || exit 2
    printf '%s\n' "$source" > "$ENTRYPOINT_SOURCE_LOG"
    mkdir -p "$target/rsl_rl_lib-5.4.2.dist-info"
    printf 'Metadata-Version: 2.1\nName: rsl-rl-lib\nVersion: 5.4.2\n' \
        > "$target/rsl_rl_lib-5.4.2.dist-info/METADATA"
elif [[ "$1" == "-m" && "$2" == "parallel_training.scripts.train" ]]; then
    shift 2
    {
        printf 'PYTHONPATH=%s\n' "$PYTHONPATH"
        printf 'LD_LIBRARY_PATH=%s\n' "${LD_LIBRARY_PATH-}"
        printf 'ARG=train\n'
        printf 'ARG=%s\n' "$@"
    } > "$ENTRYPOINT_TEST_LOG"
elif [[ "$1" == "-c" && "$2" == *"shutil.copytree"* ]]; then
    exec python3 "$@"
elif [[ "$1" == "-c" ]]; then
    [[ "$2" == *"shutil.copytree"* ]] || exit 4
    exec python3 "$@"
else
    exit 2
fi
STUB
chmod +x "$STUB_BIN/python.sh"

cat > "$STUB_BIN/isaaclab.sh" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
    [[ "$(python3 -c 'import importlib.metadata; print(importlib.metadata.version("rsl-rl-lib"))')" == 5.4.2 ]] || exit 3
{
    printf 'PYTHONPATH=%s\n' "$PYTHONPATH"
    printf 'LD_LIBRARY_PATH=%s\n' "${LD_LIBRARY_PATH-}"
    printf 'ARG=%s\n' "$@"
} > "$ENTRYPOINT_TEST_LOG"
STUB
chmod +x "$STUB_BIN/isaaclab.sh"

ENTRYPOINT_TEST_LOG="$TMP_DIR/entrypoint.log" \
ENTRYPOINT_SOURCE_LOG="$TMP_DIR/install-source.log" \
PACKAGE_INSTALL_LOG="$TMP_DIR/package-install.log" \
HOME="$TMP_DIR/home" \
XDG_CACHE_HOME="$TMP_DIR/cache" \
RSL_RL_SOURCE_DIR="$TMP_DIR/source" \
ISAAC_PYTHON_SH="$STUB_BIN/python.sh" \
ISAACLAB_SH="$STUB_BIN/isaaclab.sh" \
OMNI_USD_LIBS_DIR="$TMP_DIR/usd" \
PYTHONPATH=/existing/python/path \
LD_LIBRARY_PATH=/existing/library/path \
PATH="$STUB_BIN:$PATH" \
    "$ENTRYPOINT" train --task AMP-Test

log="$(<"$TMP_DIR/entrypoint.log")"
target="$TMP_DIR/cache/rsl_rl/site-packages"
source_copy="$(<"$TMP_DIR/install-source.log")"
[[ ! -e "$source_copy" ]] || fail 'container-local source staging directory was not removed after install'
[[ -f "$TMP_DIR/source/pyproject.toml" ]] || fail 'read-only shared source checkout was changed'
[[ "$log" == *"PYTHONPATH=$target:/existing/python/path"* ]] \
    || fail 'rsl_rl was not added ahead of the existing PYTHONPATH'
[[ "$log" == *"LD_LIBRARY_PATH=/existing/library/path"* ]] \
    || fail 'entrypoint replaced the standalone USD runtime with Kit libraries'
[[ "$log" != *"$TMP_DIR/usd"* ]] \
    || fail 'entrypoint injected incompatible Kit USD modules'
[[ "$log" == *'ARG=train'* && "$log" == *'ARG=--task'* && "$log" == *'ARG=AMP-Test'* ]] \
    || fail 'entrypoint did not forward all Isaac Lab arguments'
[[ "$(sed -n '1p' "$TMP_DIR/package-install.log")" == /workspace/parallel_training/source/parallel_asset ]] \
    || fail 'asset distribution was not installed first'
[[ "$(sed -n '2p' "$TMP_DIR/package-install.log")" == /workspace/parallel_training/source/parallel_training ]] \
    || fail 'training distribution was not installed after the asset distribution'
printf 'Docker runtime entrypoint tests passed.\n'
