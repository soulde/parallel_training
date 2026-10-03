#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PREPARE_SOURCE="$ROOT/scripts/prepare_docker_rsl_rl.sh"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf -- "$TMP_DIR"' EXIT

fail() {
    printf 'FAIL: %s\n' "$1" >&2
    exit 1
}

ORIGIN="$TMP_DIR/origin"
git init --quiet "$ORIGIN"
git -C "$ORIGIN" config user.name 'Docker Source Test'
git -C "$ORIGIN" config user.email 'docker-source-test@example.invalid'
mkdir -p "$ORIGIN/rsl_rl"
printf '__version__ = "fixture"\n' > "$ORIGIN/rsl_rl/__init__.py"
git -C "$ORIGIN" add rsl_rl/__init__.py
git -C "$ORIGIN" commit --quiet -m 'fixture source'
REVISION="$(git -C "$ORIGIN" rev-parse HEAD)"
git clone --quiet --bare "$ORIGIN" "$TMP_DIR/origin.git"

PROJECT="$TMP_DIR/project"
mkdir -p "$PROJECT"
printf '[tool.uv.sources]\n"rsl-rl-lib" = { git = "%s", rev = "%s" }\n' \
    "file://$TMP_DIR/origin.git" "$REVISION" > "$PROJECT/pyproject.toml"

# Two launchers preparing the same pinned revision must share one atomic cache entry.
HOME="$TMP_DIR/shared-home" XDG_CACHE_HOME="$TMP_DIR/shared-cache"
export HOME XDG_CACHE_HOME
mkdir -p "$HOME"
"$PREPARE_SOURCE" "$PROJECT" > "$TMP_DIR/source-a" &
pid_a=$!
"$PREPARE_SOURCE" "$PROJECT" > "$TMP_DIR/source-b" &
pid_b=$!
wait "$pid_a"
wait "$pid_b"
source_a="$(<"$TMP_DIR/source-a")"
source_b="$(<"$TMP_DIR/source-b")"
[[ "$source_a" == "$source_b" ]] || fail 'concurrent preparations returned different shared source paths'
[[ "$source_a" == "$XDG_CACHE_HOME/parallel_training/rsl_rl/$REVISION" ]] \
    || fail 'source was not cached under its pinned commit'
[[ "$(git -C "$source_a" rev-parse HEAD)" == "$REVISION" ]] || fail 'cached checkout has the wrong commit'
[[ -z "$(git -C "$source_a" status --porcelain --untracked-files=all)" ]] \
    || fail 'cached checkout is not clean'

# A clean, already-available checkout at the exact pinned commit is reused directly.
HOME="$TMP_DIR/existing-home" XDG_CACHE_HOME="$TMP_DIR/existing-cache"
export HOME XDG_CACHE_HOME
mkdir -p "$HOME"
git clone --quiet "$ORIGIN" "$HOME/rsl_rl"
source_existing="$("$PREPARE_SOURCE" "$PROJECT")"
[[ "$source_existing" == "$HOME/rsl_rl" ]] || fail 'existing exact checkout was not reused'
[[ ! -e "$XDG_CACHE_HOME/parallel_training/rsl_rl/$REVISION" ]] \
    || fail 'existing checkout reuse created a duplicate cache copy'

printf 'Docker rsl_rl source preparation tests passed.\n'
