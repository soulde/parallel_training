#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}"
PROJECT_ROOT="$(cd -- "$PROJECT_ROOT" && pwd -P)"
PYPROJECT="$PROJECT_ROOT/pyproject.toml"

[[ -f "$PYPROJECT" ]] || {
    printf 'Error: pyproject.toml not found: %s\n' "$PYPROJECT" >&2
    exit 2
}
command -v git >/dev/null 2>&1 || {
    printf 'Error: git is required on the host to prepare rsl_rl source\n' >&2
    exit 2
}
command -v flock >/dev/null 2>&1 || {
    printf 'Error: flock is required on the host to safely share the rsl_rl cache\n' >&2
    exit 2
}

source_line="$(sed -nE 's/^"rsl-rl-lib" = \{ git = "([^"]+)", rev = "([[:xdigit:]]{40})" \}$/\1\t\2/p' "$PYPROJECT")"
[[ -n "$source_line" ]] || {
    printf 'Error: could not read rsl-rl-lib Git source and revision from %s\n' "$PYPROJECT" >&2
    exit 2
}
repo_url="${source_line%%$'\t'*}"
revision="${source_line#*$'\t'}"
[[ "$revision" =~ ^[[:xdigit:]]{40}$ ]] || {
    printf 'Error: rsl-rl-lib revision must be a full 40-character commit hash\n' >&2
    exit 2
}

is_clean_revision() {
    local source_dir="$1"
    [[ -d "$source_dir" ]] || return 1
    [[ "$(git -C "$source_dir" rev-parse --is-inside-work-tree 2>/dev/null || true)" == true ]] || return 1
    [[ "$(git -C "$source_dir" rev-parse HEAD 2>/dev/null || true)" == "$revision" ]] || return 1
    [[ -z "$(GIT_OPTIONAL_LOCKS=0 git -C "$source_dir" status --porcelain --untracked-files=all 2>/dev/null || true)" ]]
}

candidate="${PARALLEL_TRAINING_RSL_RL_SOURCE_DIR:-${HOME:?HOME must be set}/rsl_rl}"
if is_clean_revision "$candidate"; then
    printf '%s\n' "$(cd -- "$candidate" && pwd -P)"
    exit 0
fi
if [[ -e "$candidate" ]]; then
    printf 'Note: not reusing %s; it is not a clean checkout of %s\n' "$candidate" "$revision" >&2
fi

cache_home="${XDG_CACHE_HOME:-$HOME/.cache}"
cache_root="$cache_home/parallel_training/rsl_rl"
cache_dir="$cache_root/$revision"
mkdir -p -- "$cache_root"
exec {lock_fd}>"$cache_root/.${revision}.lock"
flock "$lock_fd"

if [[ -e "$cache_dir" ]]; then
    if is_clean_revision "$cache_dir"; then
        printf '%s\n' "$cache_dir"
        exit 0
    fi
    printf 'Error: existing rsl_rl cache is not a clean checkout of %s: %s\n' "$revision" "$cache_dir" >&2
    printf 'Move that specific cache directory aside before retrying; it was left untouched.\n' >&2
    exit 2
fi

stage_dir="$(mktemp -d "$cache_root/.${revision}.XXXXXX")"
cleanup_stage() {
    if [[ -n "${stage_dir:-}" && -d "$stage_dir" ]]; then
        rm -rf -- "$stage_dir"
    fi
}
trap cleanup_stage EXIT

git -C "$stage_dir" init --quiet
git -C "$stage_dir" remote add origin "$repo_url"
git -C "$stage_dir" fetch --quiet --no-tags --depth 1 origin "$revision"
git -C "$stage_dir" checkout --quiet --detach FETCH_HEAD
[[ "$(git -C "$stage_dir" rev-parse HEAD)" == "$revision" ]] || {
    printf 'Error: fetched rsl_rl commit does not match the locked revision %s\n' "$revision" >&2
    exit 1
}
is_clean_revision "$stage_dir" || {
    printf 'Error: fetched rsl_rl source checkout is not clean\n' >&2
    exit 1
}

mv -- "$stage_dir" "$cache_dir"
stage_dir=""
printf '%s\n' "$cache_dir"
