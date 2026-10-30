#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
LAUNCHER="$ROOT/scripts/docker_train.sh"
TMP_DIR="$(mktemp -d)"
STUB_BIN="$TMP_DIR/bin"
DOCKER_LOG="$TMP_DIR/docker.log"
mkdir -p "$STUB_BIN"
trap 'rm -rf "$TMP_DIR"' EXIT

cat > "$STUB_BIN/docker" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
{
    printf 'ACCEPT_EULA=%s\n' "${ACCEPT_EULA-}"
    printf 'OMNI_KIT_ACCEPT_EULA=%s\n' "${OMNI_KIT_ACCEPT_EULA-}"
    printf 'ARG=%s\n' "$@"
} > "$DOCKER_STUB_LOG"
STUB
chmod +x "$STUB_BIN/docker"

cat > "$STUB_BIN/git" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == "-C" ]] || exit 2
shift 2
case "$1 $2" in
    "rev-parse --is-inside-work-tree") printf 'true\n' ;;
    "rev-parse HEAD") printf '5d9e2d1388152ac4736e793943b0eb9641356821\n' ;;
    "status --porcelain") ;;
    *) exit 2 ;;
esac
STUB
chmod +x "$STUB_BIN/git"

fail() {
    printf 'FAIL: %s\n' "$1" >&2
    exit 1
}

assert_contains() {
    local content="$1"
    local expected="$2"
    [[ "$content" == *"$expected"* ]] || fail "expected output to contain: $expected"
}

expect_failure() {
    local description="$1"
    shift
    if "$@" >"$TMP_DIR/failure.log" 2>&1; then
        fail "$description unexpectedly succeeded"
    fi
}

help_output="$("$LAUNCHER" --help)"
assert_contains "$help_output" "build"
assert_contains "$help_output" "smoke"
assert_contains "$help_output" "train"

mkdir -p "$TMP_DIR/motion data" "$TMP_DIR/rsi data"
cd "$TMP_DIR"

rm -f "$DOCKER_LOG"
expect_failure "missing motion/output arguments" env ACCEPT_EULA=Y PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" smoke
[[ ! -e "$DOCKER_LOG" ]] || fail "Docker was invoked for invalid arguments"

rm -f "$DOCKER_LOG"
expect_failure "missing motion directory" env ACCEPT_EULA=Y PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" smoke --motion-dir "$TMP_DIR/not-found" --output-dir "$TMP_DIR/output"
[[ ! -e "$DOCKER_LOG" ]] || fail "Docker was invoked for a missing motion directory"

rm -f "$DOCKER_LOG"
expect_failure "missing RSI directory" env ACCEPT_EULA=Y HOME="$TMP_DIR/home" PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" smoke --motion-dir "$TMP_DIR/motion data" --rsi-motion-dir "$TMP_DIR/rsi-not-found" \
    --output-dir "$TMP_DIR/output"
[[ ! -e "$DOCKER_LOG" ]] || fail "Docker was invoked for a missing RSI directory"

rm -f "$DOCKER_LOG"
expect_failure "missing explicit EULA acceptance" env -u ACCEPT_EULA PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" smoke --motion-dir "$TMP_DIR/motion data" --output-dir "$TMP_DIR/output"
[[ ! -e "$DOCKER_LOG" ]] || fail "Docker was invoked without EULA acceptance"
assert_contains "$(<"$TMP_DIR/failure.log")" "ACCEPT_EULA=Y"

mkdir -p "$TMP_DIR/home/rsl_rl"
rm -f "$DOCKER_LOG"
env -u SSH_AUTH_SOCK HOME="$TMP_DIR/home" PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" build
assert_contains "$(<"$DOCKER_LOG")" "ARG=buildx"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--load"
[[ "$(<"$DOCKER_LOG")" != *"ARG=--ssh"* ]] || fail "BuildKit SSH forwarding was unexpectedly used"

rm -f "$DOCKER_LOG"
env ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES \
    HOME="$TMP_DIR/home" PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" smoke --motion-dir "motion data" --rsi-motion-dir "rsi data" --output-dir "output files" --uid 2301 --gid 3402
[[ -d "$TMP_DIR/output files" ]] || fail "output directory was not created"
assert_contains "$(<"$DOCKER_LOG")" "ARG=2301:3402"
assert_contains "$(<"$DOCKER_LOG")" "ARG=OMNI_KIT_ACCEPT_EULA=YES"
assert_contains "$(<"$DOCKER_LOG")" "ACCEPT_EULA=Y"
assert_contains "$(<"$DOCKER_LOG")" "OMNI_KIT_ACCEPT_EULA=YES"
assert_contains "$(<"$DOCKER_LOG")" "ARG=run"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--gpus"
assert_contains "$(<"$DOCKER_LOG")" "ARG=all"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--user"
assert_contains "$(<"$DOCKER_LOG")" "ARG=2301:3402"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--entrypoint"
assert_contains "$(<"$DOCKER_LOG")" "ARG=/workspace/parallel_training/docker/container_entrypoint.sh"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$ROOT:/workspace/parallel_training:ro"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/home/rsl_rl:/opt/rsl_rl:ro"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/motion data:/motion:ro"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/rsi data:/rsi_motion:ro"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/output files:/workspace/parallel_training/logs:rw"
image_arg_line="$(rg -n -F 'ARG=parallel-training:isaac-lab-3.0.0' "$DOCKER_LOG" | cut -d: -f1)"
rsi_arg_line="$(rg -n -F "ARG=$TMP_DIR/rsi data:/rsi_motion:ro" "$DOCKER_LOG" | cut -d: -f1)"
((rsi_arg_line < image_arg_line)) || fail "RSI Docker options were appended after the image name"
assert_contains "$(<"$DOCKER_LOG")" "ARG=ACCEPT_EULA=Y"
assert_contains "$(<"$DOCKER_LOG")" "ARG=OMNI_KIT_ACCEPT_EULA=YES"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--task"
assert_contains "$(<"$DOCKER_LOG")" "ARG=ParallelTraining-Amp-Parallel-Motor-Flat"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--max_iterations"
assert_contains "$(<"$DOCKER_LOG")" "ARG=PARALLEL_AMP_MOTION_DIR=/motion"
assert_contains "$(<"$DOCKER_LOG")" "ARG=PARALLEL_AMP_RSI_MOTION_DIR=/rsi_motion"
rm -f "$DOCKER_LOG"
env -u OMNI_KIT_ACCEPT_EULA ACCEPT_EULA=Y HOME="$TMP_DIR/home" PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" train --motion-dir "$TMP_DIR/motion data" --rsi-motion-dir "$TMP_DIR/rsi data" \
    --output-dir "$TMP_DIR/train output" -- --num_envs 7
assert_contains "$(<"$DOCKER_LOG")" "ARG=$(id -u):$(id -g)"
assert_contains "$(<"$DOCKER_LOG")" "ARG=OMNI_KIT_ACCEPT_EULA=YES"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--num_envs"
assert_contains "$(<"$DOCKER_LOG")" "ARG=7"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/motion data:/motion:ro"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/rsi data:/rsi_motion:ro"
assert_contains "$(<"$DOCKER_LOG")" "ARG=PARALLEL_AMP_RSI_MOTION_DIR=/rsi_motion"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/train output:/workspace/parallel_training/logs:rw"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/home/rsl_rl:/opt/rsl_rl:ro"

printf 'Docker launcher contract tests passed.\n'
