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

mkdir -p "$TMP_DIR/motion data"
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
expect_failure "missing explicit EULA acceptance" env -u ACCEPT_EULA PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" smoke --motion-dir "$TMP_DIR/motion data" --output-dir "$TMP_DIR/output"
[[ ! -e "$DOCKER_LOG" ]] || fail "Docker was invoked without EULA acceptance"
assert_contains "$(<"$TMP_DIR/failure.log")" "ACCEPT_EULA=Y"

rm -f "$DOCKER_LOG"
expect_failure "missing SSH agent" env -u SSH_AUTH_SOCK PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" build
[[ ! -e "$DOCKER_LOG" ]] || fail "Docker was invoked without an SSH agent"
assert_contains "$(<"$TMP_DIR/failure.log")" "SSH_AUTH_SOCK"

python3 - "$TMP_DIR/ssh-agent.sock" <<'PY'
import socket
import sys

agent = socket.socket(socket.AF_UNIX)
agent.bind(sys.argv[1])
agent.close()
PY
rm -f "$DOCKER_LOG"
env SSH_AUTH_SOCK="$TMP_DIR/ssh-agent.sock" PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" build
assert_contains "$(<"$DOCKER_LOG")" "ARG=buildx"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--ssh"
assert_contains "$(<"$DOCKER_LOG")" "ARG=default"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--load"

rm -f "$DOCKER_LOG"
env ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" smoke --motion-dir "motion data" --output-dir "output files" --uid 2301 --gid 3402
[[ -d "$TMP_DIR/output files" ]] || fail "output directory was not created"
assert_contains "$(<"$DOCKER_LOG")" "ARG=2301:3402"
assert_contains "$(<"$DOCKER_LOG")" "ACCEPT_EULA=Y"
assert_contains "$(<"$DOCKER_LOG")" "OMNI_KIT_ACCEPT_EULA=YES"
assert_contains "$(<"$DOCKER_LOG")" "ARG=run"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--gpus"
assert_contains "$(<"$DOCKER_LOG")" "ARG=all"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--user"
assert_contains "$(<"$DOCKER_LOG")" "ARG=2301:3402"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--entrypoint"
assert_contains "$(<"$DOCKER_LOG")" "ARG=isaaclab"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/motion data:/motion:ro"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/output files:/workspace/parallel_training/logs:rw"
assert_contains "$(<"$DOCKER_LOG")" "ARG=ACCEPT_EULA=Y"
assert_contains "$(<"$DOCKER_LOG")" "ARG=OMNI_KIT_ACCEPT_EULA=YES"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--task"
assert_contains "$(<"$DOCKER_LOG")" "ARG=ParallelTraining-Amp-Parallel-Flat"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--max_iterations"
assert_contains "$(<"$DOCKER_LOG")" "ARG=PARALLEL_AMP_MOTION_DIR=/motion"

rm -f "$DOCKER_LOG"
env ACCEPT_EULA=Y PATH="$STUB_BIN:$PATH" DOCKER_STUB_LOG="$DOCKER_LOG" \
    "$LAUNCHER" train --motion-dir "$TMP_DIR/motion data" --output-dir "$TMP_DIR/train output" -- --num_envs 7
assert_contains "$(<"$DOCKER_LOG")" "ARG=$(id -u):$(id -g)"
assert_contains "$(<"$DOCKER_LOG")" "ARG=--num_envs"
assert_contains "$(<"$DOCKER_LOG")" "ARG=7"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/motion data:/motion:ro"
assert_contains "$(<"$DOCKER_LOG")" "ARG=$TMP_DIR/train output:/workspace/parallel_training/logs:rw"

printf 'Docker launcher contract tests passed.\n'
