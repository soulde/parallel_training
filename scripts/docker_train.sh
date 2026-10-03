#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
IMAGE="parallel-training:isaac-lab-3.0.0-rc1"

usage() {
    cat <<'USAGE'
Usage:
  scripts/docker_train.sh build
  scripts/docker_train.sh smoke --motion-dir PATH --output-dir PATH [--rsi-motion-dir PATH] [--uid UID] [--gid GID]
  scripts/docker_train.sh train --motion-dir PATH --output-dir PATH [--rsi-motion-dir PATH] [--uid UID] [--gid GID] [-- TRAIN_ARGS...]

Build the image, run a one-iteration AMP smoke test,
or start AMP training. Motion files are mounted read-only and logs/checkpoints
are written to the selected host output directory. The pinned rsl_rl checkout
is prepared on the host and mounted read-only, so multiple containers can share it.

Runtime commands require explicit NVIDIA EULA acceptance:
  ACCEPT_EULA=Y scripts/docker_train.sh smoke --motion-dir PATH --output-dir PATH
USAGE
}

die() {
    printf 'Error: %s\n' "$1" >&2
    exit 2
}

if (($# == 0)); then
    usage >&2
    exit 2
fi

command_name="$1"
shift
if [[ "$command_name" == "--help" || "$command_name" == "-h" ]]; then
    usage
    exit 0
fi

case "$command_name" in
    build)
        (($# == 0)) || die "build does not accept arguments"
        command -v docker >/dev/null 2>&1 || die "docker command was not found"
        exec docker buildx build \
            --load \
            --tag "$IMAGE" \
            --file "$ROOT/docker/Dockerfile" \
            "$ROOT"
        ;;
    smoke|train)
        motion_dir=""
        rsi_motion_dir=""
        output_dir=""
        host_uid="$(id -u)"
        host_gid="$(id -g)"
        train_args=()

        while (($#)); do
            case "$1" in
                --motion-dir)
                    (($# >= 2)) || die "--motion-dir requires a path"
                    motion_dir="$2"
                    shift 2
                    ;;
                --rsi-motion-dir)
                    (($# >= 2)) || die "--rsi-motion-dir requires a path"
                    rsi_motion_dir="$2"
                    shift 2
                    ;;
                --output-dir)
                    (($# >= 2)) || die "--output-dir requires a path"
                    output_dir="$2"
                    shift 2
                    ;;
                --uid)
                    (($# >= 2)) || die "--uid requires a numeric id"
                    host_uid="$2"
                    shift 2
                    ;;
                --gid)
                    (($# >= 2)) || die "--gid requires a numeric id"
                    host_gid="$2"
                    shift 2
                    ;;
                --)
                    [[ "$command_name" == "train" ]] || die "-- training arguments are only valid for train"
                    shift
                    train_args=("$@")
                    break
                    ;;
                *)
                    die "unknown argument for $command_name: $1"
                    ;;
            esac
        done

        [[ -n "$motion_dir" ]] || die "--motion-dir is required"
        [[ -n "$output_dir" ]] || die "--output-dir is required"
        [[ "${ACCEPT_EULA:-}" == "Y" ]] || die "Set ACCEPT_EULA=Y to confirm NVIDIA container EULA acceptance"
        [[ "$host_uid" =~ ^[0-9]+$ ]] || die "UID must be a non-negative integer"
        [[ "$host_gid" =~ ^[0-9]+$ ]] || die "GID must be a non-negative integer"
        [[ -d "$motion_dir" ]] || die "motion directory does not exist or is not a directory: $motion_dir"
        motion_dir="$(cd -- "$motion_dir" && pwd -P)"
        if [[ -n "$rsi_motion_dir" ]]; then
            [[ -d "$rsi_motion_dir" ]] || die "RSI motion directory does not exist or is not a directory: $rsi_motion_dir"
            rsi_motion_dir="$(cd -- "$rsi_motion_dir" && pwd -P)"
        fi
        mkdir -p -- "$output_dir" || die "could not create output directory: $output_dir"
        output_dir="$(cd -- "$output_dir" && pwd -P)"
        command -v docker >/dev/null 2>&1 || die "docker command was not found"
        if ! rsl_rl_dir="$("$ROOT/scripts/prepare_docker_rsl_rl.sh" "$ROOT")"; then
            die "could not prepare the pinned rsl_rl source on the host"
        fi

        docker_args=(
            run
            --rm
            --gpus all
            --user "$host_uid:$host_gid"
            --workdir /workspace/parallel_training
            --entrypoint /workspace/parallel_training/docker/container_entrypoint.sh
            --env "ACCEPT_EULA=$ACCEPT_EULA"
            --env "PARALLEL_AMP_MOTION_DIR=/motion"
            --env "HOME=/tmp/isaaclab-home"
            --env "XDG_CACHE_HOME=/tmp/isaaclab-home/.cache"
            --env "NVIDIA_DRIVER_CAPABILITIES=all"
            --volume "$motion_dir:/motion:ro"
            --volume "$rsl_rl_dir:/opt/rsl_rl:ro"
            --volume "$output_dir:/workspace/parallel_training/logs:rw"
        )
        # ACCEPT_EULA=Y above is the explicit consent for both NVIDIA launchers.
        docker_args+=(--env "OMNI_KIT_ACCEPT_EULA=${OMNI_KIT_ACCEPT_EULA:-YES}")
        if [[ -n "$rsi_motion_dir" ]]; then
            docker_args+=(
                --env "PARALLEL_AMP_RSI_MOTION_DIR=/rsi_motion"
                --volume "$rsi_motion_dir:/rsi_motion:ro"
            )
        fi
        docker_args+=("$IMAGE")

        if [[ "$command_name" == "smoke" ]]; then
            run_name="amp-rsi-docker-smoke-$(date -u +%Y%m%dT%H%M%SZ)-$$"
            exec docker "${docker_args[@]}" train \
                --rl_library rsl_rl \
                --task ParallelTraining-Amp-Parallel-Flat \
                --num_envs 1 \
                --max_iterations 1 \
                --device cuda:0 \
                --run_name "$run_name"
        fi

        exec docker "${docker_args[@]}" train \
            --rl_library rsl_rl \
            --task ParallelTraining-Amp-Parallel-Flat \
            "${train_args[@]}"
        ;;
    *)
        usage >&2
        die "unknown command: $command_name"
        ;;
esac
