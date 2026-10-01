FROM nvcr.io/nvidia/isaac-lab:3.0.0-rc1

USER root

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install --yes --no-install-recommends git openssh-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/parallel_training

USER 1000:1000
COPY . /workspace/parallel_training

ENV HOME=/tmp/isaaclab-home \
    XDG_CACHE_HOME=/tmp/isaaclab-home/.cache \
    PYTHONUNBUFFERED=1
RUN install -d -m 1777 /tmp/isaaclab-home

# Pin GitHub's public host key so BuildKit's forwarded SSH agent is not exposed
# to a spoofed Git server during the private dependency fetch.
RUN printf '%s\n' \
    'github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl' \
    > /etc/ssh/ssh_known_hosts

# The revision is read from the checked-in uv source configuration so the
# container cannot silently drift from the dependency lock.
RUN --mount=type=ssh,required=true \
    set -eu; \
    rsl_rev="$(python -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["tool"]["uv"]["sources"]["rsl-rl-lib"]["rev"])')"; \
    test -n "$rsl_rev"; \
    git clone --filter=blob:none ssh://git@github.com/soulde/rsl_rl.git /tmp/rsl_rl; \
    git -C /tmp/rsl_rl checkout --detach "$rsl_rev"; \
    test "$(git -C /tmp/rsl_rl rev-parse HEAD)" = "$rsl_rev"; \
    UV_CACHE_DIR=/tmp/uv-build-cache uv pip install --python "$(command -v python)" --no-deps /tmp/rsl_rl; \
    UV_CACHE_DIR=/tmp/uv-build-cache uv pip install --python "$(command -v python)" --no-deps /workspace/parallel_training; \
    rm -rf /tmp/rsl_rl /tmp/uv-build-cache

WORKDIR /workspace/parallel_training
