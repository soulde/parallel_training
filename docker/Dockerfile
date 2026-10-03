FROM nvcr.io/nvidia/isaac-lab:3.0.0-rc1

WORKDIR /workspace/parallel_training

USER 1000:1000
COPY . /workspace/parallel_training

ENV HOME=/tmp/isaaclab-home \
    XDG_CACHE_HOME=/tmp/isaaclab-home/.cache \
    PYTHONUNBUFFERED=1
RUN install -d -m 1777 /tmp/isaaclab-home

USER root
RUN /isaac-sim/python.sh -m pip install --no-deps /workspace/parallel_training
USER 1000:1000

WORKDIR /workspace/parallel_training
