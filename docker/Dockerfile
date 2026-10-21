FROM nvcr.io/nvidia/isaac-lab:3.0.0

WORKDIR /workspace/parallel_training

USER 1000:1000

ENV HOME=/tmp/isaaclab-home \
    XDG_CACHE_HOME=/tmp/isaaclab-home/.cache \
    VIRTUAL_ENV=/opt/isaaclab-venv \
    PATH=/opt/isaaclab-venv/bin:$PATH \
    PXR_PLUGINPATH_NAME=/opt/isaaclab-venv/lib/python3.12/site-packages/isaacsim/asset/importer/utils/impl/schemas \
    PYTHONUNBUFFERED=1
RUN install -d -m 1777 /tmp/isaaclab-home

USER root
RUN /usr/local/bin/uv pip install --python /opt/isaaclab-venv/bin/python \
        --index-url https://pypi.nvidia.com --no-deps \
        isaacsim-robot-schema==6.2.0.0 isaacsim-asset-isolated==6.2.0.0 usd-optimize==1.3.1 \
    && /usr/local/bin/uv pip install --python /opt/isaaclab-venv/bin/python \
        --index-url https://pypi.org/simple --no-deps \
        mujoco-usd-converter==0.6.1 urdf-usd-converter==0.3.2 tinyobjloader==2.0.0rc13
USER 1000:1000

WORKDIR /workspace/parallel_training
