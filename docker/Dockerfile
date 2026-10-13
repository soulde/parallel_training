FROM nvcr.io/nvidia/isaac-lab:3.0.0-rc1

WORKDIR /workspace/parallel_training

USER 1000:1000

ENV HOME=/tmp/isaaclab-home \
    XDG_CACHE_HOME=/tmp/isaaclab-home/.cache \
    PXR_PLUGINPATH_NAME=/isaac-sim/kit/python/lib/python3.12/site-packages/isaacsim/asset/importer/utils/impl/schemas \
    PYTHONUNBUFFERED=1
RUN install -d -m 1777 /tmp/isaaclab-home

USER root
RUN /isaac-sim/python.sh -m pip install --extra-index-url https://pypi.nvidia.com \
        isaacsim-robot-schema==6.1.0.0 mujoco-usd-converter==0.5.0 \
        urdf-usd-converter==0.3.2 usd-optimize==1.2.1 tinyobjloader==2.0.0rc13 \
    && /isaac-sim/python.sh -m pip install --no-deps \
        --extra-index-url https://pypi.nvidia.com isaacsim-asset-isolated==6.1.0.0 \
    && /isaac-sim/python.sh -m pip install \
        tensorboard==2.21.0 viser==1.1.1 isaaclab-visualizers==1.8.0
# Isaac Sim's regular package masks the standalone importer's namespace package.
RUN ln -s /isaac-sim/kit/python/lib/python3.12/site-packages/isaacsim/asset \
        /isaac-sim/python_packages/isaacsim/asset
USER 1000:1000

WORKDIR /workspace/parallel_training
