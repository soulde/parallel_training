"""Newton/MJWarp training baseline with zero-pose RSI."""

import torch

from isaaclab.sim.spawners.from_files.from_files import spawn_from_mjcf
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from ...mdp.parallel_interface import VIRTUAL_JOINT_NAMES, _joint_tensor
from .env_cfg import AmpFlatEnvCfg


def serializable_uniform_noise(data, cfg):
    low = torch.as_tensor(cfg.n_min, device=data.device, dtype=data.dtype)
    high = torch.as_tensor(cfg.n_max, device=data.device, dtype=data.dtype)
    return data + torch.rand_like(data) * (high - low) + low


def newton_joint_pos_limits(env, asset_cfg):
    asset = env.scene[asset_cfg.name]
    pos = _joint_tensor(asset, VIRTUAL_JOINT_NAMES, "joint_pos")
    limits = asset.data.soft_joint_pos_limits.torch[:, asset_cfg.joint_ids]
    return ((limits[..., 0] - pos).clamp_min(0) + (pos - limits[..., 1]).clamp_min(0)).sum(dim=-1)


@configclass
class AmpNewtonFlatEnvCfg(AmpFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(iterations=32, integrator="implicitfast"))
        self.sim.dt = 0.005
        self.decimation = 4
        self.sim.render_interval = self.decimation
        self.scene.robot.spawn.func = spawn_from_mjcf
        self.scene.robot.spawn.articulation_props = None
        self.scene.robot.init_state.joint_pos = {".*": 0.0}
        self.commands.base_velocity.debug_vis = False
        self.rewards.joint_pos_limits.func = newton_joint_pos_limits
        # The host EA Hydra serializer predates Tensor-valued config support.
        # Preserve per-DOF noise numerically using serializable bounds.
        for name in ("joint_pos", "joint_vel"):
            noise = getattr(self.observations.policy, name).noise
            noise.n_min = noise.n_min.tolist()
            noise.n_max = noise.n_max.tolist()
            noise.func = serializable_uniform_noise
