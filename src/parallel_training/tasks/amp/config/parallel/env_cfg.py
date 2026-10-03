"""Flat-ground AMP task for the X-Pang parallel-ankle humanoid."""

from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

import isaaclab_tasks.core.velocity.mdp as velocity_mdp

from parallel_training.assets.parallel import PARALLEL_NEWTON_ROBOT_CFG

from ... import mdp
from ...mdp.parallel_interface import DIRECT_JOINT_NAMES, MOTOR_JOINT_NAMES, VIRTUAL_JOINT_NAMES, _joint_tensor

# Policy-only uniform noise half-widths, before observation scaling.
# Approximate estimation error; these are not measured Newton solver residuals.
DIRECT_JOINT_POSITION_NOISE_RAD = 0.01
DIRECT_JOINT_VELOCITY_NOISE_RAD_S = 0.5
VIRTUAL_ANKLE_POSITION_NOISE_RAD = 0.02
VIRTUAL_ANKLE_VELOCITY_NOISE_RAD_S = 1.0
JOINT_POSITION_NOISE = torch.tensor(
    [
        VIRTUAL_ANKLE_POSITION_NOISE_RAD if "ankle" in name else DIRECT_JOINT_POSITION_NOISE_RAD
        for name in VIRTUAL_JOINT_NAMES
    ]
)


def serializable_uniform_noise(data, cfg):
    low = torch.as_tensor(cfg.n_min, device=data.device, dtype=data.dtype)
    high = torch.as_tensor(cfg.n_max, device=data.device, dtype=data.dtype)
    return data + torch.rand_like(data) * (high - low) + low


def newton_joint_pos_limits(env, asset_cfg):
    asset = env.scene[asset_cfg.name]
    pos = _joint_tensor(asset, VIRTUAL_JOINT_NAMES, "joint_pos")
    limits = asset.data.soft_joint_pos_limits.torch[:, asset_cfg.joint_ids]
    return ((limits[..., 0] - pos).clamp_min(0) + (pos - limits[..., 1]).clamp_min(0)).sum(dim=-1)
JOINT_VELOCITY_NOISE = torch.tensor(
    [
        VIRTUAL_ANKLE_VELOCITY_NOISE_RAD_S if "ankle" in name else DIRECT_JOINT_VELOCITY_NOISE_RAD_S
        for name in VIRTUAL_JOINT_NAMES
    ]
)


@configclass
class ParallelAMPSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    robot: ArticulationCfg = PARALLEL_NEWTON_ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, force_threshold=10.0
    )
    height_scanner: RayCasterCfg | None = None
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0)
    )


@configclass
class ParallelAMPActionsCfg:
    virtual_joint_pd = mdp.ParallelVirtualJointPDActionCfg(asset_name="robot")


@configclass
class ParallelAMPObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=velocity_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2), scale=0.25)
        projected_gravity = ObsTerm(func=velocity_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=velocity_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.parallel_virtual_joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-JOINT_POSITION_NOISE, n_max=JOINT_POSITION_NOISE),
        )
        joint_vel = ObsTerm(
            func=mdp.parallel_virtual_joint_vel,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-JOINT_VELOCITY_NOISE, n_max=JOINT_VELOCITY_NOISE),
            scale=0.05,
        )
        actions = ObsTerm(func=velocity_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=velocity_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=velocity_mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=velocity_mdp.projected_gravity)
        velocity_commands = ObsTerm(func=velocity_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.parallel_virtual_joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel = ObsTerm(func=mdp.parallel_virtual_joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        actions = ObsTerm(func=velocity_mdp.last_action)

    @configclass
    class AMPCfg(ObsGroup):
        motion_features = ObsTerm(
            func=mdp.chocolate_amp_observation,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "key_body_names": (
                    "left_ankle_roll_link",
                    "right_ankle_roll_link",
                ),
                "marker_site_names": ("left_toe", "right_toe"),
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    amp: AMPCfg = AMPCfg()


@configclass
class ParallelAMPRoughObservationsCfg(ParallelAMPObservationsCfg):
    @configclass
    class CriticCfg(ParallelAMPObservationsCfg.CriticCfg):
        # Terrain perception is privileged: keep it out of policy and AMP inputs.
        height_scan = ObsTerm(
            func=velocity_mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
            scale=2.5,
        )

    critic: CriticCfg = CriticCfg()


@configclass
class ParallelAMPCommandsCfg:
    base_velocity = velocity_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=True,
        ranges=velocity_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 2.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(0.0, 0.0)
        ),
    )


@configclass
class ParallelAMPEventsCfg:
    randomize_contact_material = EventTerm(
        func=velocity_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.0, 2.0),
            "dynamic_friction_range": (0.0, 2.0),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    randomize_base_mass = EventTerm(
        func=velocity_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
            # amp_go2-main uses an additive +/-1 kg base-mass perturbation.
            "mass_distribution_params": (-1.0, 1.0),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    randomize_link_mass = EventTerm(
        func=velocity_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="(?!pelvis).*"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    randomize_base_com = EventTerm(
        func=velocity_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
        },
    )
    reset_from_reference = EventTerm(
        func=mdp.reset_from_amp_reference,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "terrain_clearance": 0.03},
    )
    push_robot = EventTerm(
        func=velocity_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(15.0, 15.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)},
        },
    )


@configclass
class ParallelAMPRewardsCfg:
    # Match Chocolate AMP's task-reward terms. Pose/gait shaping terms are
    # intentionally omitted (zero), so AMP supplies the gait/style objective.
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=4.0,
        params={"command_name": "base_velocity", "sigma": 0.25},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=2.0, params={"command_name": "base_velocity", "sigma": 0.25}
    )
    track_lin_vel_rms = RewTerm(
        func=mdp.tracking_lin_vel_xy_rms, weight=-0.02, params={"command_name": "base_velocity"}
    )
    track_ang_vel_rms = RewTerm(
        func=mdp.tracking_ang_vel_z_rms, weight=-0.01, params={"command_name": "base_velocity"}
    )
    termination = RewTerm(func=velocity_mdp.is_terminated, weight=-300.0)
    action_rate = RewTerm(func=velocity_mdp.action_rate_l2, weight=-0.1)
    joint_acc = RewTerm(
        func=velocity_mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=VIRTUAL_JOINT_NAMES)},
    )
    joint_torque = RewTerm(
        func=velocity_mdp.joint_torques_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=DIRECT_JOINT_NAMES + MOTOR_JOINT_NAMES)},
    )
    collision = RewTerm(
        func=mdp.penalized_contacts,
        weight=-5.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=(
                    "pelvis",
                    "left_hip_pitch_link",
                    "right_hip_pitch_link",
                    "left_knee_link",
                    "right_knee_link",
                ),
            ),
            "threshold": 10.0,
        },
    )
    joint_pos_limits = RewTerm(
        func=velocity_mdp.joint_pos_limits,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=VIRTUAL_JOINT_NAMES)},
    )
    feet_air_time = RewTerm(
        func=velocity_mdp.feet_air_time_positive_biped,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll_link"),
            "threshold": 0.4,
        },
    )


@configclass
class ParallelAMPTerminationsCfg:
    time_out = DoneTerm(func=velocity_mdp.time_out, time_out=True)
    torso_contact = DoneTerm(
        func=velocity_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="pelvis"), "threshold": 10.0},
    )


@configclass
class AmpFlatEnvCfg(ManagerBasedRLEnvCfg):
    scene: ParallelAMPSceneCfg = ParallelAMPSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ParallelAMPObservationsCfg = ParallelAMPObservationsCfg()
    actions: ParallelAMPActionsCfg = ParallelAMPActionsCfg()
    commands: ParallelAMPCommandsCfg = ParallelAMPCommandsCfg()
    events: ParallelAMPEventsCfg = ParallelAMPEventsCfg()
    rewards: ParallelAMPRewardsCfg = ParallelAMPRewardsCfg()
    terminations: ParallelAMPTerminationsCfg = ParallelAMPTerminationsCfg()
    sim: SimulationCfg = SimulationCfg(
        dt=0.005, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(iterations=32, integrator="implicitfast"))
    )

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.render_interval = self.decimation
        self.compute_final_obs = True
        self.commands.base_velocity.debug_vis = False
        self.rewards.joint_pos_limits.func = newton_joint_pos_limits
        for name in ("joint_pos", "joint_vel"):
            noise = getattr(self.observations.policy, name).noise
            noise.n_min = noise.n_min.tolist()
            noise.n_max = noise.n_max.tolist()
            noise.func = serializable_uniform_noise


@configclass
class AmpRoughEnvCfg(AmpFlatEnvCfg):
    """Rough-terrain AMP configuration using Isaac Lab's standard terrain generator."""

    observations: ParallelAMPRoughObservationsCfg = ParallelAMPRoughObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = 5
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/pelvis",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt


@configclass
class VelocityEnvCfg(AmpFlatEnvCfg):
    """Velocity-control version used for the initial policy interface smoke test."""

    pass
