"""Flat-ground AMP task for the X-Pang parallel-ankle humanoid."""

from __future__ import annotations

import torch
import json
import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg, TerrainGeneratorCfg
import isaaclab.terrains as terrain_gen
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

import isaaclab_tasks.core.velocity.mdp as velocity_mdp

from parallel_asset.actuator_gains import resolve_joint_gains
from parallel_asset.deploy import load_deploy
from parallel_asset.parallel import PARALLEL_NEWTON_ROBOT_CFG, motor_position_robot_cfg
from parallel_asset.profile import load_profile

from ... import mdp
from ...mdp.link_velocity_command import LinkVelocityCommand
from ...mdp.parallel_interface import (
    AMP_JOINT_NAMES,
    MOTOR_CONTROL_JOINT_NAMES,
    _joint_tensor,
)

JOINT_LIMIT_PENALTY_NAMES = MOTOR_CONTROL_JOINT_NAMES + tuple(
    name for name in AMP_JOINT_NAMES if name not in MOTOR_CONTROL_JOINT_NAMES
)

# Opt-in experiment: both expert and simulated AMP features use heading axes.
AMP_COORDINATE_FRAME = os.environ.get("PARALLEL_AMP_COORDINATE_FRAME", "world")
if AMP_COORDINATE_FRAME not in ("world", "heading", "body"):
    raise ValueError(f"Unsupported AMP coordinate frame: {AMP_COORDINATE_FRAME}")
if AMP_COORDINATE_FRAME in ("heading", "body"):
    HEADING_COMMAND_RANGES = json.loads(Path(__file__).with_name("heading_command_ranges.json").read_text())["ranges"]
else:
    HEADING_COMMAND_RANGES = {"lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)}

# Policy-only uniform noise half-widths, before observation scaling.
# Approximate estimation error; these are not measured Newton solver residuals.
DIRECT_JOINT_POSITION_NOISE_RAD = 0.01
DIRECT_JOINT_VELOCITY_NOISE_RAD_S = 0.5
JOINT_POSITION_NOISE = torch.full((len(AMP_JOINT_NAMES),), DIRECT_JOINT_POSITION_NOISE_RAD)


def serializable_uniform_noise(data, cfg):
    low = torch.as_tensor(cfg.n_min, device=data.device, dtype=data.dtype)
    high = torch.as_tensor(cfg.n_max, device=data.device, dtype=data.dtype)
    return data + torch.rand_like(data) * (high - low) + low


def newton_joint_pos_limits(env, asset_cfg):
    asset = env.scene[asset_cfg.name]
    joint_names = tuple(asset_cfg.joint_names)
    joint_ids = asset.find_joints(list(joint_names), preserve_order=True, as_proxy=True)[0].torch
    pos = _joint_tensor(asset, joint_names, "joint_pos")
    limits = asset.data.soft_joint_pos_limits.torch[:, joint_ids]
    return ((limits[..., 0] - pos).clamp_min(0) + (pos - limits[..., 1]).clamp_min(0)).sum(dim=-1)


JOINT_VELOCITY_NOISE = torch.full((len(AMP_JOINT_NAMES),), DIRECT_JOINT_VELOCITY_NOISE_RAD_S)
MOTOR_JOINT_POSITION_NOISE = torch.full(
    (len(MOTOR_CONTROL_JOINT_NAMES),), DIRECT_JOINT_POSITION_NOISE_RAD
)
MOTOR_JOINT_VELOCITY_NOISE = torch.full(
    (len(MOTOR_CONTROL_JOINT_NAMES),), DIRECT_JOINT_VELOCITY_NOISE_RAD_S
)


@configclass
class _ParallelAMPSceneBaseCfg(InteractiveSceneCfg):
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
class ParallelMotorAMPSceneCfg(_ParallelAMPSceneBaseCfg):
    robot: ArticulationCfg = PARALLEL_NEWTON_ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class ParallelMotorAMPActionsCfg:
    motor_position = mdp.RandomizedMotorPositionActionCfg(
        asset_name="robot",
        joint_names=list(MOTOR_CONTROL_JOINT_NAMES),
        scale=0.5,
        preserve_order=True,
        use_default_offset=True,
    )


@configclass
class ParallelAMPObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=velocity_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=velocity_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=velocity_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.parallel_amp_joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-JOINT_POSITION_NOISE, n_max=JOINT_POSITION_NOISE),
        )
        joint_vel = ObsTerm(
            func=mdp.parallel_amp_joint_vel,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-JOINT_VELOCITY_NOISE, n_max=JOINT_VELOCITY_NOISE),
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
        joint_pos = ObsTerm(func=mdp.parallel_amp_joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel = ObsTerm(func=mdp.parallel_amp_joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        actions = ObsTerm(func=velocity_mdp.last_action)

    @configclass
    class AMPCfg(ObsGroup):
        motion_features = ObsTerm(
            func=mdp.amp_observation,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "key_body_names": (
                    "left_ankle_roll_link",
                    "right_ankle_roll_link",
                ),
                "marker_site_names": ("left_toe", "right_toe"),
                "coordinate_frame": AMP_COORDINATE_FRAME,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    amp: AMPCfg = AMPCfg()


@configclass
class ParallelMotorAMPObservationsCfg(ParallelAMPObservationsCfg):
    @configclass
    class PolicyCfg(ParallelAMPObservationsCfg.PolicyCfg):
        joint_pos = ObsTerm(
            func=mdp.parallel_motor_joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-MOTOR_JOINT_POSITION_NOISE, n_max=MOTOR_JOINT_POSITION_NOISE),
        )
        joint_vel = ObsTerm(
            func=mdp.parallel_motor_joint_vel,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-MOTOR_JOINT_VELOCITY_NOISE, n_max=MOTOR_JOINT_VELOCITY_NOISE),
        )

    @configclass
    class CriticCfg(ParallelAMPObservationsCfg.CriticCfg):
        joint_pos = ObsTerm(func=mdp.parallel_motor_joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel = ObsTerm(func=mdp.parallel_motor_joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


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
class ParallelMotorAMPRoughObservationsCfg(ParallelMotorAMPObservationsCfg):
    @configclass
    class CriticCfg(ParallelMotorAMPObservationsCfg.CriticCfg):
        height_scan = ObsTerm(
            func=velocity_mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )

    critic: CriticCfg = CriticCfg()


@configclass
class ParallelAMPCommandsCfg:
    base_velocity = velocity_mdp.UniformVelocityCommandCfg(
        class_type=LinkVelocityCommand,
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
class ParallelMotorAMPCommandsCfg(ParallelAMPCommandsCfg):
    """Reduced forward/backward command range for direct-motor AMP."""

    base_velocity = velocity_mdp.UniformVelocityCommandCfg(
        class_type=LinkVelocityCommand,
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=True,
        ranges=velocity_mdp.UniformVelocityCommandCfg.Ranges(
            **HEADING_COMMAND_RANGES, heading=(0.0, 0.0)
        ),
    )


@configclass
class ParallelAMPEventsCfg:
    randomize_contact_material = EventTerm(
        func=velocity_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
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
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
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
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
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
        interval_range_s=(10.0, 15.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.2, 0.2),
                "roll": (-0.52, 0.52),
                "pitch": (-0.52, 0.52),
                "yaw": (-0.78, 0.78),
            },
        },
    )


@configclass
class ParallelMotorAMPEventsCfg(ParallelAMPEventsCfg):
    """Direct motor randomization with legacy pushes/mass and wider friction."""

    restore_ball_joint_friction = EventTerm(
        func=mdp.restore_ball_joint_friction_from_mjcf,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    randomize_motor_armature = EventTerm(
        func=mdp.randomize_motor_armature,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=MOTOR_CONTROL_JOINT_NAMES),
            "scale_range": (0.9, 1.1),
        },
    )
    randomize_contact_material = EventTerm(
        func=velocity_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.05, 1.6),
            "dynamic_friction_range": (0.05, 1.2),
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
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    push_robot = EventTerm(
        func=velocity_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {
                "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.2, 0.2),
                "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78),
            },
        },
    )


@configclass
class ParallelAMPRewardsCfg:
    # Match the AMP task-reward terms. Pose/gait shaping terms are
    # intentionally omitted (zero), so AMP supplies the gait/style objective.
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=4.0,
        params={"command_name": "base_velocity", "sigma": 0.125},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=2.0, params={"command_name": "base_velocity", "sigma": 0.0625}
    )
    track_lin_vel_rms = RewTerm(
        func=mdp.tracking_lin_vel_xy_rms, weight=-0.2, params={"command_name": "base_velocity"}
    )
    track_ang_vel_rms = RewTerm(func=mdp.tracking_ang_vel_z_rms, weight=-0.1, params={"command_name": "base_velocity"})
    termination = RewTerm(func=velocity_mdp.is_terminated, weight=-300.0)
    action_rate = RewTerm(func=velocity_mdp.action_rate_l2, weight=-1.0e-3)
    joint_acc = RewTerm(
        func=mdp.ControlStepJointAccL2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=AMP_JOINT_NAMES)},
    )
    joint_torque = RewTerm(
        func=velocity_mdp.joint_torques_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=MOTOR_CONTROL_JOINT_NAMES)},
    )
    collision = RewTerm(
        func=mdp.penalized_contacts,
        weight=-10.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=(
                    "pelvis",
                    "left_hip_pitch_link",
                    "left_hip_roll_link",
                    "left_hip_yaw_link",
                    "right_hip_pitch_link",
                    "right_hip_roll_link",
                    "right_hip_yaw_link",
                    "left_knee_link",
                    "right_knee_link",
                ),
            ),
            "threshold": 10.0,
        },
    )
    joint_pos_limits = RewTerm(
        func=velocity_mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=AMP_JOINT_NAMES)},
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
class ParallelMotorAMPRewardsCfg(ParallelAMPRewardsCfg):
    """Penalize limit violations on controlled motors and AMP ankle joints."""

    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=4.0,
        params={
            "command_name": "base_velocity",
            "sigma": 0.125,
            # Equal relative errors at the maximum X/Y commands cost equally.
            "axis_error_scale": (
                1.0,
                max(abs(v) for v in HEADING_COMMAND_RANGES["lin_vel_x"])
                / max(abs(v) for v in HEADING_COMMAND_RANGES["lin_vel_y"]),
            ),
        },
    )

    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_LIMIT_PENALTY_NAMES)},
    )


@configclass
class ParallelAMPTerminationsCfg:
    time_out = DoneTerm(func=velocity_mdp.time_out, time_out=True)
    terrain_out_of_bounds: DoneTerm | None = None
    torso_contact = DoneTerm(
        func=velocity_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="pelvis"), "threshold": 1.0},
    )
    pelvis_to_feet_height = DoneTerm(func=mdp.pelvis_to_feet_height_below_minimum, params={"height_ratio": 0.35})


@configclass
class AmpMotorBaseEnvCfg(ManagerBasedRLEnvCfg):
    """Shared direct-motor AMP environment configuration."""

    scene: ParallelMotorAMPSceneCfg = ParallelMotorAMPSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ParallelAMPObservationsCfg = ParallelAMPObservationsCfg()
    actions: ParallelMotorAMPActionsCfg = ParallelMotorAMPActionsCfg()
    commands: ParallelAMPCommandsCfg = ParallelAMPCommandsCfg()
    events: ParallelAMPEventsCfg = ParallelAMPEventsCfg()
    rewards: ParallelAMPRewardsCfg = ParallelAMPRewardsCfg()
    terminations: ParallelAMPTerminationsCfg = ParallelAMPTerminationsCfg()
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        physics=NewtonCfg(
            num_substeps=1,
            solver_cfg=MJWarpSolverCfg(njmax=1000, iterations=32, integrator="implicitfast"),
        ),
    )

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 40.0
        self.sim.render_interval = self.decimation
        self.compute_final_obs = True
        # Show commanded (green) and measured (blue) planar velocity in train/play.
        self.commands.base_velocity.debug_vis = True
        self.scene.contact_forces.history_length = 1
        self.rewards.joint_pos_limits.func = newton_joint_pos_limits
        # Flat AMP ends an episode on trunk contact, matching the DR02 task.
        self.terminations.pelvis_to_feet_height = None
        for group in (self.observations.policy, self.observations.critic):
            for term in vars(group).values():
                if hasattr(term, "func") and hasattr(term, "clip"):
                    term.clip = (-100.0, 100.0)
        for name in ("joint_pos", "joint_vel"):
            noise = getattr(self.observations.policy, name).noise
            noise.n_min = noise.n_min.tolist()
            noise.n_max = noise.n_max.tolist()
            noise.func = serializable_uniform_noise


def _apply_motor_deploy_gains(cfg):
    deploy = load_deploy(cfg.deployment_config)
    profile = load_profile(deploy["profile"])
    stiffness, damping = resolve_joint_gains(deploy, profile)
    cfg.scene.robot = motor_position_robot_cfg(stiffness, damping).replace(prim_path="{ENV_REGEX_NS}/Robot")
    action_cfg = cfg.actions.motor_position
    action_order = tuple(action_cfg.joint_names)
    if action_order != tuple(deploy["joint_order"]):
        raise ValueError("motor action joint order must match the task-selected deploy")
    action_cfg.per_joint_stiffness = tuple(stiffness[joint] for joint in action_order)
    action_cfg.per_joint_damping = tuple(damping[joint] for joint in action_order)


@configclass
class AmpMotorFlatEnvCfg(AmpMotorBaseEnvCfg):
    """Flat AMP task with policy observations/actions in motor coordinates."""

    deployment_config: str = "deploy/amp_motor_flat/deploy.json"
    scene: ParallelMotorAMPSceneCfg = ParallelMotorAMPSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ParallelMotorAMPObservationsCfg = ParallelMotorAMPObservationsCfg()
    actions: ParallelMotorAMPActionsCfg = ParallelMotorAMPActionsCfg()
    events: ParallelMotorAMPEventsCfg = ParallelMotorAMPEventsCfg()
    commands: ParallelMotorAMPCommandsCfg = ParallelMotorAMPCommandsCfg()
    rewards: ParallelMotorAMPRewardsCfg = ParallelMotorAMPRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        _apply_motor_deploy_gains(self)


@configclass
class ParallelAMPRoughCurriculumCfg:
    terrain_levels = CurrTerm(func=velocity_mdp.terrain_levels_vel)


@configclass
class AmpMotorRoughBaseEnvCfg(AmpMotorBaseEnvCfg):
    """Shared rough-terrain configuration for direct-motor AMP."""

    curriculum: ParallelAMPRoughCurriculumCfg = ParallelAMPRoughCurriculumCfg()
    observations: ParallelAMPRoughObservationsCfg = ParallelAMPRoughObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.terminations.terrain_out_of_bounds = DoneTerm(
            func=velocity_mdp.terrain_out_of_bounds,
            params={"distance_buffer": 3.0},
            time_out=True,
        )
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG.copy().replace(curriculum=True)
        self.scene.terrain.max_init_terrain_level = 5
        self.scene.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=1.0,
        )
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/pelvis",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
            global_world_only=True,
        )
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.events.reset_from_reference.params["xy_range"] = (-1.0, 1.0)
        self.events.reset_from_reference.params["terrain_height_sensor"] = "height_scanner"


@configclass
class AmpMotorRoughEnvCfg(AmpMotorRoughBaseEnvCfg):
    """Rough-terrain AMP with direct motor actions and motor observations."""

    deployment_config: str = "deploy/amp_motor_flat/deploy.json"
    scene: ParallelMotorAMPSceneCfg = ParallelMotorAMPSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ParallelMotorAMPRoughObservationsCfg = ParallelMotorAMPRoughObservationsCfg()
    actions: ParallelMotorAMPActionsCfg = ParallelMotorAMPActionsCfg()
    events: ParallelMotorAMPEventsCfg = ParallelMotorAMPEventsCfg()
    commands: ParallelMotorAMPCommandsCfg = ParallelMotorAMPCommandsCfg()
    rewards: ParallelMotorAMPRewardsCfg = ParallelMotorAMPRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        _apply_motor_deploy_gains(self)
        # Use one 5 ms physics step as requested; policy period remains 20 ms.
        self.sim.physics.num_substeps = 1
        # Deterministic columns give exactly half flat / half uneven patches.
        # Random uniform height levels are 1..2 cm above each patch reference.
        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            seed=42, size=(8.0, 8.0), border_width=10.0,
            num_rows=5, num_cols=10, horizontal_scale=0.1,
            vertical_scale=0.005, slope_threshold=0.75,
            curriculum=True, use_cache=False,
            sub_terrains={
                "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.5),
                "rough_1to2cm": terrain_gen.HfRandomUniformTerrainCfg(
                    proportion=0.5, noise_range=(0.01, 0.02), noise_step=0.005,
                    downsampled_scale=0.2, border_width=0.25,
                ),
            },
        )
        # Restore Isaac Lab height-scan clipping after the shared AMP obs setup.
        self.observations.critic.height_scan.clip = (-1.0, 1.0)
        # Both terrain types are available from the start; no level promotion.
        self.curriculum.terrain_levels = None
        self.scene.terrain.max_init_terrain_level = 4


