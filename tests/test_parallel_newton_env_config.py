"""The parallel AMP environment is configured for Newton/MJWarp directly."""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from parallel_training.tasks.amp.config.parallel.agents.rsl_rl_ppo_cfg import AmpMotorBasePPORunnerCfg
from parallel_training.tasks.amp.config.parallel.env_cfg import (
    AmpMotorBaseEnvCfg,
    AmpMotorFlatEnvCfg,
    serializable_uniform_noise,
)


def test_motor_task_selects_the_packaged_deployment_contract():
    assert AmpMotorFlatEnvCfg().deployment_config == "deploy/amp_motor_flat/deploy.json"


def test_amp_motor_base_uses_newton_settings():
    cfg = AmpMotorBaseEnvCfg()

    assert isinstance(cfg.sim.physics, NewtonCfg)
    assert isinstance(cfg.sim.physics.solver_cfg, MJWarpSolverCfg)
    assert cfg.sim.physics.solver_cfg.iterations == 32
    assert cfg.sim.physics.solver_cfg.njmax == 1000
    assert cfg.sim.dt == 0.005
    assert cfg.decimation == 4
    assert cfg.episode_length_s == 40.0
    assert cfg.scene.contact_forces.history_length == 1
    assert cfg.scene.robot.init_state.joint_pos[".*"] == 0.0
    assert cfg.observations.policy.joint_pos.noise.func is serializable_uniform_noise
    assert cfg.observations.policy.joint_vel.noise.func is serializable_uniform_noise
    assert cfg.observations.policy.base_ang_vel.scale is None
    assert cfg.observations.policy.joint_vel.scale is None
    assert cfg.rewards.track_lin_vel_rms.weight == -0.2
    assert cfg.rewards.track_ang_vel_rms.weight == -0.1
    assert cfg.rewards.action_rate.weight == -0.1 * 23.0 / 12.0
    assert cfg.rewards.joint_acc.weight == -2.5e-7 * 23.0 / 12.0
    assert cfg.rewards.joint_torque.weight == -1.0e-4 * 23.0 / 12.0
    assert cfg.rewards.collision.weight == -10.0
    assert cfg.terminations.torso_contact.params["threshold"] == 1.0
    assert cfg.terminations.pelvis_to_feet_height.params["height_ratio"] == 0.35
    assert cfg.events.push_robot.interval_range_s == (10.0, 15.0)
    assert cfg.events.push_robot.params["velocity_range"] == {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "z": (-0.2, 0.2),
        "roll": (-0.52, 0.52),
        "pitch": (-0.52, 0.52),
        "yaw": (-0.78, 0.78),
    }


def test_variable_dof_amp_and_rsi_contracts_match_configured_bodies():
    env = AmpMotorBaseEnvCfg()
    algorithm = AmpMotorBasePPORunnerCfg().algorithm
    assert algorithm.motion_dataset_format == "variable_dof"
    assert set(algorithm.joint_names) < set(algorithm.rsi_joint_names)
    assert len(algorithm.rsi_joint_names) == 20
    params = env.observations.amp.motion_features.params
    assert tuple(algorithm.key_body_names) == params["key_body_names"]
    assert not params.get("marker_site_names")
    assert algorithm.task_reward_scale == 0.8
    assert algorithm.style_reward_scale == 0.04
    assert algorithm.discriminator_updates == 20
    assert algorithm.amp_replay_buffer_size == 1_000_000
    assert AmpMotorBasePPORunnerCfg().clip_actions == 100.0
