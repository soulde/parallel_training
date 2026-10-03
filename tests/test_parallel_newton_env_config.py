"""The parallel AMP environment is configured for Newton/MJWarp directly."""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from parallel_training.tasks.amp.config.parallel.env_cfg import AmpFlatEnvCfg, serializable_uniform_noise
from parallel_training.tasks.amp.config.parallel.agents.rsl_rl_ppo_cfg import AmpFlatPPORunnerCfg


def test_amp_flat_env_uses_newton_baseline_settings():
    cfg = AmpFlatEnvCfg()

    assert isinstance(cfg.sim.physics, NewtonCfg)
    assert isinstance(cfg.sim.physics.solver_cfg, MJWarpSolverCfg)
    assert cfg.sim.physics.solver_cfg.iterations == 32
    assert cfg.sim.physics.solver_cfg.njmax == 1000
    assert cfg.sim.dt == 0.005
    assert cfg.decimation == 4
    assert cfg.scene.robot.init_state.joint_pos[".*"] == 0.0
    assert cfg.observations.policy.joint_pos.noise.func is serializable_uniform_noise
    assert cfg.observations.policy.joint_vel.noise.func is serializable_uniform_noise


def test_variable_dof_amp_and_rsi_contracts_match_configured_bodies():
    env = AmpFlatEnvCfg()
    algorithm = AmpFlatPPORunnerCfg().algorithm
    assert algorithm.motion_dataset_format == "variable_dof"
    assert set(algorithm.joint_names) < set(algorithm.rsi_joint_names)
    assert len(algorithm.rsi_joint_names) == 20
    params = env.observations.amp.motion_features.params
    assert tuple(algorithm.key_body_names) == params["key_body_names"]
    assert not params.get("marker_site_names")
