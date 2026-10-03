"""The parallel AMP environment is configured for Newton/MJWarp directly."""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from parallel_training.tasks.amp.config.parallel.env_cfg import AmpFlatEnvCfg, serializable_uniform_noise


def test_amp_flat_env_uses_newton_baseline_settings():
    cfg = AmpFlatEnvCfg()

    assert isinstance(cfg.sim.physics, NewtonCfg)
    assert isinstance(cfg.sim.physics.solver_cfg, MJWarpSolverCfg)
    assert cfg.sim.physics.solver_cfg.iterations == 32
    assert cfg.sim.dt == 0.005
    assert cfg.decimation == 4
    assert cfg.scene.robot.init_state.joint_pos[".*"] == 0.0
    assert cfg.observations.policy.joint_pos.noise.func is serializable_uniform_noise
    assert cfg.observations.policy.joint_vel.noise.func is serializable_uniform_noise
