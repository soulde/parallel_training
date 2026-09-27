"""Probe parallel-ankle rod closure in a deterministic one-environment PhysX scene."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence


def rod_length_errors(
    ball_centers: Sequence[Sequence[float]],
    foot_anchors: Sequence[Sequence[float]],
    rod_lengths: Sequence[float],
) -> tuple[float, ...]:
    """Return absolute geometric rod-length residuals in meters."""
    if not (len(ball_centers) == len(foot_anchors) == len(rod_lengths)):
        raise ValueError("ball centers, foot anchors, and rod lengths must have equal counts")
    errors = []
    for ball_center, foot_anchor, rod_length in zip(ball_centers, foot_anchors, rod_lengths, strict=True):
        if len(ball_center) != 3 or len(foot_anchor) != 3 or rod_length <= 0:
            raise ValueError("each endpoint must be 3D and each rod length must be positive")
        actual = math.dist(ball_center, foot_anchor)
        errors.append(abs(actual - rod_length))
    return tuple(errors)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="ParallelTraining-Velocity-Parallel")
    parser.add_argument("--seed", type=int, default=42)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(args)
    simulation_app = app.app
    try:
        import gymnasium as gym
        import omni.usd
        import torch
        from pxr import Sdf, UsdPhysics

        from isaaclab.utils.math import quat_apply

        import parallel_training.tasks.amp.config.parallel  # noqa: F401
        from parallel_training.assets.ankle_mapping import ankle_geometry
        from parallel_training.tasks.amp.config.parallel.env_cfg import VelocityEnvCfg

        torch.manual_seed(args.seed)
        env_cfg = VelocityEnvCfg()
        env_cfg.seed = args.seed
        env_cfg.scene.num_envs = 1
        env_cfg.sim.device = args.device
        env_cfg.sim.gravity = (0.0, 0.0, 0.0)
        env_cfg.scene.terrain = None
        env_cfg.events = None
        env_cfg.actions.virtual_joint_pd.virtual_joint_zero_offset_range = (0.0, 0.0)
        env_cfg.commands.base_velocity.debug_vis = False
        env = gym.make(args.task, cfg=env_cfg)
        try:
            stage = omni.usd.get_context().get_stage()
            robot = env.unwrapped.scene["robot"]
            body_ids, _ = robot.find_bodies(
                [f"{side}_ankle_rocker_{chain}_link" for side in ("left", "right") for chain in "ab"]
                + [f"{side}_ankle_roll_link" for side in ("left", "right")],
                preserve_order=True,
                as_proxy=True,
            )
            body_names = [f"{side}_ankle_rocker_{chain}_link" for side in ("left", "right") for chain in "ab"]
            body_names += [f"{side}_ankle_roll_link" for side in ("left", "right")]
            body_index = {
                name: int(index) for name, index in zip(body_names, body_ids.torch.tolist(), strict=True)
            }
            robot_path = Sdf.Path("/World/envs/env_0/Robot")
            physics_path = robot_path.AppendChild("Physics")
            local_ball_centers = {}
            local_foot_anchors = {}
            for side in ("left", "right"):
                for chain in "ab":
                    rod_joint = UsdPhysics.SphericalJoint.Get(
                        stage, physics_path.AppendChild(f"{side}_ankle_rod_{chain}_joint")
                    )
                    chain_joint = UsdPhysics.SphericalJoint.Get(
                        stage, physics_path.AppendChild(f"{side}_chain_{chain}")
                    )
                    rocker_name = f"{side}_ankle_rocker_{chain}_link"
                    rod_body_targets = (
                        rod_joint.GetBody0Rel().GetTargets(),
                        rod_joint.GetBody1Rel().GetTargets(),
                    )
                    rocker_endpoint = next(
                        (
                            endpoint
                            for endpoint, targets in enumerate(rod_body_targets)
                            if len(targets) == 1 and stage.GetPrimAtPath(targets[0]).GetName() == rocker_name
                        ),
                        None,
                    )
                    if rocker_endpoint is None:
                        raise RuntimeError(f"Could not resolve rocker endpoint for {side}_ankle_rod_{chain}_joint")
                    local_ball_centers[(side, chain)] = (
                        rod_joint.GetLocalPos0Attr() if rocker_endpoint == 0 else rod_joint.GetLocalPos1Attr()
                    ).Get()
                    local_foot_anchors[(side, chain)] = chain_joint.GetLocalPos1Attr().Get()

            def measure_errors() -> dict[str, tuple[float, float]]:
                body_pos = robot.data.body_pos_w.torch[0]
                body_quat = robot.data.body_quat_w.torch[0]
                result = {}
                for side in ("left", "right"):
                    balls, feet, lengths = [], [], []
                    geom = ankle_geometry(side, str(body_pos.device), body_pos.dtype)
                    for chain_index, chain in enumerate("ab"):
                        rocker_name = f"{side}_ankle_rocker_{chain}_link"
                        foot_name = f"{side}_ankle_roll_link"
                        rocker_idx, foot_idx = body_index[rocker_name], body_index[foot_name]
                        ball_local = torch.tensor(
                            local_ball_centers[(side, chain)], device=body_pos.device
                        )
                        ball = body_pos[rocker_idx] + quat_apply(body_quat[rocker_idx], ball_local)
                        foot = body_pos[foot_idx] + quat_apply(
                            body_quat[foot_idx],
                            torch.tensor(local_foot_anchors[(side, chain)], device=body_pos.device),
                        )
                        balls.append(ball.tolist())
                        feet.append(foot.tolist())
                        lengths.append(float(geom["rod_length_m"][chain_index]))
                    result[side] = rod_length_errors(balls, feet, lengths)
                return result

            motor_names = [f"{side}_ankle_rocker_{chain}_joint" for side in ("left", "right") for chain in "ab"]
            motor_ids, _ = robot.find_joints(motor_names, preserve_order=True, as_proxy=True)
            limit_values = robot.data.joint_pos_limits.torch[0, motor_ids.torch]

            for active_side in ("left", "right"):
                env.reset(seed=args.seed)
                reset_errors = measure_errors()
                action = torch.zeros((1, env.action_space.shape[-1]), device=robot.device)
                action[0, 4 if active_side == "left" else 10] = 0.02 / env_cfg.actions.virtual_joint_pd.scale
                obs, reward, terminated, truncated, _ = env.step(action)
                post_errors = measure_errors()
                motor_positions = robot.data.joint_pos.torch[0, motor_ids.torch]
                near_limit = bool(
                    ((motor_positions - limit_values[:, 0]) < 1e-3)
                    .logical_or((limit_values[:, 1] - motor_positions) < 1e-3)
                    .any()
                )
                finite = bool(torch.isfinite(robot.data.joint_pos.torch).all() and torch.isfinite(reward).all())
                print(
                    f"excited={active_side} reset_rod_errors_m={reset_errors} post_rod_errors_m={post_errors} "
                    f"joint_pos={robot.data.joint_pos.torch[0].tolist()} finite={finite} "
                    f"motor_near_limit={near_limit} terminated={bool(terminated.any())} "
                    f"truncated={bool(truncated.any())}"
                )
                if not finite:
                    raise RuntimeError("non-finite PhysX state or reward")
                max_reset_error = max(max(errors) for errors in reset_errors.values())
                max_post_error = max(max(errors) for errors in post_errors.values())
                if max_reset_error >= 1e-4:
                    raise RuntimeError(f"reset rod closure error {max_reset_error:.3e} m exceeds 0.1 mm")
                if max_post_error >= 1e-3:
                    raise RuntimeError(f"post-excitation rod closure error {max_post_error:.3e} m exceeds 1 mm")
                if near_limit:
                    raise RuntimeError("an ankle motor reached within 1 mrad of a position limit")
        finally:
            env.close()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
