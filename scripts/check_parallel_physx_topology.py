"""Probe parallel-ankle rod closure in a deterministic one-environment PhysX scene."""

from __future__ import annotations

import argparse
import math
import traceback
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
        if (
            len(ball_center) != 3
            or len(foot_anchor) != 3
            or not math.isfinite(rod_length)
            or rod_length <= 0
            or not all(math.isfinite(value) for value in (*ball_center, *foot_anchor))
        ):
            raise ValueError("each endpoint must be 3D and each rod length must be positive")
        actual = math.dist(ball_center, foot_anchor)
        errors.append(abs(actual - rod_length))
    return tuple(errors)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="ParallelTraining-Velocity-Parallel")
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def configure_probe_env(env_cfg, *, seed: int, device: str) -> None:
    """Keep manager configuration valid while removing stochastic scene events."""
    env_cfg.seed = seed
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = device
    env_cfg.sim.gravity = (0.0, 0.0, 0.0)
    env_cfg.scene.terrain = None
    for name in (
        "randomize_contact_material",
        "randomize_base_mass",
        "randomize_link_mass",
        "randomize_base_com",
        "reset_base",
        "reset_joints",
        "push_robot",
    ):
        setattr(env_cfg.events, name, None)
    env_cfg.actions.virtual_joint_pd.virtual_joint_zero_offset_range = (0.0, 0.0)
    env_cfg.commands.base_velocity.debug_vis = False


def main() -> None:
    args = _parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(args)
    simulation_app = app.app
    exit_code = 0
    try:
        import gymnasium as gym
        import omni.usd
        import torch
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        from isaaclab.utils.math import quat_apply

        import parallel_training.tasks.amp.config.parallel  # noqa: F401
        from parallel_training.assets.ankle_mapping import ankle_geometry
        from parallel_training.tasks.amp.config.parallel.env_cfg import VelocityEnvCfg

        torch.manual_seed(args.seed)
        env_cfg = VelocityEnvCfg()
        configure_probe_env(env_cfg, seed=args.seed, device=args.device)
        print("[probe] creating environment", flush=True)
        env = gym.make(args.task, cfg=env_cfg)
        print("[probe] environment created", flush=True)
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
            robot_prim = stage.GetPrimAtPath(robot_path)

            def named_prim(name: str):
                matches = [prim for prim in Usd.PrimRange(robot_prim) if prim.GetName() == name]
                if len(matches) != 1:
                    raise RuntimeError(f"Expected one spawned prim named {name}, found {len(matches)}")
                return matches[0]

            def spherical_joint(name: str):
                prim = named_prim(name)
                if prim.GetTypeName() != "PhysicsSphericalJoint":
                    raise RuntimeError(f"Spawned prim {prim.GetPath()} is not a spherical joint")
                return UsdPhysics.SphericalJoint(prim)

            def owning_body(prim):
                while prim and prim.GetPath().HasPrefix(robot_path):
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        return prim
                    if prim == robot_prim:
                        break
                    prim = prim.GetParent()
                raise RuntimeError(f"No owning rigid body for site {prim.GetPath() if prim else '<invalid>'}")

            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            for side in ("left", "right"):
                for chain in "ab":
                    rod_name = f"{side}_ankle_rod_{chain}_link"
                    rocker_name = f"{side}_ankle_rocker_{chain}_link"
                    rod_joint = spherical_joint(f"{side}_ankle_rod_{chain}_joint")
                    rod_targets = [
                        stage.GetPrimAtPath(target)
                        for relation in (rod_joint.GetBody0Rel(), rod_joint.GetBody1Rel())
                        for target in relation.GetTargets()
                    ]
                    if (
                        len(rod_targets) != 2
                        or {prim.GetName() for prim in rod_targets} != {rocker_name, rod_name}
                        or any(not prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in rod_targets)
                        or rod_joint.GetExcludeFromArticulationAttr().Get() is not True
                    ):
                        raise RuntimeError(f"Invalid detached rod spherical joint {rod_joint.GetPath()}")

                    chain_name = f"{side}_chain_{chain}"
                    chain_joint = spherical_joint(chain_name)
                    sites = (named_prim(f"{chain_name}_a_site"), named_prim(f"{chain_name}_b_site"))
                    for endpoint, site in enumerate(sites):
                        targets = (
                            chain_joint.GetBody0Rel().GetTargets()
                            if endpoint == 0
                            else chain_joint.GetBody1Rel().GetTargets()
                        )
                        body = owning_body(site)
                        if len(targets) != 1 or targets[0] != body.GetPath():
                            raise RuntimeError(f"{chain_name} endpoint {endpoint} does not target its site owner")
                        local_attr = (
                            chain_joint.GetLocalPos0Attr()
                            if endpoint == 0
                            else chain_joint.GetLocalPos1Attr()
                        )
                        anchor_world = cache.GetLocalToWorldTransform(body).Transform(Gf.Vec3d(*local_attr.Get()))
                        site_world = cache.GetLocalToWorldTransform(site).Transform(Gf.Vec3d(0.0))
                        if (anchor_world - site_world).GetLength() >= 1e-5:
                            raise RuntimeError(f"{chain_name} endpoint {endpoint} anchor differs from its MJCF site")
                    rocker_endpoint = 0 if rod_targets[0].GetName() == rocker_name else 1
                    ball_local = (
                        rod_joint.GetLocalPos0Attr() if rocker_endpoint == 0 else rod_joint.GetLocalPos1Attr()
                    ).Get()
                    ball_world = cache.GetLocalToWorldTransform(rod_targets[rocker_endpoint]).Transform(
                        Gf.Vec3d(*ball_local)
                    )
                    foot_body = owning_body(sites[1])
                    foot_local = chain_joint.GetLocalPos1Attr().Get()
                    foot_world = cache.GetLocalToWorldTransform(foot_body).Transform(Gf.Vec3d(*foot_local))
                    target_length = float(
                        ankle_geometry(side, "cpu", torch.float64)["rod_length_m"][0 if chain == "a" else 1]
                    )
                    authored_error = abs((ball_world - foot_world).GetLength() - target_length)
                    print(f"[probe] authored_rod_error_m {side}_{chain}={authored_error:.9e}", flush=True)
            print("[probe] spawned USD topology verified", flush=True)

            local_ball_centers = {}
            local_foot_anchors = {}
            for side in ("left", "right"):
                for chain in "ab":
                    rod_joint = spherical_joint(f"{side}_ankle_rod_{chain}_joint")
                    chain_joint = spherical_joint(f"{side}_chain_{chain}")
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
            pitch_ids, _ = robot.find_joints(
                ["left_ankle_pitch_joint", "right_ankle_pitch_joint"], preserve_order=True, as_proxy=True
            )
            if abs(env_cfg.sim.dt * env_cfg.decimation - 0.02) > 1e-12:
                raise RuntimeError("probe configuration must simulate exactly 20 ms per action")

            failures = []
            for active_side in (args.side,):
                env.reset(seed=args.seed)
                reset_errors = measure_errors()
                action = torch.zeros((1, env.action_space.shape[-1]), device=robot.device)
                action_index = 4 if active_side == "left" else 10
                action[0, action_index] = 0.02 / env_cfg.actions.virtual_joint_pd.scale
                if int(torch.count_nonzero(action)) != 1:
                    raise RuntimeError("ankle-pitch excitation must command exactly one virtual joint")
                pitch_before = robot.data.joint_pos.torch[0, pitch_ids.torch].clone()
                _, reward, terminated, truncated, _ = env.step(action)
                post_errors = measure_errors()
                pitch_after = robot.data.joint_pos.torch[0, pitch_ids.torch]
                pitch_delta = (pitch_after - pitch_before).tolist()
                active_pitch_index = 0 if active_side == "left" else 1
                motor_positions = robot.data.joint_pos.torch[0, motor_ids.torch]
                motor_torque = robot.data.applied_torque.torch[0, motor_ids.torch]
                active_motor_torque = motor_torque[:2] if active_side == "left" else motor_torque[2:]
                near_limit = bool(
                    ((motor_positions - limit_values[:, 0]) < 1e-3)
                    .logical_or((limit_values[:, 1] - motor_positions) < 1e-3)
                    .any()
                )
                finite = bool(torch.isfinite(robot.data.joint_pos.torch).all() and torch.isfinite(reward).all())
                print(
                    f"excited={active_side} reset_rod_errors_m={reset_errors} post_rod_errors_m={post_errors} "
                    f"pitch_target_rad=0.02 pitch_delta_rad={pitch_delta} "
                    f"motor_torque_nm={motor_torque.tolist()} "
                    f"joint_pos={robot.data.joint_pos.torch[0].tolist()} finite={finite} "
                    f"motor_near_limit={near_limit} terminated={bool(terminated.any())} "
                    f"truncated={bool(truncated.any())}"
                )
                if not finite:
                    raise RuntimeError("non-finite PhysX state or reward")
                if abs(pitch_delta[active_pitch_index]) < 1e-7:
                    raise RuntimeError(f"{active_side} ankle pitch did not respond to its isolated target")
                if float(active_motor_torque.abs().max()) < 1e-4:
                    raise RuntimeError(f"{active_side} ankle motor received no torque")
                max_reset_error = max(max(errors) for errors in reset_errors.values())
                max_post_error = max(max(errors) for errors in post_errors.values())
                if max_reset_error >= 1e-4:
                    failures.append(f"{active_side}: reset rod closure error {max_reset_error:.3e} m exceeds 0.1 mm")
                if max_post_error >= 1e-3:
                    failures.append(
                        f"{active_side}: post-excitation rod closure error {max_post_error:.3e} m exceeds 1 mm"
                    )
                if near_limit:
                    failures.append(f"{active_side}: an ankle motor reached within 1 mrad of a position limit")
            if failures:
                raise RuntimeError("; ".join(failures))
        finally:
            env.close()
    except BaseException:
        exit_code = 1
        traceback.print_exc()
        raise
    finally:
        simulation_app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
