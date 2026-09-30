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
    parser.add_argument("--pitch-delta", type=float, default=0.02)
    parser.add_argument("--disable-self-collision", action="store_true")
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
        "reset_from_reference",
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
        import warp as wp
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        from isaaclab.utils.math import quat_apply

        import parallel_training.tasks.amp.config.parallel  # noqa: F401
        from parallel_training.assets.ankle_mapping import ankle_geometry
        from parallel_training.tasks.amp.config.parallel.env_cfg import VelocityEnvCfg
        from parallel_training.tasks.amp.mdp.parallel_interface import VIRTUAL_JOINT_NAMES

        torch.manual_seed(args.seed)
        env_cfg = VelocityEnvCfg()
        configure_probe_env(env_cfg, seed=args.seed, device=args.device)
        if args.disable_self_collision:
            env_cfg.scene.robot.spawn.self_collision = False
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
                        or rod_joint.GetExcludeFromArticulationAttr().Get() is not False
                    ):
                        raise RuntimeError(f"Invalid articulation rod spherical joint {rod_joint.GetPath()}")

                    chain_name = f"{side}_chain_{chain}"
                    chain_joint = spherical_joint(chain_name)
                    if chain_joint.GetExcludeFromArticulationAttr().Get() is not True:
                        raise RuntimeError(f"Loop closure joint {chain_joint.GetPath()} must be excluded")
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
            local_rod_anchors = {}
            rod_views = {}
            rod_paths = {}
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
                    rod_endpoint = 1 - rocker_endpoint
                    local_rod_anchors[(side, chain)] = (
                        (rod_joint.GetLocalPos0Attr() if rod_endpoint == 0 else rod_joint.GetLocalPos1Attr()).Get(),
                        chain_joint.GetLocalPos0Attr().Get(),
                    )
                    rod_path = rod_body_targets[rod_endpoint][0]
                    rod_paths[(side, chain)] = rod_path
                    rod_views[(side, chain)] = robot._physics_sim_view.create_rigid_body_view(str(rod_path))
                    if rod_views[(side, chain)].count != 1:
                        raise RuntimeError(f"Expected one PhysX rigid body for {rod_path}")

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

            def measure_joint_anchor_errors() -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
                body_pos = robot.data.body_pos_w.torch[0]
                body_quat = robot.data.body_quat_w.torch[0]
                result = {}
                for side in ("left", "right"):
                    chain_errors = []
                    for chain in "ab":
                        rocker_idx = body_index[f"{side}_ankle_rocker_{chain}_link"]
                        foot_idx = body_index[f"{side}_ankle_roll_link"]
                        rod_pose = wp.to_torch(rod_views[(side, chain)].get_transforms())[0]
                        rod_pos = rod_pose[:3]
                        rod_quat_xyzw = rod_pose[3:7]
                        rocker_anchor = body_pos[rocker_idx] + quat_apply(
                            body_quat[rocker_idx],
                            torch.tensor(local_ball_centers[(side, chain)], device=body_pos.device),
                        )
                        foot_anchor = body_pos[foot_idx] + quat_apply(
                            body_quat[foot_idx],
                            torch.tensor(local_foot_anchors[(side, chain)], device=body_pos.device),
                        )
                        rod_anchors = [
                            rod_pos + quat_apply(
                                rod_quat_xyzw,
                                torch.tensor(local_anchor, device=body_pos.device),
                            )
                            for local_anchor in local_rod_anchors[(side, chain)]
                        ]
                        chain_errors.append(
                            (
                                float(torch.linalg.vector_norm(rod_anchors[0] - rocker_anchor)),
                                float(torch.linalg.vector_norm(rod_anchors[1] - foot_anchor)),
                            )
                        )
                    result[side] = tuple(chain_errors)
                return result

            motor_names = [f"{side}_ankle_rocker_{chain}_joint" for side in ("left", "right") for chain in "ab"]
            motor_ids, _ = robot.find_joints(motor_names, preserve_order=True, as_proxy=True)
            limit_values = robot.data.joint_pos_limits.torch[0, motor_ids.torch]
            pitch_ids, _ = robot.find_joints(
                ["left_ankle_pitch_joint", "right_ankle_pitch_joint"], preserve_order=True, as_proxy=True
            )
            virtual_ids, _ = robot.find_joints(
                list(VIRTUAL_JOINT_NAMES), preserve_order=True, as_proxy=True
            )
            if abs(env_cfg.sim.dt * env_cfg.decimation - 0.02) > 1e-12:
                raise RuntimeError("probe configuration must simulate exactly 20 ms per action")

            def reset_default_articulation_state() -> None:
                env.reset(seed=args.seed)
                default_root_pose = robot.data.default_root_pose.torch.clone()
                default_root_pose[:, :3] += env.unwrapped.scene.env_origins
                robot.write_root_pose_to_sim_index(root_pose=default_root_pose)
                robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
                robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
                robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
                env.unwrapped.scene.write_data_to_sim()
                env.unwrapped.sim.forward()

            failures = []
            for active_side in (args.side,):
                # This probe disables reset events to avoid randomization. Isaac Lab's
                # articulation init_state is not applied by env.reset() on its own,
                # so explicitly restore the deterministic configured state here.
                reset_default_articulation_state()
                print(f"[probe] articulation_reset_anchor_errors_m={measure_joint_anchor_errors()}", flush=True)
                print(
                    f"[probe] configured_default_joint_pos={robot.data.default_joint_pos.torch[0].tolist()} "
                    f"applied_joint_pos={robot.data.joint_pos.torch[0].tolist()}",
                    flush=True,
                )
                reset_errors = measure_errors()
                reset_anchor_errors = measure_joint_anchor_errors()
                max_anchor_error = max(
                    error for side_errors in reset_anchor_errors.values() for chain in side_errors for error in chain
                )
                if max_anchor_error >= 1e-4:
                    raise RuntimeError(f"Rod loop joints are open after reset: {reset_anchor_errors}")
                sample_rod_pose = wp.to_torch(rod_views[("left", "a")].get_transforms())[0].tolist()
                authored_rod_xform = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(rod_paths[("left", "a")]))
                authored_rod_pos = authored_rod_xform.ExtractTranslation()
                authored_rod_quat = authored_rod_xform.ExtractRotationQuat()
                print(
                    f"[probe] left_a_rod_physx_pose_xyzw={sample_rod_pose} "
                    f"usd_authored_pos={tuple(authored_rod_pos)} "
                    f"usd_authored_quat_wxyz={(authored_rod_quat.GetReal(), *authored_rod_quat.GetImaginary())} "
                    f"rod_anchor_local={local_rod_anchors[('left', 'a')]} "
                    f"foot_anchor_local={local_foot_anchors[('left', 'a')]} ",
                    flush=True,
                )
                # The action is a position target for every virtual DOF, not a
                # torque/velocity command. Hold the other 11 DOFs at their current
                # positions so this is genuinely an isolated ankle-pitch step.
                hold_action = robot.data.joint_pos.torch[0, virtual_ids.torch].clone().unsqueeze(0)
                hold_action /= env_cfg.actions.virtual_joint_pd.scale
                action = hold_action.clone()
                action_index = 4 if active_side == "left" else 10
                action[0, action_index] += args.pitch_delta / env_cfg.actions.virtual_joint_pd.scale
                expected_changed = 1 if args.pitch_delta else 0
                if int(torch.count_nonzero(action - hold_action)) != expected_changed:
                    raise RuntimeError("ankle-pitch excitation must command exactly one virtual joint")
                pitch_before = robot.data.joint_pos.torch[0, pitch_ids.torch].clone()
                _, reward, terminated, truncated, _ = env.step(action)
                post_errors = measure_errors()
                post_anchor_errors = measure_joint_anchor_errors()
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
                    f"reset_anchor_errors_m={reset_anchor_errors} post_anchor_errors_m={post_anchor_errors} "
                    f"pitch_target_rad={args.pitch_delta} pitch_delta_rad={pitch_delta} "
                    f"motor_torque_nm={motor_torque.tolist()} "
                    f"joint_pos={robot.data.joint_pos.torch[0].tolist()} finite={finite} "
                    f"motor_near_limit={near_limit} terminated={bool(terminated.any())} "
                    f"truncated={bool(truncated.any())}"
                )
                if not finite:
                    raise RuntimeError("non-finite PhysX state or reward")
                if args.pitch_delta and abs(pitch_delta[active_pitch_index]) < 1e-7:
                    raise RuntimeError(f"{active_side} ankle pitch did not respond to its isolated target")
                if args.pitch_delta and float(active_motor_torque.abs().max()) < 1e-4:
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
                reset_default_articulation_state()
                repeat_reset_anchor_errors = measure_joint_anchor_errors()
                max_repeat_error = max(
                    error
                    for side_errors in repeat_reset_anchor_errors.values()
                    for chain in side_errors
                    for error in chain
                )
                print(
                    f"[probe] repeat_reset_anchor_errors_m={repeat_reset_anchor_errors} "
                    f"max={max_repeat_error:.9e}",
                    flush=True,
                )
                if max_repeat_error >= 1e-4:
                    failures.append(f"{active_side}: repeat reset joint anchor error {max_repeat_error:.3e} m")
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
