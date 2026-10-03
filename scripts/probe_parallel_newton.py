"""Small Isaac Lab Newton/MJWarp import and full-state reset diagnostic."""

# ruff: noqa: E402

import argparse

import torch
import warp as wp

from parallel_training.assets.newton_runtime import register_importer_schemas

register_importer_schemas()

from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.sim.spawners.from_files.from_files import spawn_from_mjcf
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonManager

from parallel_training.assets.parallel import PARALLEL_ROBOT_CFG
from parallel_training.tasks.amp.mdp.parallel_interface import (
    MOTOR_JOINT_NAMES,
    VIRTUAL_JOINT_NAMES,
    _joint_tensor,
    set_articulation_joint_state,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--dynamic", action="store_true")
    args = parser.parse_args()
    robot_cfg = PARALLEL_ROBOT_CFG.copy()
    robot_cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    robot_cfg.spawn.func = spawn_from_mjcf
    robot_cfg.spawn.articulation_props = None
    robot_cfg.spawn.force_usd_conversion = True
    robot_cfg.init_state.joint_pos = {".*": 0.0}

    @configclass
    class ProbeSceneCfg(InteractiveSceneCfg):
        robot = robot_cfg

    scene_cfg = ProbeSceneCfg(num_envs=4, env_spacing=2.5)
    sim_cfg = SimulationCfg(
        dt=args.dt, device="cuda:0", gravity=(0.0, 0.0, 0.0),
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(iterations=100, integrator="implicitfast")),
    )
    with launch_simulation(sim_cfg, {"headless": True}):
        sim = SimulationContext(sim_cfg)
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        robot = scene["robot"]
        solver = NewtonManager._solver
        mj = solver.mj_model
        print(f"[Newton probe] solver={type(solver).__name__} neq={mj.neq} nv={mj.nv} "
              f"dt={args.dt} joints={robot.joint_names}", flush=True)
        if mj.neq < 4:
            raise RuntimeError("The four source closed-chain constraints were not preserved")
        # Diagnostic-only native coordinate snapshot: ball joints have four qpos
        # components but three velocity DOFs. The generic scalar joint writer is
        # not a full-coordinate setter for this model.
        initial_q = wp.clone(NewtonManager.get_state_0().joint_q)
        initial_qd = wp.clone(NewtonManager.get_state_0().joint_qd)
        for step in range(args.steps):
            if step in (0, args.steps // 2):
                state = NewtonManager.get_state_0()
                wp.copy(state.joint_q, initial_q)
                wp.copy(state.joint_qd, initial_qd)
                robot.data._reset_pose()
                robot.data._reset_velocity()
                scene.reset()
                if args.dynamic:
                    set_articulation_joint_state(
                        robot, VIRTUAL_JOINT_NAMES,
                        torch.zeros((4, 12), device=robot.device),
                        torch.zeros((4, 12), device=robot.device),
                        torch.arange(4, device=robot.device),
                    )
                    if _joint_tensor(robot, VIRTUAL_JOINT_NAMES, "joint_pos").abs().max() > 1e-6:
                        raise RuntimeError("Named joint reset readback mismatch")
                print(f"[Newton probe] full reset step={step}", flush=True)
            if args.dynamic:
                motor_ids = robot.find_joints(list(MOTOR_JOINT_NAMES), preserve_order=True, as_proxy=True)[0].torch
                efforts = torch.full((4, 4), 0.1 * (-1 if step % 40 < 20 else 1), device=robot.device)
                robot.set_joint_effort_target_index(target=efforts, joint_ids=motor_ids)
            scene.write_data_to_sim()
            sim.step()
            scene.update(args.dt)
            for field in ("joint_pos", "joint_vel", "root_pos_w"):
                if not torch.isfinite(getattr(robot.data, field).torch).all():
                    raise RuntimeError(f"Nonfinite {field} at step {step}")
        print(f"[Newton probe] PASS steps={args.steps} max_joint_vel="
              f"{robot.data.joint_vel.torch.abs().max().item():.6e}", flush=True)


if __name__ == "__main__":
    main()
