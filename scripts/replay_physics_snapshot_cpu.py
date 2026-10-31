"""Replay captured MuJoCo states using the matching randomized CPU model."""
import argparse
from pathlib import Path
import mujoco
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("snapshot", type=Path)
parser.add_argument("--warp", action="store_true")
parser.add_argument("--full-gpu-model", action="store_true")
parser.add_argument("--nworld", type=int, default=1)
parser.add_argument("--solver", choices=("newton", "cg"))
parser.add_argument("--ball-armature", type=float)
args = parser.parse_args()
data = np.load(args.snapshot)
for index, env_id in enumerate(data["env_ids"]):
    model = mujoco.MjModel.from_binary_path(str(args.snapshot.parent / "physics_template.mjb"))
    if args.solver:
        model.opt.solver = mujoco.mjtSolver.mjSOL_CG if args.solver == "cg" else mujoco.mjtSolver.mjSOL_NEWTON
    for key in data.files:
        if key.startswith("mj_model_"):
            name = key.removeprefix("mj_model_")
            target = getattr(model, name)
            value = data[key][index]
            if target.shape != value.shape:
                raise ValueError(f"Model field shape mismatch: {name}: {target.shape} vs {value.shape}")
            target[:] = value
    state = mujoco.MjData(model)
    if args.ball_armature is not None:
        for joint in range(model.njnt):
            if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_BALL:
                start = model.jnt_dofadr[joint]
                model.dof_armature[start:start + 3] = args.ball_armature
    mujoco.mj_setConst(model, state)
    model.opt.timestep = 0.005
    for before, after in (("history0", "history1"), ("history1", "before"), ("before", "after")):
        mujoco.mj_resetData(model, state)
        state.qpos[:] = data[before + "_mj_qpos"][env_id]
        state.qvel[:] = data[before + "_mj_qvel"][env_id]
        state.qacc_warmstart[:] = data[before + "_mj_qacc_warmstart"][env_id]
        state.ctrl[:] = data[after + "_mj_ctrl"][env_id]
        for name in ("qfrc_applied", "xfrc_applied"):
            key = after + "_mj_" + name
            if key in data:
                getattr(state, name)[:] = data[key][env_id]
        mujoco.mj_forward(model, state)
        mass = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, state, mass)
        if state.efc_J.size == state.nefc * model.nv:
            jac = state.efc_J.reshape(state.nefc, model.nv)
        else:
            jac = np.zeros((state.nefc, model.nv))
            for row in range(state.nefc):
                start = state.efc_J_rowadr[row]
                stop = start + state.efc_J_rownnz[row]
                jac[row, state.efc_J_colind[start:stop]] = state.efc_J[start:stop]
        hessian = mass + jac.T @ (state.efc_D[:, None] * jac)
        eigenvalues, eigenvectors = np.linalg.eigh(mass)
        float32_mass = mass.astype(np.float32)
        try:
            np.linalg.cholesky(float32_mass)
            float32_cholesky = True
        except np.linalg.LinAlgError:
            float32_cholesky = False
        exact_acceleration = np.linalg.solve(mass, state.qfrc_smooth)
        single_acceleration = np.linalg.solve(float32_mass, state.qfrc_smooth.astype(np.float32))
        modes = sorted(((abs(eigenvectors[i, 0]), mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.dof_jntid[i]))) for i in range(model.nv)), reverse=True)[:3]
        print({"step": before, "mass_condition": float(np.linalg.cond(mass)),
               "constraint_hessian_condition": float(np.linalg.cond(hessian)), "minimum_inertia": float(eigenvalues[0]), "minimum_inertia_mode": modes,
               "float32_mass_cholesky": float32_cholesky,
               "float32_smooth_acceleration_error": float(np.max(np.abs(single_acceleration - exact_acceleration)))}, flush=True)
        if args.warp:
            import mujoco_warp as mjw
            import warp as wp
            wp.set_device("cuda:0")
            gpu_model = mjw.put_model(model)
            if args.full_gpu_model:
                for key in data.files:
                    if key.startswith("gpu_model_"):
                        name = key.removeprefix("gpu_model_")
                        target = getattr(gpu_model, name)
                        value = data[key][index:index + 1]
                        if target.numpy().shape != value.shape:
                            raise ValueError(f"GPU field mismatch: {name}: {target.numpy().shape} vs {value.shape}")
                        target.assign(value)
            gpu_state = mjw.put_data(model, state, nworld=args.nworld, njmax=1200, nconmax=256)
            mjw.step(gpu_model, gpu_state)
            gpu_velocity = gpu_state.qvel.numpy()[0]
            print({"step": before + "->" + after, "standalone_warp_speed": float(np.max(np.abs(gpu_velocity))),
                   "standalone_warp_finite": bool(np.isfinite(gpu_velocity).all())}, flush=True)
        mujoco.mj_step(model, state)
        expected = data[after + "_mj_qvel"][env_id]
        print({"env": int(env_id), "step": before + "->" + after,
               "input_max_speed": float(np.max(np.abs(data[before + "_mj_qvel"][env_id]))),
               "cpu_max_speed": float(np.max(np.abs(state.qvel))),
               "warp_max_speed": float(np.max(np.abs(expected))),
               "cpu_finite": bool(np.isfinite(state.qvel).all()),
               "max_velocity_difference": float(np.max(np.abs(state.qvel - expected)))}, flush=True)
