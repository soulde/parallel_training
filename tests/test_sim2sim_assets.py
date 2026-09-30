"""Regression tests for the standalone MuJoCo sim2sim assets."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

SIM2SIM = Path(__file__).parents[1] / "sim2sim"
sys.path.insert(0, str(SIM2SIM))

import mujoco_parallel_sim2sim as sim2sim  # noqa: E402


def test_sim2sim_load_policy_requires_torchscript(tmp_path):
    checkpoint = tmp_path / "training_checkpoint.pt"
    torch.save({"model_state_dict": {}}, checkpoint)

    with pytest.raises(RuntimeError, match="TorchScript"):
        sim2sim.load_policy(checkpoint)


def test_sim2sim_model_uses_separate_visual_and_collision_defaults():
    assert sim2sim.MODEL_PATH.is_file()
    model = mujoco.MjModel.from_xml_path(str(sim2sim.MODEL_PATH))

    # The source MJCF is fixed-base; build_model adds the sim2sim free root joint.
    assert model.njnt == 20
    assert model.ngeom > 30
    assert model.geom_type[0] in (mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_BOX)

    collision = [
        model.geom(i) for i in range(model.ngeom) if model.geom_contype[i] == 1 and model.geom_conaffinity[i] == 1
    ]
    assert collision
    assert all(g.type in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER) for g in collision)
    assert not any(
        model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_contype[i] == 1 for i in range(model.ngeom)
    )


def test_sim2sim_model_builds_and_observation_has_policy_shape():
    model = sim2sim.build_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    observation = sim2sim.make_observation(model, data, command=[0.0, 0.0, 0.0], action=[0.0] * 12)

    assert model.nq == 39  # free root + 16 hinges + 4 ball-joint quaternions
    assert model.nu == 12
    assert observation.shape == (45,)


def test_observation_reconstructs_virtual_ankle_from_motor_state():
    model = sim2sim.build_model()
    first = mujoco.MjData(model)
    second = mujoco.MjData(model)
    for name in sim2sim.TRAIN_JOINT_ORDER[4:6] + sim2sim.TRAIN_JOINT_ORDER[10:12]:
        first.qpos[model.joint(name).qposadr[0]] = 0.2
    first_observation = sim2sim.make_observation(model, first, [0.0, 0.0, 0.0], [0.0] * 12)
    second_observation = sim2sim.make_observation(model, second, [0.0, 0.0, 0.0], [0.0] * 12)

    np.testing.assert_allclose(first_observation, second_observation)
