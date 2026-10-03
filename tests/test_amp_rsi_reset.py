"""Tests for the AMP RSI reset-event startup handshake."""

from types import SimpleNamespace

import pytest
import torch

from parallel_training.assets.ankle_mapping import actual_to_virtual_ankle, virtual_to_actual_ankle_velocity
from parallel_training.tasks.amp.config.parallel.agents.rsl_rl_ppo_cfg import AmpFlatPPORunnerCfg
from parallel_training.tasks.amp.mdp.parallel_interface import (
    MOTOR_JOINT_NAMES,
    VIRTUAL_JOINT_NAMES,
    set_articulation_joint_state,
    set_validate,
)
from parallel_training.tasks.amp.mdp.reference_state import reset_from_amp_reference


def test_amp_actor_uses_gaussian_action_distribution() -> None:
    distribution_cfg = AmpFlatPPORunnerCfg().actor.distribution_cfg

    assert distribution_cfg is not None
    assert distribution_cfg.class_name == "GaussianDistribution"
    assert distribution_cfg.init_std == 1.0


def test_amp_algorithm_config_exposes_a_separate_rsi_motion_directory() -> None:
    algorithm_cfg = AmpFlatPPORunnerCfg().algorithm

    assert hasattr(algorithm_cfg, "rsi_motion_dir")
    assert algorithm_cfg.rsi_motion_dir == ""


def test_initial_reset_without_agent_sampler_is_deferred() -> None:
    env = SimpleNamespace()

    reset_from_amp_reference(env, torch.tensor([0]), SimpleNamespace(name="robot"))

    assert env._amp_rsi_initial_reset_deferred is True


def test_later_reset_without_agent_sampler_still_fails() -> None:
    env = SimpleNamespace(_amp_rsi_initial_reset_deferred=True)

    with pytest.raises(RuntimeError, match="agent.sample_rsi"):
        reset_from_amp_reference(env, torch.tensor([0]), SimpleNamespace(name="robot"))


def test_rsi_reset_writes_motor_angles_and_rates_matching_virtual_ankles() -> None:
    class Robot:
        def __init__(self):
            self.writes = []

        def find_joints(self, names, **kwargs):
            return (SimpleNamespace(torch=torch.tensor([joint_names.index(name) for name in names])), None)

        def write_root_pose_to_sim_index(self, **kwargs):
            pass

        def write_root_link_velocity_to_sim_index(self, **kwargs):
            pass

        def write_joint_position_to_sim_index(self, **kwargs):
            self.writes.append(("position", kwargs["joint_ids"], kwargs["position"]))

        def write_joint_velocity_to_sim_index(self, **kwargs):
            self.writes.append(("velocity", kwargs["joint_ids"], kwargs["velocity"]))

    joint_names = list(VIRTUAL_JOINT_NAMES + MOTOR_JOINT_NAMES)
    motor_pos = torch.tensor([[0.08, -0.06, -0.1, 0.12]])
    joint_pos = torch.zeros(1, 12)
    joint_pos[:, 4:6] = actual_to_virtual_ankle(motor_pos[:, :2], side="left").float()
    joint_pos[:, 10:12] = actual_to_virtual_ankle(motor_pos[:, 2:], side="right").float()
    joint_vel = torch.zeros_like(joint_pos)
    joint_vel[:, 4:6] = torch.tensor([[0.2, -0.1]])
    joint_vel[:, 10:12] = torch.tensor([[-0.15, 0.3]])
    reference = {
        "root_pos": torch.tensor([[0.0, 0.0, 0.8]]),
        "root_quat_xyzw": torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        "root_lin_vel": torch.zeros(1, 3),
        "root_ang_vel": torch.zeros(1, 3),
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "motor_joint_pos": motor_pos,
        "motor_joint_vel": torch.cat(
            [
                virtual_to_actual_ankle_velocity(
                    joint_pos[:, start : start + 2], joint_vel[:, start : start + 2], side=side
                )
                for start, side in ((4, "left"), (10, "right"))
            ],
            dim=-1,
        ),
    }

    class MotionDataset:
        joint_names = list(VIRTUAL_JOINT_NAMES)
        motions = [{"joint_pos": joint_pos.repeat(2, 1), "joint_vel": joint_vel.repeat(2, 1)}]

        def set_validate(self, mask, reference_state_fields=None):
            self.validation_mask = mask
            self.reference_state_fields = reference_state_fields

    motion_dataset = MotionDataset()
    robot = Robot()

    class Scene:
        env_origins = torch.zeros(1, 3)

        def __getitem__(self, name):
            assert name == "robot"
            return robot

    env = SimpleNamespace(
        device="cpu",
        scene=Scene(),
        _amp_rsi_sampler=lambda _: reference,
        _amp_rsi_motion_dataset=motion_dataset,
    )

    reset_from_amp_reference(env, torch.tensor([0]), SimpleNamespace(name="robot"))

    motor_position_write = next(
        write for write in robot.writes if write[0] == "position" and write[1].tolist() == [12, 13, 14, 15]
    )
    torch.testing.assert_close(motor_position_write[2], motor_pos, atol=1e-5, rtol=1e-5)
    motor_velocity_write = next(
        write for write in robot.writes if write[0] == "velocity" and write[1].tolist() == [12, 13, 14, 15]
    )
    assert torch.isfinite(motor_velocity_write[2]).all()
    assert motion_dataset.validation_mask.tolist() == [True]
    assert set(motion_dataset.reference_state_fields) == {"motor_joint_pos", "motor_joint_vel"}


def test_generic_joint_state_setter_writes_named_direct_joint_subset() -> None:
    class Robot:
        def find_joints(self, names, **kwargs):
            return (SimpleNamespace(torch=torch.tensor([joint_catalog.index(name) for name in names])), None)

        def write_joint_position_to_sim_index(self, **kwargs):
            self.position_write = kwargs

        def write_joint_velocity_to_sim_index(self, **kwargs):
            self.velocity_write = kwargs

    joint_catalog = ["joint_a", "joint_b", "joint_c"]
    robot = Robot()
    positions = torch.tensor([[0.1, -0.2]])
    velocities = torch.tensor([[0.3, -0.4]])
    env_ids = torch.tensor([7])

    set_articulation_joint_state(robot, ("joint_c", "joint_a"), positions, velocities, env_ids)

    assert robot.position_write["joint_ids"].tolist() == [2, 0]
    assert robot.position_write["env_ids"].tolist() == [7]
    torch.testing.assert_close(robot.position_write["position"], positions)
    torch.testing.assert_close(robot.velocity_write["velocity"], velocities)


def test_set_validate_builds_transition_mask_from_consecutive_feasible_frames() -> None:
    joint_positions = torch.zeros(4, len(VIRTUAL_JOINT_NAMES))
    joint_velocities = torch.zeros_like(joint_positions)
    joint_positions[1, 5] = 0.5  # Outside the configured left ankle-roll limit.

    class Dataset:
        joint_names = list(VIRTUAL_JOINT_NAMES)
        motions = [{"joint_pos": joint_positions, "joint_vel": joint_velocities}]

        def set_validate(self, mask, reference_state_fields=None):
            self.validation_mask = mask

    dataset = Dataset()

    set_validate(dataset)

    assert dataset.validation_mask.tolist() == [False, False, True]
