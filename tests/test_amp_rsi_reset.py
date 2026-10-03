"""Tests for the AMP RSI reset-event startup handshake."""

from types import SimpleNamespace

import pytest
import torch

from parallel_training.tasks.amp.config.parallel.agents.rsl_rl_ppo_cfg import AmpFlatPPORunnerCfg
from parallel_training.tasks.amp.mdp import parallel_interface
from parallel_training.tasks.amp.mdp.parallel_interface import (
    MOTOR_JOINT_NAMES,
    VIRTUAL_JOINT_NAMES,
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


def test_rsi_reset_writes_motor_angles_and_rates_matching_virtual_ankles(monkeypatch) -> None:
    class Robot:
        def __init__(self):
            self.writes = []

        def find_joints(self, names, **kwargs):
            return (SimpleNamespace(torch=torch.tensor([joint_names.index(name) for name in names])), None)

        def write_root_pose_to_sim_index(self, **kwargs):
            pass

        def write_root_link_velocity_to_sim_index(self, **kwargs):
            pass

        def write_joint_velocity_to_sim_index(self, **kwargs):
            self.writes.append(("velocity", kwargs["joint_ids"], kwargs["velocity"]))

    joint_names = list(VIRTUAL_JOINT_NAMES + MOTOR_JOINT_NAMES)
    motor_pos = torch.zeros((1, len(MOTOR_JOINT_NAMES)))
    joint_pos = torch.zeros(1, 12)
    joint_vel = torch.zeros_like(joint_pos)
    reference = {
        "root_pos": torch.tensor([[0.0, 0.0, 0.8]]),
        "root_quat_xyzw": torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        "root_lin_vel": torch.zeros(1, 3),
        "root_ang_vel": torch.zeros(1, 3),
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "motor_joint_pos": motor_pos,
    "motor_joint_vel": torch.zeros_like(motor_pos),
    }

    class MotionDataset:
        joint_names = list(VIRTUAL_JOINT_NAMES)
        motions = [{"joint_pos": joint_pos.repeat(2, 1), "joint_vel": joint_vel.repeat(2, 1)}]

        def set_validate(self, mask, reference_state_fields=None):
            self.validation_mask = mask
            self.reference_state_fields = reference_state_fields

    motion_dataset = MotionDataset()
    robot = Robot()
    reset_ids = []
    monkeypatch.setattr(
        parallel_interface,
        "_write_newton_joint_positions",
        lambda asset, names, values, ids: robot.writes.append(
            ("position", torch.tensor([joint_names.index(name) for name in names]), values)
        ),
    )
    monkeypatch.setattr(parallel_interface, "_reset_zero_ankle_rods", lambda _asset, ids: reset_ids.append(ids.clone()))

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
    torch.testing.assert_close(motor_velocity_write[2], torch.zeros_like(motor_pos))
    assert [ids.tolist() for ids in reset_ids] == [[0]]
    assert motion_dataset.validation_mask.tolist() == [True]
    assert set(motion_dataset.reference_state_fields) == {
        "motor_joint_pos",
        "motor_joint_vel",
        "rod_joint_pos",
        "rod_joint_vel",
    }


def test_rsi_reset_forwards_cached_rod_states_for_nonzero_expert_ankles(monkeypatch) -> None:
    joint_pos = torch.zeros((1, len(VIRTUAL_JOINT_NAMES)))
    joint_pos[0, 4] = 0.1
    joint_vel = torch.zeros_like(joint_pos)
    motor_pos = torch.zeros((1, len(MOTOR_JOINT_NAMES)))
    motor_vel = torch.zeros_like(motor_pos)
    rod_pos = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(1, 4, 1)
    rod_vel = torch.full((1, 4, 3), 0.25)
    reference = {
        "root_pos": torch.tensor([[0.0, 0.0, 0.8]]),
        "root_quat_xyzw": torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        "root_lin_vel": torch.zeros(1, 3),
        "root_ang_vel": torch.zeros(1, 3),
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "motor_joint_pos": motor_pos,
        "motor_joint_vel": motor_vel,
        "rod_joint_pos": rod_pos,
        "rod_joint_vel": rod_vel,
    }

    class Robot:
        def find_joints(self, names, **kwargs):
            return (SimpleNamespace(torch=torch.arange(len(names))), None)

        def write_root_pose_to_sim_index(self, **kwargs):
            pass

        def write_root_link_velocity_to_sim_index(self, **kwargs):
            pass

        def write_joint_velocity_to_sim_index(self, **kwargs):
            pass

    class Scene:
        env_origins = torch.zeros(1, 3)

        def __getitem__(self, name):
            assert name == "robot"
            return robot

    class MotionDataset:
        joint_names = list(VIRTUAL_JOINT_NAMES)
        motions = [{"joint_pos": torch.zeros(2, 12), "joint_vel": torch.zeros(2, 12)}]

        def set_validate(self, mask, reference_state_fields=None):
            self.validation_mask = mask

    robot = Robot()
    env = SimpleNamespace(
        device="cpu",
        scene=Scene(),
        _amp_rsi_sampler=lambda _: reference,
        _amp_rsi_motion_dataset=MotionDataset(),
    )
    written_rod_states = []
    monkeypatch.setattr(parallel_interface, "_write_newton_joint_positions", lambda *args: None)
    monkeypatch.setattr(
        parallel_interface,
        "_write_newton_rod_states",
        lambda _asset, positions, velocities, _ids: written_rod_states.append((positions, velocities)),
    )

    reset_from_amp_reference(env, torch.tensor([0]), SimpleNamespace(name="robot"))

    assert len(written_rod_states) == 1
    torch.testing.assert_close(written_rod_states[0][0], rod_pos)
    torch.testing.assert_close(written_rod_states[0][1], rod_vel)
    assert {"rod_joint_pos", "rod_joint_vel"} <= set(env._amp_rsi_last_reference)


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


def test_set_validate_discards_transitions_touching_unclosable_rod_frames(monkeypatch) -> None:
    from parallel_training.assets import mjcf_closed_chain

    positions = torch.zeros(4, len(VIRTUAL_JOINT_NAMES))
    positions[2, 0] = 0.2
    velocities = torch.zeros_like(positions)

    class Dataset:
        joint_names = list(VIRTUAL_JOINT_NAMES)
        motions = [{"joint_pos": positions, "joint_vel": velocities}]

        def set_validate(self, mask, reference_state_fields=None):
            self.validation_mask = mask
            self.reference_state_fields = reference_state_fields

    def solve(model, joint_pos, joint_vel, motor_pos, motor_vel):
        if torch.isclose(joint_pos[:, 0], torch.tensor(0.2, dtype=joint_pos.dtype)).any():
            raise RuntimeError("fixture rod closure failure")
        return torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(len(joint_pos), 4, 1), torch.zeros(
            len(joint_pos), 4, 3
        )

    monkeypatch.setattr(mjcf_closed_chain, "solve_mjcf_closed_chain_state", solve)
    dataset = Dataset()

    set_validate(dataset)

    assert dataset.validation_mask.tolist() == [True, False, False]
    assert torch.isfinite(dataset.reference_state_fields["rod_joint_pos"][0]).all()


def test_set_validate_computes_precise_motor_closure_without_changing_motion_dtype() -> None:
    from parallel_training.assets.ankle_mapping import ankle_constraint_terms

    positions = torch.zeros(3, len(VIRTUAL_JOINT_NAMES), dtype=torch.float32)
    positions[:, 4:6] = torch.tensor([0.16, -0.11])
    positions[:, 10:12] = torch.tensor([-0.13, 0.10])

    class Dataset:
        joint_names = list(VIRTUAL_JOINT_NAMES)
        motions = [{"joint_pos": positions, "joint_vel": torch.zeros_like(positions)}]

        def set_validate(self, mask, reference_state_fields=None):
            self.mask = mask
            self.fields = reference_state_fields

    dataset = Dataset()
    set_validate(dataset)
    assert dataset.mask.tolist() == [True, True]
    motors = dataset.fields["motor_joint_pos"][0]
    assert motors.dtype == positions.dtype and motors.device == positions.device
    for side, start, motor_start in (("left", 4, 0), ("right", 10, 2)):
        residual, _, _ = ankle_constraint_terms(
            motors[:, motor_start:motor_start + 2].double(), positions[:, start:start + 2].double(), side
        )
        assert residual.abs().max() < 1e-9
