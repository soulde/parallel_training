from types import SimpleNamespace

import torch

from parallel_training.tasks.amp.mdp import reference_state


def test_reset_consumes_fixed_state_and_layout_without_accessing_dataset(monkeypatch):
    writes = {}
    robot = SimpleNamespace(
        write_root_pose_to_sim_index=lambda **kw: writes.update(pose=kw["root_pose"]),
        write_root_link_velocity_to_sim_index=lambda **kw: writes.update(velocity=kw["root_velocity"]))

    class Scene:
        env_origins = torch.tensor([[10., 20., 1.]])

        def __getitem__(self, name):
            return robot

    layout = dict(joint_names=("rod", "hip"), joint_types=("ball", "hinge"),
                  joint_pos_offsets=(0, 4, 5), joint_vel_offsets=(0, 3, 4), quaternion_order="wxyz")
    state = dict(root_pos=torch.tensor([[2., 3., 0.8]]), root_quat=torch.tensor([[0.8, 0.6, 0., 0.]]),
                 root_lin_vel=torch.ones(1, 3), root_ang_vel=torch.zeros(1, 3),
                 joint_pos=torch.tensor([[0.8, 0.6, 0., 0., 0.1]]), joint_vel=torch.ones(1, 4))
    env = SimpleNamespace(device="cpu", scene=Scene(), _amp_rsi_sampler=lambda ids: state,
                          _amp_rsi_joint_layout=layout)
    monkeypatch.setattr(reference_state, "set_articulation_joint_state", lambda **kw: writes.update(joints=kw))
    reference_state.reset_from_amp_reference(env, torch.tensor([0]), SimpleNamespace(name="robot"))
    torch.testing.assert_close(writes["pose"], torch.tensor([[10., 20., 1.83, 0.6, 0., 0., 0.8]]))
    assert writes["joints"]["joint_names"] == ("rod", "hip")
    assert writes["joints"]["joint_types"] == ("ball", "hinge")
    torch.testing.assert_close(writes["joints"]["joint_positions"], state["joint_pos"])
    assert "motor_joint_positions" not in writes["joints"]
