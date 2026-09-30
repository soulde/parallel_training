import torch

from parallel_training.rl_test_model import build_test_actor


def test_test_actor_maps_policy_observation_to_virtual_joint_action():
    actor = build_test_actor(obs_dim=45, action_dim=12)

    actions = actor(torch.zeros(2, 45))

    assert actions.shape == (2, 12)
    assert torch.isfinite(actions).all()
    assert torch.all(actions >= -1.0)
    assert torch.all(actions <= 1.0)
