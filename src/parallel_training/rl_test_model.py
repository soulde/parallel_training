"""Small actor used to smoke-test the policy observation/action contract."""

from __future__ import annotations

import torch.nn as nn


def build_test_actor(obs_dim: int, action_dim: int) -> nn.Module:
    """Build a bounded MLP actor for environment interface tests."""
    return nn.Sequential(
        nn.Linear(obs_dim, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, action_dim),
        nn.Tanh(),
    )
