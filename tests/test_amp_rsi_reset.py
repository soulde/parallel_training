"""Tests for the AMP RSI reset-event startup handshake."""

from types import SimpleNamespace

import pytest
import torch

from parallel_training.tasks.amp.config.parallel.agents.rsl_rl_ppo_cfg import AmpFlatPPORunnerCfg
from parallel_training.tasks.amp.mdp.reference_state import reset_from_amp_reference


def test_amp_actor_uses_gaussian_action_distribution() -> None:
    distribution_cfg = AmpFlatPPORunnerCfg().actor.distribution_cfg

    assert distribution_cfg is not None
    assert distribution_cfg.class_name == "GaussianDistribution"
    assert distribution_cfg.init_std == 1.0


def test_initial_reset_without_agent_sampler_is_deferred() -> None:
    env = SimpleNamespace()

    reset_from_amp_reference(env, torch.tensor([0]), SimpleNamespace(name="robot"))

    assert env._amp_rsi_initial_reset_deferred is True


def test_later_reset_without_agent_sampler_still_fails() -> None:
    env = SimpleNamespace(_amp_rsi_initial_reset_deferred=True)

    with pytest.raises(RuntimeError, match="agent.sample_rsi"):
        reset_from_amp_reference(env, torch.tensor([0]), SimpleNamespace(name="robot"))
