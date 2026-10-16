"""Run the standard Isaac Lab RSL-RL trainer with Newton setup and diagnostics."""

from __future__ import annotations

import os
import sys
from importlib.metadata import entry_points
from typing import Any

from .cli import adapt_runner_args


def _install_nan_diagnostics() -> None:
    import rsl_rl.utils as rsl_utils
    import torch
    from rsl_rl.algorithms.ppo import PPO

    debug_state: dict[str, Any] = {"action": None, "policy_obs": None, "distribution": None}
    original_act = PPO.act
    original_check_nan = rsl_utils.check_nan

    def act_with_diagnostics(self, obs):
        actions = original_act(self, obs)
        debug_state["action"] = actions.detach()
        debug_state["policy_obs"] = obs["policy"].detach().clone()
        params = getattr(self.actor, "output_distribution_params", ())
        debug_state["distribution"] = tuple(value.detach() for value in params)
        return actions

    def check_nan_with_diagnostics(observations, rewards, dones):
        for group, tensor in observations.items():
            bad = torch.isnan(tensor)
            if bad.any():
                bad_rows, bad_columns = bad.nonzero(as_tuple=True)
                bad_env_ids = bad_rows.unique()
                action = debug_state["action"]
                policy_obs = debug_state["policy_obs"]
                distribution = debug_state["distribution"]
                action_info = None
                if action is not None:
                    action_info = {
                        int(env_id): action[env_id].detach().cpu().tolist()
                        for env_id in bad_env_ids[:8].tolist()
                    }
                obs_info = None
                if policy_obs is not None:
                    obs_info = {
                        int(env_id): policy_obs[env_id].detach().cpu().tolist()
                        for env_id in bad_env_ids[:8].tolist()
                    }
                distribution_info = None
                if distribution:
                    distribution_info = [
                        {
                            int(env_id): value[env_id].detach().cpu().tolist()
                            for env_id in bad_env_ids[:8].tolist()
                        }
                        for value in distribution
                    ]
                print(
                    f"[NaN diagnostic] group={group} shape={tuple(tensor.shape)} "
                    f"env_ids={bad_env_ids[:16].cpu().tolist()} "
                    f"nan_columns={bad_columns.unique().cpu().tolist()} "
                    f"done_values={dones[bad_env_ids[:8]].detach().cpu().tolist()} "
                    f"pre_step_policy_obs={obs_info} last_actions={action_info} "
                    f"action_distribution_params={distribution_info}",
                    flush=True,
                )
                break
        original_check_nan(observations, rewards, dones)

    PPO.act = act_with_diagnostics
    rsl_utils.check_nan = check_nan_with_diagnostics


def main() -> None:
    backend_args, pause_rendering = adapt_runner_args(sys.argv[1:], mode="train")
    from parallel_asset.newton_runtime import register_importer_schemas

    register_importer_schemas()
    if os.environ.get("PARALLEL_AMP_COORDINATE_FRAME", "world") == "heading":
        from parallel_training.amp_heading_frame import install_heading_motion_features

        install_heading_motion_features()
    if pause_rendering:
        from .visualization import start_viser_rendering_paused

        start_viser_rendering_paused()
    if os.environ.get("PARALLEL_DEBUG_NAN") == "1":
        _install_nan_diagnostics()
    for task_package in entry_points(group="isaaclab.tasks"):
        task_package.load()
    from isaaclab_rl.entrypoints.backends.train_rsl_rl import run

    run(backend_args)


if __name__ == "__main__":
    main()
