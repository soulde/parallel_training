"""Bootstrap standalone importer schemas before the standard Isaac Lab trainer."""

import sys
import os
from importlib.metadata import entry_points

from parallel_training.assets.newton_runtime import register_importer_schemas

register_importer_schemas()

if os.environ.get("PARALLEL_DEBUG_NAN") == "1":
    import torch
    import rsl_rl.utils as rsl_utils
    from rsl_rl.algorithms.ppo import PPO

    _debug_state = {"action": None}
    _original_act = PPO.act
    _original_check_nan = rsl_utils.check_nan

    def _act_with_diagnostics(self, obs):
        actions = _original_act(self, obs)
        _debug_state["action"] = actions.detach()
        return actions

    def _check_nan_with_diagnostics(observations, rewards, dones):
        for group, tensor in observations.items():
            bad = torch.isnan(tensor)
            if bad.any():
                bad_rows, bad_columns = bad.nonzero(as_tuple=True)
                bad_env_ids = bad_rows.unique()
                action = _debug_state["action"]
                action_info = None
                if action is not None:
                    action_info = {
                        int(env_id): action[env_id].detach().cpu().tolist()
                        for env_id in bad_env_ids[:8].tolist()
                    }
                print(
                    f"[NaN diagnostic] group={group} shape={tuple(tensor.shape)} "
                    f"env_ids={bad_env_ids[:16].cpu().tolist()} "
                    f"nan_columns={bad_columns.unique().cpu().tolist()} "
                    f"done_values={dones[bad_env_ids[:8]].detach().cpu().tolist()} "
                    f"last_actions={action_info}",
                    flush=True,
                )
                break
        _original_check_nan(observations, rewards, dones)

    PPO.act = _act_with_diagnostics
    rsl_utils.check_nan = _check_nan_with_diagnostics

# Calling the backend directly bypasses the installed CLI's task discovery.
for task_package in entry_points(group="isaaclab.tasks"):
    task_package.load()

from isaaclab_rl.entrypoints.backends.train_rsl_rl import run  # noqa: E402

if __name__ == "__main__":
    run(sys.argv[1:])
