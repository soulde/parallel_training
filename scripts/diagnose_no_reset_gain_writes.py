"""Diagnostic only: suppress solver gain-property updates during resets."""
from parallel_asset.newton_runtime import initialize_newton_runtime
initialize_newton_runtime()
from parallel_training.tasks.amp.mdp.parallel_interface import RandomizedMotorPositionAction
original_reset = RandomizedMotorPositionAction.reset

def reset_without_gain_writes(self, env_ids=None):
    asset = self._asset
    stiffness = asset.write_joint_stiffness_to_sim_index
    damping = asset.write_joint_damping_to_sim_index
    asset.write_joint_stiffness_to_sim_index = lambda **kwargs: None
    asset.write_joint_damping_to_sim_index = lambda **kwargs: None
    try:
        return original_reset(self, env_ids)
    finally:
        asset.write_joint_stiffness_to_sim_index = stiffness
        asset.write_joint_damping_to_sim_index = damping

RandomizedMotorPositionAction.reset = reset_without_gain_writes
from parallel_training.scripts.train import main
main()
