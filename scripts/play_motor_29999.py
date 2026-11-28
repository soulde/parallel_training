"""CPU playback adapter for the October 9 motor policy, with isolated Viser."""

from rsl_rl.runners import OnPolicyRunner
from parallel_asset.newton_runtime import initialize_newton_runtime

initialize_newton_runtime()

from isaaclab_visualizers.viser.viser_visualizer import ViserVisualizer

_original_init = ViserVisualizer.__init__


def _init_play_viewer(self, cfg):
    cfg.port = 8081
    _original_init(self, cfg)


ViserVisualizer.__init__ = _init_play_viewer
# The stock play entrypoint exports into the checkpoint directory; playback
# should only read this historical checkpoint and its existing exports.
OnPolicyRunner.export_policy_to_jit = lambda *args, **kwargs: None
OnPolicyRunner.export_policy_to_onnx = lambda *args, **kwargs: None

from parallel_training.scripts.play import main

main()
