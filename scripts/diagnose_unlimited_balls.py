"""Diagnostic only: retain closed chains, omit the ball-limit import patch."""
import parallel_asset.newton_runtime as runtime
runtime.install_mjcf_ball_limits = lambda: None
from parallel_training.scripts.train import main
main()
