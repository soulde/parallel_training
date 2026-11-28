"""Play a registered Isaac Lab RSL-RL task using the package-owned asset setup."""

from __future__ import annotations

import sys
import argparse
from importlib.metadata import entry_points

from .cli import adapt_runner_args


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--inference-policy", help="Use an already exported TorchScript policy for playback.")
    options, remaining = parser.parse_known_args(sys.argv[1:])
    backend_args, _ = adapt_runner_args(remaining, mode="play")
    from parallel_asset.newton_runtime import initialize_newton_runtime

    initialize_newton_runtime()
    for task_package in entry_points(group="isaaclab.tasks"):
        task_package.load()
    if options.inference_policy:
        import torch
        from rsl_rl.runners import OnPolicyRunner

        class ExportedPolicy:
            def __init__(self, device):
                self.module = torch.jit.load(options.inference_policy, map_location=device).eval()

            def __call__(self, observations):
                return self.module(observations["policy"])

            def reset(self, dones):
                self.module.reset()

        OnPolicyRunner.get_inference_policy = lambda self, device=None: ExportedPolicy(device or self.device)
        # The selected artifact is already exported; do not label the raw actor as this controller.
        OnPolicyRunner.export_policy_to_jit = lambda *args, **kwargs: None
        OnPolicyRunner.export_policy_to_onnx = lambda *args, **kwargs: None
        print(f"[Play] Using exported inference policy: {options.inference_policy}", flush=True)
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import run

    run(backend_args)


if __name__ == "__main__":
    main()
