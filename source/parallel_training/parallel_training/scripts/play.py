"""Play a registered Isaac Lab RSL-RL task using the package-owned asset setup."""

from __future__ import annotations

import sys
from importlib.metadata import entry_points

from .cli import adapt_runner_args


def main() -> None:
    backend_args, _ = adapt_runner_args(sys.argv[1:], mode="play")
    from parallel_asset.newton_runtime import register_importer_schemas

    register_importer_schemas()
    for task_package in entry_points(group="isaaclab.tasks"):
        task_package.load()
    sys.argv = [sys.argv[0], *backend_args]
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import main as play

    play()


if __name__ == "__main__":
    main()
