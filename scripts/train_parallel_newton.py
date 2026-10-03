"""Bootstrap standalone importer schemas before the standard Isaac Lab trainer."""

import sys
from importlib.metadata import entry_points

from parallel_training.assets.newton_runtime import register_importer_schemas

register_importer_schemas()

# Calling the backend directly bypasses the installed CLI's task discovery.
for task_package in entry_points(group="isaaclab.tasks"):
    task_package.load()

from isaaclab_rl.entrypoints.backends.train_rsl_rl import run  # noqa: E402

if __name__ == "__main__":
    run(sys.argv[1:])
