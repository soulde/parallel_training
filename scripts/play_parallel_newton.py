"""Play a registered Isaac Lab RSL-RL task after registering Newton MJCF schemas."""

from importlib.metadata import entry_points

from parallel_training.assets.newton_runtime import register_importer_schemas

register_importer_schemas()

for task_package in entry_points(group="isaaclab.tasks"):
    task_package.load()

from isaaclab_rl.entrypoints.backends.play_rsl_rl import main  # noqa: E402

if __name__ == "__main__":
    main()
