"""Play an RSL-RL checkpoint with full-range I/K/J/L velocity controls."""

from __future__ import annotations

import sys
from importlib.metadata import entry_points

from .cli import adapt_runner_args


def prepare_keyboard_play_args(argv: list[str]) -> list[str]:
    """Default keyboard playback to Kit and reject choices without a Kit window."""

    normalized: list[str] = []
    for arg in argv:
        if arg == "--viz":
            normalized.append("--visualizer")
        elif arg.startswith("--viz="):
            normalized.append("--visualizer=" + arg.split("=", 1)[1])
        else:
            normalized.append(arg)

    visualizer = _visualizer_value(normalized)
    if visualizer is None:
        normalized.extend(("--visualizer", "kit"))
        visualizer = "kit"
    if "kit" not in {name.strip().lower() for name in visualizer.split(",")}:
        raise ValueError(
            "Keyboard play requires the Kit visualizer for simulator-window key events; "
            "use --visualizer kit or --visualizer kit,viser."
        )

    backend_args, _ = adapt_runner_args(normalized, mode="play")
    return backend_args


def _visualizer_value(argv: list[str]) -> str | None:
    for index, arg in enumerate(argv):
        if arg in ("--visualizer", "--viz"):
            if index + 1 >= len(argv):
                raise ValueError(f"{arg} requires a visualizer value")
            return argv[index + 1]
        if arg.startswith(("--visualizer=", "--viz=")):
            return arg.split("=", 1)[1]
    return None


def install_keyboard_command(env_cfg, command_class) -> None:
    """Replace only the velocity command implementation on a resolved task config."""

    commands = getattr(env_cfg, "commands", None)
    base_velocity = getattr(commands, "base_velocity", None) if commands is not None else None
    if base_velocity is None:
        raise ValueError("Keyboard play requires an environment with a commands.base_velocity term")
    base_velocity.class_type = command_class


def run_keyboard_backend(backend, backend_args: list[str], command_class):
    """Temporarily install keyboard hooks around either Isaac Lab play backend."""

    # Isaac Lab 3.0 EA builds the config inside Hydra's decorated ``main`` and
    # creates the environment through this module-level factory. Stable builds
    # expose a resolver and a ``run(args)`` function instead.
    if not hasattr(backend, "resolve_task_config"):
        original_create_env = backend.create_isaaclab_env

        def create_env_with_keyboard(task_name, env_cfg, *args, **kwargs):
            install_keyboard_command(env_cfg, command_class)
            env = original_create_env(task_name, env_cfg, *args, **kwargs)
            original_close = env.close

            def close_with_keyboard(*close_args, **close_kwargs):
                try:
                    env.unwrapped.command_manager.get_term("base_velocity").close()
                finally:
                    original_close(*close_args, **close_kwargs)

            env.close = close_with_keyboard
            return env

        backend.create_isaaclab_env = create_env_with_keyboard
        try:
            return backend.main()
        finally:
            backend.create_isaaclab_env = original_create_env

    original_resolver = backend.resolve_task_config
    original_close_env = backend.close_env

    def resolve_task_config_with_keyboard(*args, **kwargs):
        env_cfg, agent_cfg = original_resolver(*args, **kwargs)
        install_keyboard_command(env_cfg, command_class)
        return env_cfg, agent_cfg

    def close_env_with_keyboard(env):
        try:
            env.unwrapped.command_manager.get_term("base_velocity").close()
        finally:
            original_close_env(env)

    backend.resolve_task_config = resolve_task_config_with_keyboard
    backend.close_env = close_env_with_keyboard
    try:
        return backend.run(backend_args)
    finally:
        backend.resolve_task_config = original_resolver
        backend.close_env = original_close_env


def main() -> None:
    backend_args = prepare_keyboard_play_args(sys.argv[1:])
    from parallel_asset.newton_runtime import initialize_newton_runtime

    initialize_newton_runtime()
    for task_package in entry_points(group="isaaclab.tasks"):
        task_package.load()
    sys.argv = [sys.argv[0], *backend_args]

    from isaaclab_rl.entrypoints.backends import play_rsl_rl
    from parallel_training.tasks.amp.mdp.keyboard_velocity_command import KeyboardLinkVelocityCommand

    run_keyboard_backend(play_rsl_rl, backend_args, KeyboardLinkVelocityCommand)


if __name__ == "__main__":
    main()
