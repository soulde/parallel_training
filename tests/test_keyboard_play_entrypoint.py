import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from parallel_training.scripts.play_keyboard import (
    install_keyboard_command,
    prepare_keyboard_play_args,
    run_keyboard_backend,
)
from parallel_training.scripts.keyboard_controls import KeyboardVelocityInput


def test_keyboard_play_console_entrypoint_is_registered():
    project = tomllib.loads(Path("src/parallel_training/pyproject.toml").read_text())
    assert project["project"]["scripts"]["parallel-play-keyboard"] == (
        "parallel_training.scripts.play_keyboard:main"
    )


def test_install_keyboard_command_changes_only_base_velocity_class():
    ranges = SimpleNamespace(lin_vel_x=(-0.6, 0.7), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.0, 1.0))
    base_velocity = SimpleNamespace(class_type=object, ranges=ranges, debug_vis=True)
    other_term = SimpleNamespace(class_type=object)
    env_cfg = SimpleNamespace(commands=SimpleNamespace(base_velocity=base_velocity, other=other_term))
    marker = type("KeyboardCommand", (), {})

    install_keyboard_command(env_cfg, marker)

    assert env_cfg.commands.base_velocity.class_type is marker
    assert env_cfg.commands.base_velocity.ranges is ranges
    assert env_cfg.commands.base_velocity.debug_vis is True
    assert env_cfg.commands.other.class_type is object


def test_keyboard_command_resampling_keeps_held_input_for_every_environment():
    import torch

    from parallel_training.tasks.amp.mdp.keyboard_velocity_command import KeyboardLinkVelocityCommand

    term = object.__new__(KeyboardLinkVelocityCommand)
    term.cfg = SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(-0.6, 0.7), lin_vel_y=(-0.3, 0.3)))
    term.vel_command_b = torch.zeros((3, 3))
    term._keyboard_input = KeyboardVelocityInput()
    term._keyboard_input.press("i")
    term._keyboard_input.press("l")

    term._resample_command(torch.arange(3))
    term._update_command()

    assert torch.equal(term.vel_command_b, torch.tensor([[0.7, -0.3, 0.0]] * 3))


def test_keyboard_command_close_unsubscribes_once():
    from parallel_training.tasks.amp.mdp.keyboard_velocity_command import KeyboardLinkVelocityCommand

    calls = []
    term = object.__new__(KeyboardLinkVelocityCommand)
    term._input_interface = SimpleNamespace(
        unsubscribe_to_keyboard_events=lambda keyboard, subscription: calls.append((keyboard, subscription))
    )
    term._keyboard = object()
    term._keyboard_subscription = "subscription"

    term.close()
    term.close()

    assert calls == [(term._keyboard, "subscription")]


def test_keyboard_command_destructor_runs_command_term_cleanup(monkeypatch):
    from isaaclab.managers import CommandTerm

    from parallel_training.tasks.amp.mdp.keyboard_velocity_command import KeyboardLinkVelocityCommand

    calls = []
    monkeypatch.setattr(CommandTerm, "__del__", lambda instance: calls.append(instance))
    term = object.__new__(KeyboardLinkVelocityCommand)

    term.__del__()

    assert calls == [term]


def test_keyboard_play_defaults_to_kit_and_accepts_kit_with_other_visualizers():
    default_args = prepare_keyboard_play_args(["--task", "example"])
    assert _visualizer_value(default_args) == "kit"

    mixed_args = prepare_keyboard_play_args(["--task", "example", "--visualizer", "kit,viser"])
    assert _visualizer_value(mixed_args) == "kit,viser"

    alias_args = prepare_keyboard_play_args(["--task", "example", "--viz", "kit"])
    assert _visualizer_value(alias_args) == "kit"


@pytest.mark.parametrize("visualizer", ["viser", "none", "newton_gl"])
def test_keyboard_play_rejects_visualizers_without_kit(visualizer):
    with pytest.raises(ValueError, match="requires the Kit visualizer"):
        prepare_keyboard_play_args(["--task", "example", "--visualizer", visualizer])


def _visualizer_value(args):
    return args[args.index("--visualizer") + 1]


def test_backend_hooks_are_restored_even_when_play_fails():
    original_resolver = lambda *args, **kwargs: (SimpleNamespace(commands=SimpleNamespace(base_velocity=SimpleNamespace())), object())
    original_closer = lambda env: None

    def fail_play(args):
        raise RuntimeError("simulated play exit")

    backend = SimpleNamespace(resolve_task_config=original_resolver, close_env=original_closer, run=fail_play)
    command_class = type("KeyboardCommand", (), {})
    with pytest.raises(RuntimeError, match="simulated play exit"):
        run_keyboard_backend(backend, ["--task", "example"], command_class)

    assert backend.resolve_task_config is original_resolver
    assert backend.close_env is original_closer


def test_ea_backend_installs_keyboard_command_before_environment_creation_and_restores_factory():
    env_cfg = SimpleNamespace(commands=SimpleNamespace(base_velocity=SimpleNamespace(class_type=object)))
    close_calls = []
    term_close_calls = []
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(
            command_manager=SimpleNamespace(
                get_term=lambda name: SimpleNamespace(close=lambda: term_close_calls.append(name))
            )
        ),
        close=lambda: close_calls.append("env"),
    )
    created = []

    def create_env(task_name, cfg, *args, **kwargs):
        created.append((task_name, cfg.commands.base_velocity.class_type))
        return env

    def main():
        created_env = backend.create_isaaclab_env("example", env_cfg)
        created_env.close()

    backend = SimpleNamespace(create_isaaclab_env=create_env, main=main)
    original_factory = backend.create_isaaclab_env
    command_class = type("KeyboardCommand", (), {})

    run_keyboard_backend(backend, ["--task", "example"], command_class)

    assert created == [("example", command_class)]
    assert term_close_calls == ["base_velocity"]
    assert close_calls == ["env"]
    assert backend.create_isaaclab_env is original_factory
