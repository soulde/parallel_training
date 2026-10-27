from __future__ import annotations

import importlib
import sys
import tomllib
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def test_training_entrypoints_resolve_without_starting_isaac_sim() -> None:
    metadata = tomllib.loads((ROOT / "src/parallel_training/pyproject.toml").read_text())
    scripts = metadata["project"]["scripts"]
    expected = {
        "parallel-train": "parallel_training.scripts.train:main",
        "parallel-play": "parallel_training.scripts.play:main",
        "parallel-play-keyboard": "parallel_training.scripts.play_keyboard:main",
        "parallel-velocity-smoke": "parallel_training.scripts.velocity_smoke:main",
    }
    assert scripts == expected
    for target in scripts.values():
        module_name, function_name = target.split(":")
        assert callable(getattr(importlib.import_module(module_name), function_name))


def test_package_cli_supplies_viser_defaults_and_translates_hyphenated_options() -> None:
    from parallel_training.scripts.cli import adapt_runner_args

    train_args, paused = adapt_runner_args([], mode="train")
    assert train_args == [
        "--num_envs", "4096", "--max_iterations", "10000", "--max_visible_envs", "512", "--visualizer", "viser"
    ]
    assert paused

    play_args, paused = adapt_runner_args(["--num-envs", "8"], mode="play")
    assert "--num_envs" in play_args and play_args[play_args.index("--num_envs") + 1] == "8"
    assert "--checkpoint" in play_args and play_args[play_args.index("--checkpoint") + 1] == "latest"
    assert not paused


def test_viser_train_adapter_pauses_only_rendering(monkeypatch) -> None:
    package = ModuleType("isaaclab_visualizers")
    viser = ModuleType("isaaclab_visualizers.viser")
    implementation = ModuleType("isaaclab_visualizers.viser.viser_visualizer")

    class FakeViserVisualizer:
        def __init__(self, cfg):
            self._paused_rendering = False

    implementation.ViserVisualizer = FakeViserVisualizer
    monkeypatch.setitem(sys.modules, "isaaclab_visualizers", package)
    monkeypatch.setitem(sys.modules, "isaaclab_visualizers.viser", viser)
    monkeypatch.setitem(sys.modules, "isaaclab_visualizers.viser.viser_visualizer", implementation)

    from parallel_training.scripts.visualization import start_viser_rendering_paused

    start_viser_rendering_paused()
    visualizer = FakeViserVisualizer(None)
    assert visualizer._paused_rendering is True
