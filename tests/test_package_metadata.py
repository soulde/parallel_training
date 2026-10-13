from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _metadata(relative_path: str) -> dict:
    with (ROOT / relative_path).open("rb") as stream:
        return tomllib.load(stream)


def test_root_uv_workspace_contains_asset_and_training_distributions() -> None:
    root = _metadata("pyproject.toml")
    members = root["tool"]["uv"]["workspace"]["members"]

    assert "source/parallel_asset" in members
    assert "source/parallel_training" in members


def test_training_distribution_depends_on_asset_distribution() -> None:
    training = _metadata("source/parallel_training/pyproject.toml")

    assert training["project"]["name"] == "parallel_training"
    assert any(dependency.startswith("parallel-asset") for dependency in training["project"]["dependencies"])


def test_only_training_distribution_declares_isaaclab_task_entry_point() -> None:
    asset = _metadata("source/parallel_asset/pyproject.toml")
    training = _metadata("source/parallel_training/pyproject.toml")

    assert "isaaclab.tasks" not in asset.get("project", {}).get("entry-points", {})
    assert training["project"]["entry-points"]["isaaclab.tasks"] == {
        "parallel_training": "parallel_training.tasks"
    }
