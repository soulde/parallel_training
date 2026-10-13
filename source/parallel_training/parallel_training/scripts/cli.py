"""Argument adapters for the public package train/play commands."""

from __future__ import annotations

import argparse


def adapt_runner_args(argv: list[str], *, mode: str) -> tuple[list[str], bool]:
    """Translate stable hyphenated options to the active Isaac Lab/RSL-RL CLI."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--num-envs", "--num_envs", type=int, default=4096 if mode == "train" else 512)
    parser.add_argument("--max-iterations", "--max_iterations", type=int, default=10_000)
    parser.add_argument("--max-visible-envs", "--max_visible_envs", type=int, default=512)
    parser.add_argument("--viser-start-paused", action=argparse.BooleanOptionalAction, default=(mode == "train"))
    args, remaining = parser.parse_known_args(argv)

    translated = list(remaining)
    if not _has_arg(translated, "--num_envs"):
        translated.extend(("--num_envs", str(args.num_envs)))
    if mode == "train" and not _has_arg(translated, "--max_iterations"):
        translated.extend(("--max_iterations", str(args.max_iterations)))
    if not _has_arg(translated, "--max_visible_envs"):
        translated.extend(("--max_visible_envs", str(args.max_visible_envs)))
    if not _has_arg(translated, "--visualizer"):
        translated.extend(("--visualizer", "viser"))
    if mode == "play" and not _has_arg(translated, "--checkpoint"):
        translated.extend(("--checkpoint", "latest"))

    visualizer = _option_value(translated, "--visualizer")
    start_paused = bool(args.viser_start_paused and visualizer == "viser")
    return translated, start_paused


def _has_arg(argv: list[str], name: str) -> bool:
    return any(arg == name or arg.startswith(name + "=") for arg in argv)


def _option_value(argv: list[str], name: str) -> str | None:
    for index, arg in enumerate(argv):
        if arg == name and index + 1 < len(argv):
            return argv[index + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None
