# Keyboard controlled Isaac Lab play

## Intent

Add a separate play entry point that lets a person drive the policy from the Isaac Lab window keyboard. Keep the existing official `parallel-play` behavior intact, and reuse its task registration, checkpoint loading, policy, and simulator lifecycle.

## Goals and boundaries

- Add a distinct keyboard play script for the existing RSL-RL play workflow.
- Reuse the task's `base_velocity` command limits and apply the same command to each visible environment.
- Match the sim2sim mapping: I/K set positive/negative X to the configured endpoint; J/L set positive/negative Y to the configured endpoint. Releasing a direction key returns that axis to zero. Pressing opposing keys cancels that axis.
- Keep yaw at zero; yaw controls were not requested.
- Do not change the existing play entry point, task config, training behavior, or checkpoints.

## Approaches

1. Copy the Isaac Lab playback loop and add keyboard input. This is direct but duplicates checkpoint and simulator lifecycle code.
2. Add a separate entry point that wraps the official playback backend's environment step and injects the keyboard command. This keeps official loading and lifecycle behavior; it is the selected approach.
3. Use Isaac Lab's built-in `Se2Keyboard`. It already provides velocity input but has different default keys and sensitivity-style controls, so it does not match the existing full-range I/K/J/L mapping.

## Implementation details

Use Isaac Lab's Carb keyboard event interface so key-down and key-up are handled by the simulator window. At each play step, write the current `(vx, vy, 0)` command to the `base_velocity` command term for all environments. Read positive and negative limits from the resolved play environment config. Ensure the key subscription is released when playback exits.

Carb simulator-window keyboard events require Kit. The keyboard play entry point defaults to the Kit visualizer, accepts combined visualizers such as `kit,viser`, and rejects explicit visualizer selections that omit Kit. Temporarily wrapped official backend hooks are restored when playback exits.

## Verification

Add unit coverage for key state to command conversion (single keys, release, and opposing keys). Run that focused test and the repository's relevant entrypoint tests. Do not launch training or a long play session as a test.
