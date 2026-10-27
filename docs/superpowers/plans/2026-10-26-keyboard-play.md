# Keyboard controlled Isaac Lab play Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a separate official-backend play entry point with full-range I/K/J/L velocity commands.

**Architecture:** Keep `parallel-play` unchanged. The new entry point will invoke the official RSL-RL play backend while replacing only the resolved `base_velocity` command term with a keyboard-driven subclass; that subclass updates the shared command for all environments on every command-manager compute. The keyboard entry point defaults to Kit and requires Kit in any explicit visualizer selection.

**Tech Stack:** Python, Isaac Lab command terms, Omniverse Carb keyboard events, pytest.

**Spec:** `docs/superpowers/specs/2026-10-26-keyboard-play-design.md`

## Global Constraints

- Add a distinct keyboard play entry point and leave the existing `parallel-play` behavior unchanged.
- Use the active task's velocity command ranges as the full-scale key values.
- I/K control positive/negative X; J/L control positive/negative Y; key release returns the axis to zero; yaw stays zero.
- Apply the same command to every environment and unsubscribe keyboard events when play exits.
- Default to Kit for simulator-window key events; permit Viser only when Kit is also selected.
- Restore the official backend hooks after keyboard playback exits.
- Do not change task config, training behavior, checkpoints, or start training.

## Review Focus

- Opposing keys pressed together cancel that axis; release of one opposing key restores the remaining direction. Test in the pure keyboard state helper.
- Repeated key press events do not accumulate or stick the command. Test in the pure keyboard state helper.
- A Viser-only or headless visualizer cannot receive Kit keyboard events. Test rejection and Kit default selection in keyboard play argument preparation.
- Range endpoints can be asymmetric. Test command conversion using asymmetric X/Y bounds.
- Yaw remains zero for every supported key combination. Assert in command conversion tests.
- Resampled play commands cannot replace keyboard input during playback. Verify with the keyboard command term's `_resample_command` and `_update_command` behavior using focused tests where Isaac Lab imports are available.

---

### Task 1: Pure keyboard command mapping

**Files:**
- Create: `src/parallel_training/parallel_training/scripts/keyboard_controls.py`
- Test: `tests/test_keyboard_play_controls.py`

**Interfaces:**
- Produces: `KeyboardVelocityInput.press(key)`, `.release(key)`, and `.command(ranges) -> tuple[float, float, float]`.
- Key names are lowercase `i`, `k`, `j`, `l`; ranges map `lin_vel_x` and `lin_vel_y` to `(min, max)` pairs.

- [x] **Step 1: Write failing tests** for single-key endpoint values, release-to-zero, repeated press idempotence, opposing-key cancellation/restoration, and constant zero yaw.
- [x] **Step 2: Run** `pytest -q tests/test_keyboard_play_controls.py`; with the project source path set, confirmed failure because the helper module was missing.
- [x] **Step 3: Implement** the pure key-state helper. Positive directions use the upper endpoint, negative directions use the lower endpoint; simultaneous opposite directions yield zero.
- [x] **Step 4: Re-run** the focused test and confirm failure changed to 3 passing tests.

### Task 2: Isaac Lab command term and standalone play entry point

**Files:**
- Create: `src/parallel_training/parallel_training/tasks/amp/mdp/keyboard_velocity_command.py`
- Create: `src/parallel_training/parallel_training/scripts/play_keyboard.py`
- Modify: `src/parallel_training/pyproject.toml`
- Test: `tests/test_keyboard_play_entrypoint.py`

**Interfaces:**
- Produces: `KeyboardLinkVelocityCommand`, a `LinkVelocityCommand` subclass that subscribes to Carb key press/release events and writes the helper's `(vx, vy, 0)` to all environments during command updates.
- Produces: console command `parallel-play-keyboard`, which uses official RSL-RL checkpoint and playback setup and swaps only `commands.base_velocity.class_type` on the resolved play config.

- [x] **Step 1: Write failing tests** that verify entry point registration, config replacement, multi-environment commands, resampling, one-time cleanup, Kit default/validation, and temporary backend hook restoration.
- [x] **Step 2: Run** focused tests before implementation; confirmed the new module/command behavior was missing.
- [x] **Step 3: Implement** the command term and standalone entry point. Command resampling is disabled for playback, Carb subscription is explicitly released during backend environment cleanup, and backend hooks are restored afterward.
- [x] **Step 4: Re-run** focused and existing entrypoint/registration tests; 20 passed.

### Task 3: Verify final diff and repository tests

**Files:**
- Review: all files in Tasks 1-2 plus the design document.

- [x] **Step 1: Run** the focused keyboard tests and existing relevant registration/entrypoint tests; 20 passed.
- [x] **Step 2: Inspect** `git diff --check`, `git status --short`, and the final diff; no whitespace errors, and existing dirty files were left untouched.
- [x] **Step 3: Report** the new module invocation and exact key behavior. No commit created.
