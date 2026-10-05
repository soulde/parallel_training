# Direct Motor AMP Task Design

## Goal

Add a separate flat-ground AMP task for the parallel-ankle robot whose policy commands the robot's 12 actuated motor joints directly, while retaining the existing task and its AMP motion representation for comparison.

## Agreed interface split

- Policy and critic proprioceptive joint observations use the 12 actuated motor joints: eight direct hip/knee joints and four ankle rocker motor joints.
- The policy action has 12 values ordered by those same motor joints. Each value sets a motor joint position target; the action term applies PD control directly to those motor joints and respects the configured per-actuator effort limits.
- No ankle virtual-to-motor position or torque projection is used by the new task's action path. Closed-chain ankle and rod constraints remain part of the simulated robot.
- AMP discriminator observations and motion references retain the existing 12 generalized joint coordinates (hip, knee, ankle pitch, ankle roll for each leg). Ankle pitch and roll are passive joint states in the closed-chain mechanism, not policy control joints. Root motion and key-body features retain the current AMP contract.
- Name the shared reference-coordinate set and accessors as AMP joint state (for example, `AMP_JOINT_NAMES` and `parallel_amp_joint_pos/vel`) rather than virtual joints. Keep compatibility aliases only where needed by the retained baseline task or external configs.
- RSI continues restoring the full reference state needed by the simulator, including motor, passive ankle, and rod coordinates where available, so the closed chain starts in a physically consistent pose.
- The current task remains registered as a baseline. The new task receives a distinct Gym ID and matching RSL-RL runner configuration.

## Implementation shape

Add a direct motor position action term using the established motor ordering and joint lookup helpers. Define explicit motor-joint observation terms for policy and critic groups. Reuse the existing AMP observation and RSI pipeline so the discriminator continues to consume the original joint-coordinate representation. Add a flat environment configuration and Gym registration that select the new action/observation configuration while sharing terrain, robot asset, rewards, terminations, and AMP reference setup where compatible.

The new action term uses normalized actions as offsets from the configured default motor positions, scaled by a task parameter. It computes motor-space PD efforts from current motor positions and velocities and clamps each output using the corresponding hip, knee, or ankle motor effort limit. The canonical order is `DIRECT_JOINT_NAMES` followed by `MOTOR_JOINT_NAMES` (eight direct joints, then four ankle rocker joints). Action buffers, observations, gains, effort limits, and joint IDs all use this same explicit order; code must not depend on incidental MJCF enumeration order.

## Compatibility and scope

Keep the existing task ID and runner behavior available for comparison. Do not change AMP reference dimensions or reorder the AMP joint features. New observation terms and the new action term must have distinct names so configurations cannot silently select the old virtual-coordinate action. Any terminology cleanup of shared AMP state names must preserve call compatibility for the existing task until its configuration has migrated.

## Verification intent

Verify task registration and configuration dimensions, motor action ordering and per-actuator effort clamping, policy/critic motor observation dimensions, and unchanged AMP observation dimensions and RSI contracts. Do not launch a training run as part of implementation verification.
