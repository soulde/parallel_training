# Parallel AMP Motor Flat deployment bundle

## Contents

- `assets/parallel_asset/exported/policy.pt`: latest exported TorchScript inference policy.
- `assets/parallel_asset/exported/policy.onnx` and `policy.onnx.data`: ONNX alternative (external weights file is required alongside the model).
- `assets/parallel_asset/deploy/amp_motor_flat/deploy.json`: action, observation, motor order, gains, and timing contract.
- `assets/parallel_asset/description/profile.json`: robot profile.
- `assets/parallel_asset/description/mjcf/`: closed-chain MJCF and all referenced mesh files.
- `configs/deployment.yaml`: runtime configuration routing `vel` to the policy.
- `configs/real_driver.example.yaml`: hardware driver template.

## Model provenance

The export comes from `parallel_amp_motor_flat`, formal run `direct-motor-amp-variable-dof-aligned-formal-4096x30000`, ending at iteration 29,999. Export modification time: 2026-10-13. It is the newest policy export found under the project task's training logs. Source checkpoint: `model_29999.pt` (training checkpoint, not required for inference).

## Integration notes

Copy the bundle contents to a location where the paths in `configs/deployment.yaml` remain relative. Use the robot deploy runtime's `rdeploy daemon --config configs/deployment.yaml` and `rdeploy-driver --config configs/real_driver.example.yaml` after adapting hardware configuration.

The real driver YAML is an example template. Before enabling motor commands, verify actual CAN adapter names, bus/channel allocation, CAN IDs, motor directions, IMU device, baud rate, and IMU-to-base quaternion on the target robot. The sample `deployment.yaml` defaults to CPU inference and maps Xbox RB to `vel`; its profile, deploy contract, and policy paths are bundle relative.

The runtime consumes the TorchScript policy. `policy.onnx` is included as a separate alternative and may need an ONNX-compatible runtime integration.
