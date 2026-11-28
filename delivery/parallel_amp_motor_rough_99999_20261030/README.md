# Parallel AMP Motor Rough · 99,999 deployment bundle

This bundle contains the deployable policy exported from the completed 100,000-iteration rough-terrain AMP run (checkpoint `model_99999.pt`). The C++ `rdeploy` runtime loads `assets/parallel_asset/exported/policy.pt` as TorchScript. The training checkpoint itself is not included because it contains optimizer/training state and is not required for inference. An ONNX export plus its external weights file is included as an optional alternative.

## Contents

- `assets/parallel_asset/exported/policy.pt`: deployable TorchScript policy.
- `assets/parallel_asset/exported/policy.onnx` and `policy.onnx.data`: optional ONNX export and external weights.
- `assets/parallel_asset/deploy/amp_motor_flat/deploy.json`: matching observation/action contract, command ranges, timing, joint order and actuator metadata.
- `assets/parallel_asset/description/profile.json`: robot profile.
- `assets/parallel_asset/description/mjcf/`: current MJCF plus referenced mesh files.
- `configs/deployment.yaml`: physical deployment policy/runtime configuration.
- `configs/real_driver.example.yaml`: example hardware-driver configuration; adapt it to the target robot.
- `configs/sim2sim_run.yaml` and `configs/sim_integration.yaml`: optional MuJoCo sim2sim preflight setup.
- `configs/xbox_keyboard.yaml`: keyboard mapping for sim2sim or keyboard joystick input.
- `MODEL_SOURCE.txt`: checkpoint provenance and interface dimensions.

## Verify the archive

From the extracted bundle directory:

```sh
sha256sum -c SHA256SUMS
```

## Physical deployment

Use this bundle with the `robot_deploy_real` runtime. Build/install that runtime separately for the target machine. Start the real driver and a joystick/XboxInput source, then start the policy daemon:

```sh
rdeploy-driver --config configs/real_driver.yaml
rdeploy-joystick --config configs/deployment.yaml --url /dev/input/js0
rdeploy daemon --config configs/deployment.yaml --foreground
```

`real_driver.example.yaml` uses example CAN assignments, motor IDs, directions, and IMU settings. Copy it to `real_driver.yaml` and replace those values with the verified hardware configuration before enabling motor commands. The bundle does not include a compiled `rdeploy` binary or hardware-specific CAN SDK.

The policy route uses A for `vel`, B for damping, and X for the default pose. `deployment.yaml` defaults to CPU inference.

## Sim2Sim preflight

With the optional `sim2sim` dependencies installed in the `robot_deploy_real` Python environment, start the driver and daemon from the bundle root in separate terminals:

```sh
python -m robot_learning_lab_sim_infer.sim_hardware_node \
  --config-path "$PWD/configs" --config-name sim2sim_run
rdeploy daemon --config "$PWD/configs/sim_integration.yaml" --foreground
```

Open `http://localhost:8081`; press Space (A) to enter policy control. I/J/K/L provide the keyboard stick input.
