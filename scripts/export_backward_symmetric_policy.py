"""Export the validated backward-only repair from an existing raw TorchScript policy."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from parallel_asset.resources import get_asset_path
from parallel_training.policy_symmetry import BackwardSymmetricPolicy

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--policy", type=Path, required=True)
parser.add_argument("--deploy", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError(args.output)
deploy = json.loads(args.deploy.read_text())
profile_path = Path(deploy["profile"])
if not profile_path.is_absolute():
    candidate = args.deploy.parent / profile_path
    profile_path = candidate if candidate.is_file() else get_asset_path(str(profile_path))
profile = json.loads(profile_path.read_text())
order = deploy["joint_order"]
if len(order) != 12 or any(deploy["actions"]["motor_position"]["offset"]):
    raise ValueError("This repair requires the direct-motor 45/12 policy with zero action offsets")
model = BackwardSymmetricPolicy(torch.jit.load(str(args.policy), map_location="cpu").eval(), order,
                                {name: profile["joints"][name]["axis_xyz"] for name in order}).eval()
script = torch.jit.script(model)
with torch.inference_mode():
    assert script(torch.zeros(1, 45)).shape == (1, 12)
args.output.parent.mkdir(parents=True, exist_ok=True)
script.save(str(args.output))
args.output.with_suffix(args.output.suffix + ".json").write_text(json.dumps({
    "repair": "backward-only sagittal projection", "source_policy": str(args.policy.resolve()),
    "source_policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
    "deploy": str(args.deploy.resolve()), "profile": str(profile_path.resolve()),
    "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
}, indent=2) + "\n")
print(args.output)
