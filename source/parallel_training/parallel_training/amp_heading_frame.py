"""Heading-frame AMP features; source motion records and RSI stay in world axes."""

import torch


def world_to_heading(vectors: torch.Tensor, root_quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Remove root yaw from world vectors while preserving the vertical axis."""
    x, y, z, w = root_quat_xyzw.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = yaw.cos(), yaw.sin()
    while c.ndim < vectors.ndim - 1:
        c, s = c.unsqueeze(-1), s.unsqueeze(-1)
    vx, vy, vz = vectors.unbind(-1)
    return torch.stack((c * vx + s * vy, -s * vx + c * vy, vz), dim=-1)


def heading_amp_features(features: torch.Tensor, root_quat_xyzw: torch.Tensor, joint_dim: int) -> torch.Tensor:
    """Rotate root velocities and root-relative keypoints, leaving joint features intact."""
    keypoint_start = 6 + joint_dim
    return torch.cat(
        (
            world_to_heading(features[:, :6].reshape(-1, 2, 3), root_quat_xyzw).flatten(1),
            features[:, 6:keypoint_start],
            world_to_heading(features[:, keypoint_start:].reshape(len(features), -1, 3), root_quat_xyzw).flatten(1),
        ),
        dim=-1,
    )


def install_heading_motion_features() -> None:
    """Adapt pinned RSL-RL's feature builder, without modifying its loaders or raw records.

    Install before constructing datasets: transition caching calls this method.
    Each transition endpoint uses its own root yaw. RSI samples the original records.
    """
    from rsl_rl.datasets.base_motion_dataset import BaseMotionDataset

    if getattr(BaseMotionDataset, "_parallel_heading_features", False):
        return
    original = BaseMotionDataset._all_observations

    def heading_observations(self, motion):
        features = original(self, motion)
        joint_dim = motion["joint_pos"].shape[-1] + motion["joint_vel"].shape[-1]
        return heading_amp_features(features, motion["body_quat_xyzw"][:, 0], joint_dim)

    BaseMotionDataset._all_observations = heading_observations
    BaseMotionDataset._parallel_heading_features = True
    print("[AMP] Expert features: heading frame; raw motion/RSI records unchanged.", flush=True)
