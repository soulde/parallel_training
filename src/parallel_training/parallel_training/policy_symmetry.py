"""Optional sagittal projection for the direct-motor 45/12 policy contract."""
import torch
from torch import nn


class BackwardSymmetricPolicy(nn.Module):
    """Blend a policy with its reflection only for near-straight backward commands."""

    def __init__(self, policy: nn.Module, joint_order: list[str], axes: dict[str, list[float]]):
        super().__init__()
        self.policy = policy
        permutation, signs = [], []
        for name in joint_order:
            other = name.replace("left_", "right_", 1) if name.startswith("left_") else name.replace("right_", "left_", 1)
            permutation.append(joint_order.index(other))
            reflected = [-axes[name][0], axes[name][1], -axes[name][2]]
            dot = sum(a * b for a, b in zip(reflected, axes[other]))
            if abs(abs(dot) - 1) > 1e-5:
                raise ValueError(f"Joint axes are not sagittal counterparts: {name}, {other}")
            signs.append(1 if dot > 0 else -1)
        self.register_buffer("action_indices", torch.tensor(permutation))
        self.register_buffer("action_signs", torch.tensor(signs, dtype=torch.float32))
        self.register_buffer("obs_indices", torch.tensor(list(range(9)) + [9 + i for i in permutation]
                                                         + [21 + i for i in permutation] + [33 + i for i in permutation]))
        self.register_buffer("obs_signs", torch.tensor([-1, 1, -1, 1, -1, 1, 1, -1, -1] + signs * 3, dtype=torch.float32))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        original = self.policy(observation)
        reflected = self.policy(observation.index_select(-1, self.obs_indices) * self.obs_signs)
        reflected = reflected.index_select(-1, self.action_indices) * self.action_signs
        command = observation[..., 6:9]
        factors = torch.stack(((-command[..., 0] - .05) / .1,
                               (.1 - command[..., 1].abs()) / .08,
                               (.2 - command[..., 2].abs()) / .15), dim=-1).clamp(0, 1)
        factors = factors.square() * (3 - 2 * factors)
        blend = factors.prod(dim=-1, keepdim=True)
        return original + .5 * blend * (reflected - original)

    @torch.jit.export
    def reset(self) -> None:
        self.policy.reset()
