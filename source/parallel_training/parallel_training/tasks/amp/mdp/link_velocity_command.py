"""Velocity command metrics using the root link origin, matching AMP/rewards."""
import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand


class LinkVelocityCommand(UniformVelocityCommand):
    """Keep command sampling unchanged; measure tracking at the root link origin."""

    def _update_metrics(self):
        velocity = self.robot.data.root_link_lin_vel_b.torch
        angular_velocity = self.robot.data.root_link_ang_vel_b.torch
        self._error_xy_sum += torch.linalg.norm(self.vel_command_b[:, :2] - velocity[:, :2], dim=-1)
        self._error_yaw_sum += torch.abs(self.vel_command_b[:, 2] - angular_velocity[:, 2])
        self._step_count += 1.0
