# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

__all__ = [
    "root_below_terrain",
    "terrain_boundary_reached",
    "joint_pos_target_l2",
    "randomize_motor_armature",
    "restore_ball_joint_friction_from_mjcf",
    "track_lin_vel_xy_exp",
    "track_ang_vel_z_exp",
    "tracking_lin_vel_xy_rms",
    "tracking_ang_vel_z_rms",
    "penalized_contacts",
    "ControlStepJointAccL2",
    "pelvis_to_feet_height_below_minimum",
    "parallel_virtual_joint_pos",
    "parallel_virtual_joint_vel",
    "ParallelVirtualJointPDActionCfg",
    "parallel_amp_joint_pos",
    "parallel_amp_joint_vel",
    "parallel_motor_joint_pos",
    "parallel_motor_joint_vel",
    "RandomizedMotorPositionActionCfg",
    "amp_observation",
    "reset_from_amp_reference",
]

# Forward stable MDP terms lazily, then override with environment-specific terms below.
from isaaclab.envs.mdp import *  # noqa: F401, F403

from .parallel_interface import (
    ParallelVirtualJointPDActionCfg,
    RandomizedMotorPositionActionCfg,
    parallel_amp_joint_pos,
    parallel_amp_joint_vel,
    parallel_motor_joint_pos,
    parallel_motor_joint_vel,
    parallel_virtual_joint_pos,
    parallel_virtual_joint_vel,
)
from .reference_state import amp_observation, reset_from_amp_reference
from .rewards import (
    ControlStepJointAccL2,
    joint_pos_target_l2,
    pelvis_to_feet_height_below_minimum,
    penalized_contacts,
    track_ang_vel_z_exp,
    track_lin_vel_xy_exp,
    tracking_ang_vel_z_rms,
    tracking_lin_vel_xy_rms,
)

from .motor_randomization import randomize_motor_armature, restore_ball_joint_friction_from_mjcf

from .terminations import root_below_terrain, terrain_boundary_reached
