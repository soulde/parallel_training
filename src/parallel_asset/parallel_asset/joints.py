"""Joint names and orders sourced from this robot asset's profile."""

from __future__ import annotations

import json

from .resources import get_asset_path

_PROFILE = json.loads(get_asset_path("description/profile.json").read_text())
_GROUPS = _PROFILE["joint_groups"]
_ORDERS = _PROFILE["joint_orders"]

AMP_JOINT_NAMES = tuple(_ORDERS["amp_reference"])
DIRECT_JOINT_NAMES = tuple(_GROUPS["direct"])
MOTOR_JOINT_NAMES = tuple(_GROUPS["ankle_motors"])
MOTOR_CONTROL_JOINT_NAMES = tuple(_ORDERS["motor_control"])
PASSIVE_ANKLE_JOINT_NAMES = tuple(_ORDERS["passive_ankle"])
PASSIVE_ANKLE_COORDINATE_NAMES = tuple(_ORDERS["passive_ankle_coordinates"])
ROD_JOINT_NAMES = tuple(_ORDERS["rod"])
ROD_EQUALITY_NAMES = tuple(_PROFILE["closed_chain_equalities"])
RSI_JOINT_NAMES = tuple(_ORDERS["rsi"])
