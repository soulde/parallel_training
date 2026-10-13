"""Compatibility module for the asset-owned robot configuration."""

import sys

from parallel_asset import parallel as _implementation

sys.modules[__name__] = _implementation
