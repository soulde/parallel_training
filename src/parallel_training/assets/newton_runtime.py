"""Compatibility module for asset-owned Newton runtime helpers."""

import sys

from parallel_asset import newton_runtime as _implementation

sys.modules[__name__] = _implementation
