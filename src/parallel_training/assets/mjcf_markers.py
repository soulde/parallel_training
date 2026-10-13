"""Compatibility module for asset-owned MJCF marker utilities."""

import sys

from parallel_asset import mjcf_markers as _implementation

sys.modules[__name__] = _implementation
