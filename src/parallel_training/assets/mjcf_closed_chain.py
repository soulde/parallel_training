"""Compatibility module for the asset-owned closed-chain state solver."""

import sys

from parallel_asset import mjcf_closed_chain as _implementation

sys.modules[__name__] = _implementation
