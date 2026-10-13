"""Compatibility module for the asset-owned ankle mapping API."""

import sys

from parallel_asset import ankle_mapping as _implementation

sys.modules[__name__] = _implementation
