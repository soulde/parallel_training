"""Pure keyboard state to planar velocity command conversion."""

from __future__ import annotations

from collections.abc import Mapping


class KeyboardVelocityInput:
    """Track held I/K/J/L keys and map them to configured velocity endpoints."""

    _VALID_KEYS = frozenset(("i", "k", "j", "l"))

    def __init__(self) -> None:
        self._pressed: set[str] = set()

    def press(self, key: str) -> None:
        key = key.lower()
        if key in self._VALID_KEYS:
            self._pressed.add(key)

    def release(self, key: str) -> None:
        self._pressed.discard(key.lower())

    def command(self, ranges: Mapping[str, tuple[float, float]]) -> tuple[float, float, float]:
        """Return ``(vx, vy, yaw_rate)``; opposing directions cancel per axis."""

        vx = self._axis_command("i", "k", ranges["lin_vel_x"])
        vy = self._axis_command("j", "l", ranges["lin_vel_y"])
        return vx, vy, 0.0

    def _axis_command(self, positive: str, negative: str, limits: tuple[float, float]) -> float:
        positive_pressed = positive in self._pressed
        negative_pressed = negative in self._pressed
        if positive_pressed == negative_pressed:
            return 0.0
        return float(limits[1] if positive_pressed else limits[0])
