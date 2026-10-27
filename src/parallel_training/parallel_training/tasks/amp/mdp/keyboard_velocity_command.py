"""Keyboard-driven full-range velocity command for policy playback."""

from __future__ import annotations

import weakref

from parallel_training.scripts.keyboard_controls import KeyboardVelocityInput

from .link_velocity_command import LinkVelocityCommand


class KeyboardLinkVelocityCommand(LinkVelocityCommand):
    """Use held I/K/J/L keys instead of random velocity commands."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        import carb
        import omni

        self._carb = carb
        self._keyboard_input = KeyboardVelocityInput()
        self._input_interface = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._keyboard_subscription = self._input_interface.subscribe_to_keyboard_events(
            self._keyboard,
            lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args),
        )
        print(
            "Keyboard velocity control: I/K = +X/-X, J/L = +Y/-Y; "
            "hold for full configured speed, release to stop. Yaw stays zero."
        )

    def _on_keyboard_event(self, event, *args):
        input_name = event.input
        key = (input_name.name if hasattr(input_name, "name") else str(input_name)).lower()
        if event.type == self._carb.input.KeyboardEventType.KEY_PRESS:
            self._keyboard_input.press(key)
        elif event.type == self._carb.input.KeyboardEventType.KEY_RELEASE:
            self._keyboard_input.release(key)
        return True

    def _resample_command(self, env_ids):
        # Playback is driven only by held keys; episode resets must not inject random commands.
        del env_ids

    def _update_command(self):
        command = self._keyboard_input.command(
            {
                "lin_vel_x": tuple(self.cfg.ranges.lin_vel_x),
                "lin_vel_y": tuple(self.cfg.ranges.lin_vel_y),
            }
        )
        self.vel_command_b[:] = self.vel_command_b.new_tensor(command)

    def close(self):
        """Release the Carb keyboard subscription exactly once."""

        interface = getattr(self, "_input_interface", None)
        keyboard = getattr(self, "_keyboard", None)
        subscription = getattr(self, "_keyboard_subscription", None)
        if interface is not None and keyboard is not None and subscription is not None:
            try:
                interface.unsubscribe_to_keyboard_events(keyboard, subscription)
            finally:
                self._keyboard_subscription = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
        try:
            super().__del__()
        except Exception:
            pass
