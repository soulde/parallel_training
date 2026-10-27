from parallel_training.scripts.keyboard_controls import KeyboardVelocityInput


RANGES = {"lin_vel_x": (-0.6, 0.7), "lin_vel_y": (-0.3, 0.3)}


def test_keypress_uses_full_asymmetric_axis_endpoints_and_zero_yaw():
    keys = KeyboardVelocityInput()
    keys.press("i")
    assert keys.command(RANGES) == (0.7, 0.0, 0.0)
    keys.press("j")
    assert keys.command(RANGES) == (0.7, 0.3, 0.0)
    keys.release("i")
    keys.release("j")
    keys.press("k")
    keys.press("l")
    assert keys.command(RANGES) == (-0.6, -0.3, 0.0)


def test_release_returns_axis_to_zero_and_repeated_press_is_idempotent():
    keys = KeyboardVelocityInput()
    keys.press("i")
    keys.press("i")
    assert keys.command(RANGES) == (0.7, 0.0, 0.0)
    keys.release("i")
    assert keys.command(RANGES) == (0.0, 0.0, 0.0)


def test_opposing_keys_cancel_until_one_is_released():
    keys = KeyboardVelocityInput()
    keys.press("i")
    keys.press("k")
    assert keys.command(RANGES) == (0.0, 0.0, 0.0)
    keys.release("k")
    assert keys.command(RANGES) == (0.7, 0.0, 0.0)
