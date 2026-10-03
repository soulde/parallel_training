"""Import-order and Newton asset configuration regression tests."""

import subprocess
import sys


def test_newton_parallel_asset_config_does_not_import_pxr_before_kit() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from parallel_training.assets.parallel import PARALLEL_NEWTON_ROBOT_CFG; import sys; "
            "assert PARALLEL_NEWTON_ROBOT_CFG.spawn.func == "
            "'isaaclab.sim.spawners.from_files.from_files:spawn_from_mjcf'; "
            "assert PARALLEL_NEWTON_ROBOT_CFG.spawn.articulation_props is None; "
            "assert 'pxr' not in sys.modules, 'asset config imported pxr before Kit startup'",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
