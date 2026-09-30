"""Import-order regression tests for the Isaac Sim Kit runtime."""

import subprocess
import sys


def test_parallel_asset_config_does_not_import_pxr_before_kit() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import parallel_training.assets.parallel; import sys; "
            "assert 'pxr' not in sys.modules, 'asset config imported pxr before Kit startup'",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
