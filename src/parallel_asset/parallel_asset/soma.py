"""Register the packaged Parallel V2 target with SOMA Retargeter."""

from .resources import PARALLEL_V2_MJCF_PATH, get_asset_path


def register(register_target, target_robot):
    """Expose the V2 configuration via SOMA's installed-target entry point."""
    register_target(
        target_robot(
            name="parallel_v2",
            retargeter_config="soma_to_parallel_v2.json",
            get_config_base=lambda: get_asset_path("retargeting"),
            get_mjcf_path=lambda: PARALLEL_V2_MJCF_PATH,
            profile_path=get_asset_path("retargeting/parallel_v2_profile.json"),
        )
    )
