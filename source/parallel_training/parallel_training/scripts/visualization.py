"""Isaac Lab Viser startup adapter for the task train command."""

from __future__ import annotations


def start_viser_rendering_paused() -> None:
    """Make the Viser visualizer start with rendering paused while simulation continues."""
    from isaaclab_visualizers.viser.viser_visualizer import ViserVisualizer

    original_init = ViserVisualizer.__init__
    if getattr(original_init, "_parallel_pause_adapter", False):
        return

    def init_with_paused_rendering(self, cfg):
        original_init(self, cfg)
        self._paused_rendering = True

    init_with_paused_rendering._parallel_pause_adapter = True
    ViserVisualizer.__init__ = init_with_paused_rendering
    print("Viser rendering starts paused; simulation and training continue.", flush=True)
