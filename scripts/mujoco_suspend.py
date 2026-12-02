"""Lift the Parallel V2 robot with a retracting MuJoCo tendon."""

import argparse
from pathlib import Path
import time
from xml.etree import ElementTree as ET

import mujoco

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/parallel_asset/parallel_asset/description/mjcf/parallel_v2/mini_humanoid.xml"
)
LIFT_TIME = 2.0
ROPE_LENGTH = 0.9
LIFT_DISTANCE = 0.45


def build_model() -> mujoco.MjModel:
    """Inject a free base and a tension-only suspension into the MJCF."""
    root = ET.parse(MODEL_PATH).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str(MODEL_PATH.parent / compiler.attrib["meshdir"]))

    world = root.find("worldbody")
    pelvis = world.find("body[@name='pelvis']")
    pelvis.insert(0, ET.Element("freejoint", name="suspension_free_base"))
    torso = pelvis.find(".//body[@name='torso_link']")
    ET.SubElement(torso, "site", name="suspension_hook", pos="0 0 0.25", size="0.018")
    ET.SubElement(world, "site", name="suspension_anchor", pos="0 0 3", size="0.025")
    ET.SubElement(
        world, "geom", name="floor_reference", type="plane", size="3 3 0.1",
        rgba=".22 .25 .29 1", contype="0", conaffinity="0",
    )

    tendons = ET.SubElement(root, "tendon")
    rope = ET.SubElement(
        tendons, "spatial", name="suspension_rope", limited="true",
        range=f"0 {ROPE_LENGTH}", width="0.009", rgba="1 .6 .1 1",
    )
    ET.SubElement(rope, "site", site="suspension_anchor")
    ET.SubElement(rope, "site", site="suspension_hook")

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    initial = mujoco.MjData(model)
    mujoco.mj_forward(model, initial)
    anchor = model.site("suspension_anchor")
    anchor.pos[:] = initial.site("suspension_hook").xpos
    anchor.pos[2] += ROPE_LENGTH
    return model


def step(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Shorten the maximum rope length smoothly over the lift interval."""
    progress = min(data.time / LIFT_TIME, 1.0)
    progress = progress * progress * (3.0 - 2.0 * progress)
    model.tendon_range[model.tendon("suspension_rope").id, 1] = ROPE_LENGTH - LIFT_DISTANCE * progress
    mujoco.mj_step(model, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run four simulated seconds without a viewer.")
    args = parser.parse_args()

    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial_height = float(data.body("pelvis").xpos[2])

    if args.headless:
        while data.time < 4.0:
            step(model, data)
        mujoco.mj_forward(model, data)
        final_height = float(data.body("pelvis").xpos[2])
        print(f"Pelvis height: {initial_height:.3f} m -> {final_height:.3f} m")
        return

    from mujoco import viewer

    with viewer.launch_passive(model, data) as window:
        window.cam.lookat[:] = (0, 0, 1.25)
        window.cam.distance = 3.5
        window.cam.elevation = -12
        window.opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = True
        steps_per_frame = max(1, round(1 / (60 * model.opt.timestep)))
        while window.is_running():
            frame_start = time.monotonic()
            with window.lock():
                for _ in range(steps_per_frame):
                    step(model, data)
            window.sync()
            time.sleep(max(0, steps_per_frame * model.opt.timestep - (time.monotonic() - frame_start)))


if __name__ == "__main__":
    main()
