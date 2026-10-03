from pathlib import Path

import pytest
import torch

from parallel_training.assets.mjcf_markers import load_body_sites, site_positions_in_root_frame

ASSET_MJCF = Path(__file__).parents[1] / "src/parallel_training/assets/data/mjcf/xpang_urdf_aligned.xml"


def test_toe_markers_are_sites_attached_to_ankle_roll_links():
    markers = load_body_sites(ASSET_MJCF, ("left_toe", "right_toe"))

    assert markers["left_toe"].body_name == "left_ankle_roll_link"
    assert markers["right_toe"].body_name == "right_ankle_roll_link"
    assert markers["left_toe"].pos == pytest.approx((0.0953949691412, -0.000141686885686, -0.0279999870953))
    assert markers["right_toe"].pos == pytest.approx((0.0950258106393, -0.000106952088148, -0.0280000006698))


def test_site_positions_are_transformed_from_parent_body_to_root_frame():
    half = 2**-0.5
    parent_pos_w = torch.tensor([[[1.0, 2.0, 3.0]]])
    parent_quat_xyzw = torch.tensor([[[0.0, 0.0, half, half]]])
    root_pos_w = torch.tensor([[0.0, 2.0, 3.0]])
    root_quat_xyzw = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    local_site_pos = torch.tensor([[1.0, 0.0, 0.0]])

    actual = site_positions_in_root_frame(
        parent_pos_w,
        parent_quat_xyzw,
        root_pos_w,
        root_quat_xyzw,
        local_site_pos,
    )

    torch.testing.assert_close(actual, torch.tensor([[[1.0, 1.0, 0.0]]]))
