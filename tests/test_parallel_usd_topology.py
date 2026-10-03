"""Regression tests for the PhysX-specific parallel ankle USD topology."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from parallel_training.assets.parallel import MJCF_PATH, PARALLEL_ROBOT_CFG
from parallel_training.assets.parallel_usd import apply_parallel_ankle_physx_topology, spawn_parallel_mjcf
from parallel_training.tasks.amp.config.parallel.env_cfg import VelocityEnvCfg

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from check_parallel_physx_topology import configure_probe_env, rod_length_errors  # noqa: E402

SIDES = ("left", "right")
CHAINS = ("a", "b")


def _define_body(
    stage: Usd.Stage,
    path: str,
    translate: tuple[float, float, float],
    rotate: tuple[float, float, float],
):
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(*translate))
    xform.AddRotateXYZOp().Set(Gf.Vec3f(*rotate))
    return prim


def _define_site(
    stage: Usd.Stage,
    path: str,
    translate: tuple[float, float, float],
    rotate: tuple[float, float, float],
):
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(*translate))
    xform.AddRotateXYZOp().Set(Gf.Vec3f(*rotate))
    return prim


def _world_origin(stage: Usd.Stage, path: str) -> Gf.Vec3d:
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    return cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).Transform(Gf.Vec3d(0.0))


def _make_stage(*, nested_rod_joints: bool = False) -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Robot")
    UsdGeom.Scope.Define(stage, "/Robot/Geometry")
    UsdGeom.Scope.Define(stage, "/Robot/Physics")

    for side_index, side in enumerate(SIDES):
        side_y = 0.12 if side == "left" else -0.12
        body_paths = {
            f"{side}_knee_link": f"/Robot/Geometry/{side}_knee_link",
            f"{side}_ankle_rocker_a_link": f"/Robot/Geometry/{side}_ankle_rocker_a_link",
            f"{side}_ankle_rocker_b_link": f"/Robot/Geometry/{side}_ankle_rocker_b_link",
            f"{side}_ankle_rod_a_link": f"/Robot/Geometry/{side}_ankle_rod_a_link",
            f"{side}_ankle_rod_b_link": f"/Robot/Geometry/{side}_ankle_rod_b_link",
            f"{side}_ankle_roll_link": f"/Robot/Geometry/{side}_ankle_roll_link",
        }
        for index, path in enumerate(body_paths.values()):
            _define_body(
                stage,
                path,
                (0.03 * index, side_y, 0.02 * (side_index + 1)),
                (7.0 + index, -11.0 + side_index, 19.0 - index),
            )

        for body_name in (f"{side}_knee_link", f"{side}_ankle_roll_link"):
            collision_path = f"{body_paths[body_name]}/{body_name}_collision"
            collision = UsdGeom.Cube.Define(stage, collision_path).GetPrim()
            UsdPhysics.CollisionAPI.Apply(collision)

        for chain_index, chain in enumerate(CHAINS):
            rod_body = body_paths[f"{side}_ankle_rod_{chain}_link"]
            rocker_body = body_paths[f"{side}_ankle_rocker_{chain}_link"]
            foot_body = body_paths[f"{side}_ankle_roll_link"]
            rod_joint_path = (
                f"{rod_body}/{side}_ankle_rod_{chain}_joint"
                if nested_rod_joints
                else f"/Robot/Physics/{side}_ankle_rod_{chain}_joint"
            )
            rod_joint = UsdPhysics.SphericalJoint.Define(stage, rod_joint_path)
            rod_joint.GetPrim().CreateAttribute("mjc:damping", Sdf.ValueTypeNames.Double).Set(0.0001)
            rod_joint.GetPrim().CreateAttribute("mjc:frictionloss", Sdf.ValueTypeNames.Double).Set(0.001)
            rod_joint.CreateBody0Rel().SetTargets([stage.GetPrimAtPath(rocker_body).GetPath()])
            rod_joint.CreateBody1Rel().SetTargets([stage.GetPrimAtPath(rod_body).GetPath()])
            rod_joint.CreateExcludeFromArticulationAttr().Set(False)

            site0_path = f"{rod_body}/{side}_chain_{chain}_a_site"
            site1_path = f"{foot_body}/{side}_chain_{chain}_b_site"
            _define_site(
                stage,
                site0_path,
                (0.014 + 0.003 * chain_index, -0.006, -0.09 - 0.01 * chain_index),
                (15.0, 3.0 + chain_index, -8.0),
            )
            _define_site(
                stage,
                site1_path,
                (-0.041 + 0.002 * chain_index, 0.033 - 0.004 * chain_index, 0.001),
                (-4.0, 12.0, 21.0 + chain_index),
            )
            chain_joint = UsdPhysics.SphericalJoint.Define(stage, f"/Robot/Physics/{side}_chain_{chain}")
            chain_joint.CreateBody0Rel().SetTargets([stage.GetPrimAtPath(site0_path).GetPath()])
            chain_joint.CreateBody1Rel().SetTargets([stage.GetPrimAtPath(site1_path).GetPath()])
            chain_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0))
            chain_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
            chain_joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0))
            chain_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))

    return stage


def _chain_anchor_world(stage: Usd.Stage, name: str, endpoint: int) -> Gf.Vec3d:
    joint = UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}")
    body_path = joint.GetBody0Rel() if endpoint == 0 else joint.GetBody1Rel()
    body_path = body_path.GetTargets()[0]
    local_attr = joint.GetLocalPos0Attr() if endpoint == 0 else joint.GetLocalPos1Attr()
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    return cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body_path)).Transform(Gf.Vec3d(*local_attr.Get()))


def test_chain_constraints_target_rigid_bodies_at_the_original_site_anchors():
    stage = _make_stage()
    expected = {
        (f"{side}_chain_{chain}", endpoint): _world_origin(
            stage,
            f"/Robot/Geometry/{side}_ankle_rod_{chain}_link/{side}_chain_{chain}_a_site"
            if endpoint == 0
            else f"/Robot/Geometry/{side}_ankle_roll_link/{side}_chain_{chain}_b_site",
        )
        for side in SIDES
        for chain in CHAINS
        for endpoint in (0, 1)
    }

    apply_parallel_ankle_physx_topology(stage.GetPrimAtPath("/Robot"))

    for side in SIDES:
        for chain in CHAINS:
            joint = UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{side}_chain_{chain}")
            body0 = joint.GetBody0Rel().GetTargets()[0]
            body1 = joint.GetBody1Rel().GetTargets()[0]
            assert body0 == f"/Robot/Geometry/{side}_ankle_rod_{chain}_link"
            assert body1 == f"/Robot/Geometry/{side}_ankle_roll_link"
            assert UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(body0))
            assert UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(body1))
            for endpoint in (0, 1):
                actual = _chain_anchor_world(stage, f"{side}_chain_{chain}", endpoint)
                assert (actual - expected[(f"{side}_chain_{chain}", endpoint)]).GetLength() < 1e-8


def test_foot_closure_joints_are_excluded_while_rod_joints_remain_in_articulation():
    stage = _make_stage()

    apply_parallel_ankle_physx_topology(stage.GetPrimAtPath("/Robot"))

    for side in SIDES:
        for chain in CHAINS:
            rod_joint = UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{side}_ankle_rod_{chain}_joint")
            closure_joint = UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{side}_chain_{chain}")
            assert rod_joint.GetExcludeFromArticulationAttr().Get() is False
            assert closure_joint.GetExcludeFromArticulationAttr().Get() is True
            assert rod_joint.GetPrim().GetTypeName() == "PhysicsSphericalJoint"
            assert closure_joint.GetPrim().GetTypeName() == "PhysicsSphericalJoint"


def test_rod_ball_joints_restore_mjcf_losses_in_physx_angular_units():
    stage = _make_stage()

    apply_parallel_ankle_physx_topology(stage.GetPrimAtPath("/Robot"))

    for side in SIDES:
        for chain in CHAINS:
            prim = stage.GetPrimAtPath(f"/Robot/Physics/{side}_ankle_rod_{chain}_joint")
            for axis in ("rotX", "rotY", "rotZ"):
                # Host USD-core does not register Kit's PhysX schemas. Verify authored API metadata.
                assert f"PhysxJointAxisAPI:{axis}" in prim.GetMetadata("apiSchemas").GetAppliedItems()
                prefix = f"physxJointAxis:{axis}:"
                assert prim.GetAttribute(prefix + "staticFrictionEffort").Get() == pytest.approx(0.001)
                assert prim.GetAttribute(prefix + "dynamicFrictionEffort").Get() == pytest.approx(0.001)
                assert prim.GetAttribute(prefix + "viscousFrictionCoefficient").Get() == pytest.approx(
                    0.0001 * 3.141592653589793 / 180.0
                )


def test_legacy_physx_uses_implicit_rod_damping_and_independent_friction_coefficient():
    stage = _make_stage()
    apply_parallel_ankle_physx_topology(stage.GetPrimAtPath("/Robot"), use_axis_friction=False)

    for side in SIDES:
        for chain in CHAINS:
            prim = stage.GetPrimAtPath(f"/Robot/Physics/{side}_ankle_rod_{chain}_joint")
            assert prim.GetAttribute("physxJoint:jointFriction").Get() == pytest.approx(0.001)
            for axis in ("rotX", "rotY", "rotZ"):
                drive = UsdPhysics.DriveAPI.Get(prim, axis)
                assert drive.GetTypeAttr().Get() == "force"
                assert drive.GetStiffnessAttr().Get() == 0.0
                assert drive.GetTargetVelocityAttr().Get() == 0.0
                assert drive.GetDampingAttr().Get() == pytest.approx(0.0001 * 3.141592653589793 / 180.0)


def test_converter_style_nested_rod_joints_stay_in_articulation():
    stage = _make_stage(nested_rod_joints=True)

    apply_parallel_ankle_physx_topology(stage.GetPrimAtPath("/Robot"))

    for side in SIDES:
        for chain in CHAINS:
            path = f"/Robot/Geometry/{side}_ankle_rod_{chain}_link/{side}_ankle_rod_{chain}_joint"
            joint = UsdPhysics.SphericalJoint.Get(stage, path)
            assert joint.GetExcludeFromArticulationAttr().Get() is False
            closure_joint = UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{side}_chain_{chain}")
            assert closure_joint.GetExcludeFromArticulationAttr().Get() is True


def test_only_ball_joint_neighbors_get_explicit_pairwise_collision_filters():
    stage = _make_stage()

    apply_parallel_ankle_physx_topology(stage.GetPrimAtPath("/Robot"))
    apply_parallel_ankle_physx_topology(stage.GetPrimAtPath("/Robot"))

    filtered = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/Robot")):
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            targets = UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
            filtered[prim.GetName()] = [stage.GetPrimAtPath(path).GetName() for path in targets]

    assert filtered == {
        f"{side}_ankle_rocker_{chain}_link": [f"{side}_ankle_rod_{chain}_link"]
        for side in SIDES
        for chain in CHAINS
    } | {
        f"{side}_ankle_rod_{chain}_link": [f"{side}_ankle_roll_link"]
        for side in SIDES
        for chain in CHAINS
    } | {
        f"{side}_knee_link_collision": [f"{side}_ankle_roll_link_collision"]
        for side in SIDES
    }


def test_topology_edit_is_idempotent():
    stage = _make_stage()
    robot_prim = stage.GetPrimAtPath("/Robot")
    apply_parallel_ankle_physx_topology(robot_prim)
    first_state = {
        name: (
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetBody0Rel().GetTargets(),
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetBody1Rel().GetTargets(),
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetLocalPos0Attr().Get(),
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetLocalPos1Attr().Get(),
        )
        for side in SIDES
        for chain in CHAINS
        for name in (f"{side}_chain_{chain}",)
    }

    apply_parallel_ankle_physx_topology(robot_prim)

    for name, expected in first_state.items():
        joint = UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}")
        actual = (
            joint.GetBody0Rel().GetTargets(),
            joint.GetBody1Rel().GetTargets(),
            joint.GetLocalPos0Attr().Get(),
            joint.GetLocalPos1Attr().Get(),
        )
        assert actual == expected


def test_missing_site_fails_before_any_stage_mutation():
    stage = _make_stage()
    stage.RemovePrim("/Robot/Geometry/right_ankle_roll_link/right_chain_b_b_site")
    before = {
        name: (
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetBody0Rel().GetTargets(),
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetBody1Rel().GetTargets(),
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetLocalPos0Attr().Get(),
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetLocalPos1Attr().Get(),
        )
        for side in SIDES
        for chain in CHAINS
        for name in (f"{side}_chain_{chain}",)
    }
    rod_attrs = {
        f"{side}_ankle_rod_{chain}_joint": UsdPhysics.SphericalJoint.Get(
            stage, f"/Robot/Physics/{side}_ankle_rod_{chain}_joint"
        ).GetExcludeFromArticulationAttr().Get()
        for side in SIDES
        for chain in CHAINS
    }

    with pytest.raises(ValueError, match="right_chain_b_b_site"):
        apply_parallel_ankle_physx_topology(stage.GetPrimAtPath("/Robot"))

    after = {
        name: (
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetBody0Rel().GetTargets(),
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetBody1Rel().GetTargets(),
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetLocalPos0Attr().Get(),
            UsdPhysics.SphericalJoint.Get(stage, f"/Robot/Physics/{name}").GetLocalPos1Attr().Get(),
        )
        for side in SIDES
        for chain in CHAINS
        for name in (f"{side}_chain_{chain}",)
    }
    assert after == before
    assert {
        f"{side}_ankle_rod_{chain}_joint": UsdPhysics.SphericalJoint.Get(
            stage, f"/Robot/Physics/{side}_ankle_rod_{chain}_joint"
        ).GetExcludeFromArticulationAttr().Get()
        for side in SIDES
        for chain in CHAINS
    } == rod_attrs


def test_robot_config_uses_custom_mjcf_spawner_without_changing_converter_options():
    spawn_cfg = PARALLEL_ROBOT_CFG.spawn

    assert spawn_cfg.func is spawn_parallel_mjcf
    assert spawn_cfg.asset_path == str(MJCF_PATH)
    assert spawn_cfg.fix_base is False
    assert spawn_cfg.merge_mesh is False
    assert spawn_cfg.self_collision is False
    assert spawn_cfg.activate_contact_sensors is True
    assert spawn_cfg.import_physics_scene is False
    assert spawn_cfg.run_asset_transformer is False
    assert spawn_cfg.run_multi_physics_conversion is True


def test_rod_length_error_metric_for_closed_and_perturbed_poses():
    ball_centers = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    foot_anchors = ((0.0, 0.0, 0.2), (0.0, 0.0, 0.2))
    lengths = (0.2, 0.2)

    assert rod_length_errors(ball_centers, foot_anchors, lengths) == pytest.approx((0.0, 0.0))
    assert rod_length_errors(ball_centers, ((0.0, 0.0, 0.201), foot_anchors[1]), lengths) == pytest.approx(
        (0.001, 0.0)
    )

    with pytest.raises(ValueError, match="equal counts"):
        rod_length_errors(ball_centers, foot_anchors[:1], lengths)
    with pytest.raises(ValueError, match="positive"):
        rod_length_errors(ball_centers[:1], foot_anchors[:1], (0.0,))


def test_probe_keeps_an_empty_event_manager_for_deterministic_reset():
    cfg = VelocityEnvCfg()

    configure_probe_env(cfg, seed=42, device="cpu")

    assert cfg.events is not None
    assert all(value is None for value in cfg.events.__dict__.values())
    assert cfg.scene.num_envs == 1
    assert cfg.scene.terrain is None
    assert cfg.sim.gravity == (0.0, 0.0, 0.0)
