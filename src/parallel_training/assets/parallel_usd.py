"""PhysX-specific USD edits for the spatial parallel ankle."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from isaaclab.sim.spawners.from_files.from_files_cfg import MjcfFileCfg
from isaaclab.sim.utils.prims import clone

if TYPE_CHECKING:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

_SIDES = ("left", "right")
_CHAINS = ("a", "b")

@dataclass(frozen=True)
class _ChainEdit:
    joint: UsdPhysics.SphericalJoint
    site0: Usd.Prim
    site1: Usd.Prim
    body0: Usd.Prim
    body1: Usd.Prim
    local_pos0: Gf.Vec3f
    local_pos1: Gf.Vec3f


def _find_unique_descendant(root: Usd.Prim, name: str) -> Usd.Prim:
    from pxr import Usd  # noqa: PLC0415

    matches = [prim for prim in Usd.PrimRange(root) if prim.GetName() == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one prim named {name!r} below {root.GetPath()}, found {len(matches)}")
    return matches[0]


def _require_rigid_body(prim: Usd.Prim, description: str) -> Usd.Prim:
    from pxr import UsdPhysics  # noqa: PLC0415

    if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError(f"{description} {prim.GetPath() if prim else '<invalid>'} has no RigidBodyAPI")
    return prim


def _owning_rigid_body(site: Usd.Prim, robot_root: Usd.Prim) -> Usd.Prim:
    from pxr import UsdPhysics  # noqa: PLC0415

    prim = site
    while prim and prim.GetPath().HasPrefix(robot_root.GetPath()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return prim
        if prim == robot_root:
            break
        prim = prim.GetParent()
    raise ValueError(f"Site {site.GetPath()} has no owning rigid body below {robot_root.GetPath()}")


def _collision_shapes_owned_by(body: Usd.Prim, robot_root: Usd.Prim) -> list[Usd.Prim]:
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    shapes = [
        prim
        for prim in Usd.PrimRange(body)
        if prim.HasAPI(UsdPhysics.CollisionAPI) and _owning_rigid_body(prim, robot_root) == body
    ]
    if not shapes:
        raise ValueError(f"Rigid body {body.GetPath()} has no collision shapes")
    return shapes


def _require_spherical_joint(root: Usd.Prim, name: str) -> UsdPhysics.SphericalJoint:
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    matches = [
        UsdPhysics.SphericalJoint(prim)
        for prim in Usd.PrimRange(root)
        if prim.GetName() == name and prim.GetTypeName() == "PhysicsSphericalJoint"
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one spherical joint named {name!r} below {root.GetPath()}, found {len(matches)}")
    return matches[0]


def _one_target(joint: UsdPhysics.SphericalJoint, endpoint: int, description: str) -> Usd.Prim:
    relation = joint.GetBody0Rel() if endpoint == 0 else joint.GetBody1Rel()
    targets = relation.GetTargets()
    if len(targets) != 1:
        raise ValueError(f"Expected one body{endpoint} target for {description}, found {len(targets)}")
    prim = joint.GetPrim().GetStage().GetPrimAtPath(targets[0])
    if not prim:
        raise ValueError(f"Invalid body{endpoint} target {targets[0]} for {description}")
    return prim


def _validate_pair_target(
    actual: Usd.Prim, expected_site: Usd.Prim, expected_body: Usd.Prim, description: str
) -> None:
    if actual.GetPath() not in (expected_site.GetPath(), expected_body.GetPath()):
        raise ValueError(
            f"Unexpected {description} target {actual.GetPath()}; expected site {expected_site.GetPath()} "
            f"or owning body {expected_body.GetPath()}"
        )


def _local_anchor(cache: UsdGeom.XformCache, site: Usd.Prim, body: Usd.Prim) -> Gf.Vec3f:
    from pxr import Gf  # noqa: PLC0415

    world_point = cache.GetLocalToWorldTransform(site).Transform(Gf.Vec3d(0.0))
    body_from_world = cache.GetLocalToWorldTransform(body).GetInverse()
    point = body_from_world.Transform(world_point)
    return Gf.Vec3f(point)


def _apply_rod_joint_losses(joint: UsdPhysics.SphericalJoint, *, use_axis_friction: bool = True) -> None:
    """Restore imported MJCF passive losses using PhysX's per-axis torque units.

    MJCF damping is torque per radian/second; USD angular viscous friction is
    torque per degree/second. Legacy physxJoint:jointFriction is dimensionless
    and cannot represent MJCF's frictionloss torque.
    """
    from pxr import Sdf, UsdPhysics  # noqa: PLC0415

    prim = joint.GetPrim()
    damping = prim.GetAttribute("mjc:damping").Get() or 0.0
    friction = prim.GetAttribute("mjc:frictionloss").Get() or 0.0
    if not math.isfinite(damping) or not math.isfinite(friction) or min(damping, friction) < 0:
        raise ValueError(f"Invalid passive losses on {prim.GetPath()}: damping={damping}, friction={friction}")
    if not use_axis_friction:
        # Kit versions without PhysxJointAxisAPI only expose load-dependent,
        # dimensionless joint friction. This independent coefficient is an
        # approximation, not a unit conversion of MJCF frictionloss (N*m).
        prim.AddAppliedSchema("PhysxJointAPI")
        prim.CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float, custom=False).Set(0.001)
        for axis in ("rotX", "rotY", "rotZ"):
            drive = UsdPhysics.DriveAPI.Apply(prim, axis)
            drive.CreateTypeAttr().Set("force")
            drive.CreateStiffnessAttr().Set(0.0)
            drive.CreateDampingAttr().Set(damping * math.pi / 180.0)
            drive.CreateTargetVelocityAttr().Set(0.0)
            drive.CreateMaxForceAttr().Set(float("inf"))
        return
    for axis in ("rotX", "rotY", "rotZ"):
        prim.AddAppliedSchema(f"PhysxJointAxisAPI:{axis}")
        for name, value in (
            ("staticFrictionEffort", friction),
            ("dynamicFrictionEffort", friction),
            ("viscousFrictionCoefficient", damping * math.pi / 180.0),
        ):
            prim.CreateAttribute(f"physxJointAxis:{axis}:{name}", Sdf.ValueTypeNames.Float, custom=False).Set(value)


def apply_parallel_ankle_physx_topology(
    robot_prim: Usd.Prim, *, use_axis_friction: bool = True
) -> None:
    """Keep rods in the articulation and exclude each rod-to-foot loop joint.

    The MJCF converter represents equality-connect endpoint frames as site prims. PhysX joint body
    relationships must identify rigid bodies, with local positions carrying the site anchor offsets.
    This stage-local edit leaves the source MJCF and spherical joint types unchanged.
    """
    from pxr import Usd, UsdGeom, UsdPhysics  # noqa: PLC0415

    if not robot_prim or not robot_prim.IsValid():
        raise ValueError("robot_prim must be a valid spawned robot prim")

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    rod_joints: list[UsdPhysics.SphericalJoint] = []
    chain_edits: list[_ChainEdit] = []
    collision_pairs: list[tuple[Usd.Prim, Usd.Prim]] = []
    knee_foot_shape_pairs: list[tuple[Usd.Prim, Usd.Prim]] = []

    # Preflight every rod and chain endpoint before writing any USD attribute.
    for side in _SIDES:
        for chain in _CHAINS:
            rocker = _require_rigid_body(
                _find_unique_descendant(robot_prim, f"{side}_ankle_rocker_{chain}_link"), "Rocker body"
            )
            rod = _require_rigid_body(
                _find_unique_descendant(robot_prim, f"{side}_ankle_rod_{chain}_link"), "Rod body"
            )
            rod_joint_name = f"{side}_ankle_rod_{chain}_joint"
            rod_joint = _require_spherical_joint(robot_prim, rod_joint_name)
            rod_body0 = _require_rigid_body(_one_target(rod_joint, 0, rod_joint_name), f"{rod_joint_name} body0")
            rod_body1 = _require_rigid_body(_one_target(rod_joint, 1, rod_joint_name), f"{rod_joint_name} body1")
            if {rod_body0.GetPath(), rod_body1.GetPath()} != {rocker.GetPath(), rod.GetPath()}:
                raise ValueError(
                    f"Unexpected bodies on {rod_joint_name}: {rod_body0.GetPath()}, {rod_body1.GetPath()}"
                )
            rod_joints.append(rod_joint)
            collision_pairs.append((rocker, rod))

            chain_name = f"{side}_chain_{chain}"
            joint = _require_spherical_joint(robot_prim, chain_name)
            site0 = _find_unique_descendant(robot_prim, f"{chain_name}_a_site")
            site1 = _find_unique_descendant(robot_prim, f"{chain_name}_b_site")
            body0 = _require_rigid_body(_owning_rigid_body(site0, robot_prim), f"{chain_name} site0 owner")
            body1 = _require_rigid_body(_owning_rigid_body(site1, robot_prim), f"{chain_name} site1 owner")
            _validate_pair_target(_one_target(joint, 0, chain_name), site0, body0, f"{chain_name} body0")
            _validate_pair_target(_one_target(joint, 1, chain_name), site1, body1, f"{chain_name} body1")
            chain_edits.append(
                _ChainEdit(
                    joint=joint,
                    site0=site0,
                    site1=site1,
                    body0=body0,
                    body1=body1,
                    local_pos0=_local_anchor(cache, site0, body0),
                    local_pos1=_local_anchor(cache, site1, body1),
                )
            )
            collision_pairs.append((body0, body1))

        knee = _require_rigid_body(_find_unique_descendant(robot_prim, f"{side}_knee_link"), "Knee body")
        ankle_roll = _require_rigid_body(
            _find_unique_descendant(robot_prim, f"{side}_ankle_roll_link"), "Ankle roll body"
        )
        knee_shapes = _collision_shapes_owned_by(knee, robot_prim)
        ankle_roll_shapes = _collision_shapes_owned_by(ankle_roll, robot_prim)
        knee_foot_shape_pairs.extend(
            (knee_shape, foot_shape) for knee_shape in knee_shapes for foot_shape in ankle_roll_shapes
        )

    for joint in rod_joints:
        joint.CreateExcludeFromArticulationAttr().Set(False)
        joint.CreateCollisionEnabledAttr().Set(False)
        _apply_rod_joint_losses(joint, use_axis_friction=use_axis_friction)

    for edit in chain_edits:
        edit.joint.GetBody0Rel().SetTargets([edit.body0.GetPath()])
        edit.joint.GetBody1Rel().SetTargets([edit.body1.GetPath()])
        edit.joint.CreateLocalPos0Attr().Set(edit.local_pos0)
        edit.joint.CreateLocalPos1Attr().Set(edit.local_pos1)
        edit.joint.CreateExcludeFromArticulationAttr().Set(True)
        edit.joint.CreateCollisionEnabledAttr().Set(False)

    for body0, body1 in collision_pairs:
        filtered_pairs = UsdPhysics.FilteredPairsAPI.Apply(body0).CreateFilteredPairsRel()
        if body1.GetPath() not in filtered_pairs.GetTargets():
            filtered_pairs.AddTarget(body1.GetPath())

    for knee_shape, foot_shape in knee_foot_shape_pairs:
        filtered_pairs = UsdPhysics.FilteredPairsAPI.Apply(knee_shape).CreateFilteredPairsRel()
        if foot_shape.GetPath() not in filtered_pairs.GetTargets():
            filtered_pairs.AddTarget(foot_shape.GetPath())


@clone
def spawn_parallel_mjcf(
    prim_path: str,
    cfg: MjcfFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
) -> Usd.Prim:
    """Spawn the converted MJCF and apply the PhysX-only parallel ankle topology."""
    from pxr import PhysxSchema  # noqa: PLC0415

    from isaaclab.sim.spawners.from_files.from_files import spawn_from_mjcf  # noqa: PLC0415

    use_axis_friction = hasattr(PhysxSchema, "PhysxJointAxisAPI")

    robot_prim = spawn_from_mjcf(prim_path, cfg, translation=translation, orientation=orientation)
    apply_parallel_ankle_physx_topology(
        robot_prim,
        use_axis_friction=use_axis_friction,
    )
    friction_mode = "MJCF friction torque" if use_axis_friction else "legacy friction coefficient=0.001 (approximation)"
    print(f"[PhysX passive joints] Restored MJCF rod damping; {friction_mode}", flush=True)
    return robot_prim
