"""PhysX-specific USD edits for the spatial parallel ankle."""

from __future__ import annotations

from dataclasses import dataclass

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from isaaclab.sim.spawners.from_files.from_files import clone, spawn_from_mjcf
from isaaclab.sim.spawners.from_files.from_files_cfg import MjcfFileCfg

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
    matches = [prim for prim in Usd.PrimRange(root) if prim.GetName() == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one prim named {name!r} below {root.GetPath()}, found {len(matches)}")
    return matches[0]


def _require_rigid_body(prim: Usd.Prim, description: str) -> Usd.Prim:
    if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError(f"{description} {prim.GetPath() if prim else '<invalid>'} has no RigidBodyAPI")
    return prim


def _owning_rigid_body(site: Usd.Prim, robot_root: Usd.Prim) -> Usd.Prim:
    prim = site
    while prim and prim.GetPath().HasPrefix(robot_root.GetPath()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return prim
        if prim == robot_root:
            break
        prim = prim.GetParent()
    raise ValueError(f"Site {site.GetPath()} has no owning rigid body below {robot_root.GetPath()}")


def _require_spherical_joint(stage: Usd.Stage, path: Sdf.Path, description: str) -> UsdPhysics.SphericalJoint:
    joint = UsdPhysics.SphericalJoint.Get(stage, path)
    if not joint:
        raise ValueError(f"Missing spherical joint for {description} at {path}")
    return joint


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
    world_point = cache.GetLocalToWorldTransform(site).Transform(Gf.Vec3d(0.0))
    body_from_world = cache.GetLocalToWorldTransform(body).GetInverse()
    point = body_from_world.Transform(world_point)
    return Gf.Vec3f(point)


def apply_parallel_ankle_physx_topology(robot_prim: Usd.Prim) -> None:
    """Detach rod links from the main articulation and rebind loop anchors to rigid bodies.

    The MJCF converter represents equality-connect endpoint frames as site prims. PhysX joint body
    relationships must identify rigid bodies, with local positions carrying the site anchor offsets.
    This stage-local edit leaves the source MJCF and spherical joint types unchanged.
    """
    if not robot_prim or not robot_prim.IsValid():
        raise ValueError("robot_prim must be a valid spawned robot prim")

    stage = robot_prim.GetStage()
    robot_path = robot_prim.GetPath()
    physics_path = robot_path.AppendChild("Physics")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    rod_joints: list[UsdPhysics.SphericalJoint] = []
    chain_edits: list[_ChainEdit] = []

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
            rod_joint = _require_spherical_joint(
                stage, physics_path.AppendChild(rod_joint_name), rod_joint_name
            )
            rod_body0 = _require_rigid_body(_one_target(rod_joint, 0, rod_joint_name), f"{rod_joint_name} body0")
            rod_body1 = _require_rigid_body(_one_target(rod_joint, 1, rod_joint_name), f"{rod_joint_name} body1")
            if {rod_body0.GetPath(), rod_body1.GetPath()} != {rocker.GetPath(), rod.GetPath()}:
                raise ValueError(
                    f"Unexpected bodies on {rod_joint_name}: {rod_body0.GetPath()}, {rod_body1.GetPath()}"
                )
            rod_joints.append(rod_joint)

            chain_name = f"{side}_chain_{chain}"
            joint = _require_spherical_joint(stage, physics_path.AppendChild(chain_name), chain_name)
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

    for joint in rod_joints:
        joint.CreateExcludeFromArticulationAttr().Set(True)
        joint.CreateCollisionEnabledAttr().Set(False)

    for edit in chain_edits:
        edit.joint.GetBody0Rel().SetTargets([edit.body0.GetPath()])
        edit.joint.GetBody1Rel().SetTargets([edit.body1.GetPath()])
        edit.joint.CreateLocalPos0Attr().Set(edit.local_pos0)
        edit.joint.CreateLocalPos1Attr().Set(edit.local_pos1)
        edit.joint.CreateCollisionEnabledAttr().Set(False)


@clone
def spawn_parallel_mjcf(
    prim_path: str,
    cfg: MjcfFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
) -> Usd.Prim:
    """Spawn the converted MJCF and apply the PhysX-only parallel ankle topology."""
    robot_prim = spawn_from_mjcf(prim_path, cfg, translation=translation, orientation=orientation)
    apply_parallel_ankle_physx_topology(robot_prim)
    return robot_prim
