"""Read and reference the supplied five-body USD; never rewrite the source asset."""

import hashlib
from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
import isaaclab.sim as sim_utils
from .protocol import WHEELS

SUFFIX = dict(zip(WHEELS, ("FL", "FR", "RL", "RR")))
MAPPING = {w: {"joint": f"wheel_{s}_joint", "body": f"wheel_{s}", "suspension": None} for w, s in SUFFIX.items()}


def audit_source(path):
    path = Path(path).resolve(strict=True)
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    if not root:
        raise ValueError("Five-body USD has no default prim")
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Expected SI, Z-up USD")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    xforms = UsdGeom.XformCache()
    rigid = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(rigid) != 5:
        raise ValueError(f"Expected five rigid bodies, found {len(rigid)}")
    audit = {"usd_path": str(path), "usd_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "default_prim": str(root.GetPath()), "meters_per_unit": 1., "rigid_body_count": 5,
             "mass_sum_kg": sum(UsdPhysics.MassAPI(p).GetMassAttr().Get() for p in rigid), "wheels": {}}
    for wheel, mapping in MAPPING.items():
        body = stage.GetPrimAtPath(root.GetPath().AppendChild(mapping["body"]))
        matches = [p for p in stage.Traverse() if p.GetName() == mapping["joint"] and p.IsA(UsdPhysics.RevoluteJoint)]
        if not body or len(matches) != 1:
            raise ValueError(f"Missing wheel mapping: {mapping}")
        joint = UsdPhysics.RevoluteJoint(matches[0])
        if joint.GetAxisAttr().Get() != "Y" or joint.GetLocalRot1Attr().Get() != Gf.Quatf(1):
            raise ValueError("Unverified wheel-axis rotation; stop instead of assuming torque direction")
        if joint.GetBody1Rel().GetTargets() != [body.GetPath()]:
            raise ValueError("Wheel joint body1 mismatch")
        transform = xforms.GetLocalToWorldTransform(body)
        rotation = transform.ExtractRotationMatrix()
        if not np.allclose(np.array(rotation), np.eye(3), atol=1e-6):
            raise ValueError("Non-identity wheel rotation needs explicit coordinate adaptation")
        center = np.array(transform.ExtractTranslation())
        bbox = cache.ComputeWorldBound(body).ComputeAlignedRange()
        radius = max(abs(bbox.GetMax()[2]-center[2]), abs(bbox.GetMin()[2]-center[2]))
        inertia = list(UsdPhysics.MassAPI(body).GetDiagonalInertiaAttr().Get())
        axes = UsdPhysics.MassAPI(body).GetPrincipalAxesAttr().Get()
        if axes != Gf.Quatf(1) or not np.isclose(radius, .03725, atol=1e-5) or not np.isclose(inertia[1], 1.6373237e-4, rtol=1e-4):
            raise ValueError(f"Unexpected wheel radius/inertia: {wheel}: {radius}, {inertia}, {axes}")
        drive = UsdPhysics.DriveAPI(matches[0], "angular")
        audit["wheels"][wheel] = {**mapping, "center_m": center.tolist(), "radius_m": float(radius),
            "width_m": float(bbox.GetMax()[1]-bbox.GetMin()[1]), "axis_body": [0.,1.,0.], "forward_sign": 1,
            "inertia_diagonal_kg_m2": inertia, "axle_inertia_kg_m2": inertia[1],
            "source_drive_stiffness": drive.GetStiffnessAttr().Get(), "source_drive_damping": drive.GetDampingAttr().Get(),
            "source_drive_max_force": drive.GetMaxForceAttr().Get()}
    centers = {w: np.array(audit["wheels"][w]["center_m"]) for w in WHEELS}
    audit["wheelbase_m"] = float(centers["front_left"][0]-centers["rear_left"][0])
    audit["physical_track_m"] = float(centers["front_left"][1]-centers["front_right"][1])
    if not np.allclose([audit["wheelbase_m"], audit["physical_track_m"]], [.154, .153], atol=1e-6):
        raise ValueError("Unexpected five-body geometry")
    return audit


def spawn_five_body(prim_path, cfg, translation=None, orientation=None):
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation)
    for child in Usd.PrimRange(prim):
        if child.IsA(UsdPhysics.RevoluteJoint) and child.HasAPI(UsdPhysics.DriveAPI, "angular"):
            drive = UsdPhysics.DriveAPI(child, "angular")
            drive.GetStiffnessAttr().Set(0.)
            drive.GetDampingAttr().Set(0.)
            drive.GetTargetVelocityAttr().Set(0.)
            child.RemoveAPI(UsdPhysics.DriveAPI, "angular")
    return prim


def spawn_ground_five_body(prim_path, cfg, translation=None, orientation=None):
    """Explicit high-traction collision bindings in the runtime layer, not source USD."""
    prim = spawn_five_body(prim_path, cfg, translation, orientation)
    material_path = str(prim.GetPath()) + "/node1_high_traction"
    material = sim_utils.RigidBodyMaterialCfg(static_friction=.8, dynamic_friction=.6,
                                            restitution=0., friction_combine_mode="min")
    material.func(material_path, material)
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.CollisionAPI):
            sim_utils.bind_physics_material(str(child.GetPath()), material_path)
    return prim
