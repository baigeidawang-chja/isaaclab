"""Uniform inclined three-tile scene. All geometry is offline, never a control input."""

import copy
import json
from pathlib import Path
import numpy as np


def settings():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


def frame(grade_percent):
    theta = np.arctan(float(grade_percent)/100.)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])


def quaternion(grade_percent):
    theta = np.arctan(float(grade_percent)/100.)
    return (float(np.cos(theta/2)), 0., float(-np.sin(theta/2)), 0.)


def local_config(cfg):
    result = copy.deepcopy(cfg)
    g = result["geometry"]
    for old, new in (("start_s_m", "start_x_m"), ("end_s_m", "end_x_m"),
                     ("ground_s_min_m", "ground_x_min_m"), ("ground_s_max_m", "ground_x_max_m")):
        g[new] = g.pop(old)
    result["conditions"] = {"A": cfg["conditions"]["dry"], "O": cfg["conditions"]["oil"]}
    return result


def spawn_tiles(cfg, condition, grade_percent):
    from pxr import Gf, UsdGeom
    from isaacsim.core.utils.stage import get_current_stage
    from .long_strip import spawn_tiles as spawn_flat
    expected = spawn_flat(local_config(cfg), "A" if condition == "dry" else "O")
    if grade_percent:
        ground = get_current_stage().GetPrimAtPath("/World/ground")
        q = quaternion(grade_percent)
        UsdGeom.Xformable(ground).AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
    return expected


def audit_tiles(cfg, condition, grade_percent, robot):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema
    from isaacsim.core.utils.stage import get_current_stage
    from .long_strip import tile_specs
    stage = get_current_stage()
    rotation = frame(grade_percent)
    cache = UsdGeom.XformCache()
    g = cfg["geometry"]
    results = []
    for name, a, b, ya, yb in tile_specs(local_config(cfg)):
        root = "/World/ground/"+name
        body = stage.GetPrimAtPath(root)
        prim = stage.GetPrimAtPath(root+"/geometry/mesh")
        matrix = cache.GetLocalToWorldTransform(prim)
        # Cuboid is a Cube; transformed corners audit the actual collision geometry.
        half = float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
        corners = np.array([matrix.Transform(Gf.Vec3d(x,y,z)) for x in (-half,half)
                            for y in (-half,half) for z in (-half,half)])
        local = corners @ rotation
        if not np.allclose(local.min(axis=0), [a,ya,-g["thickness_m"]], rtol=0,atol=1e-6) or not np.allclose(local.max(axis=0), [b,yb,0.],rtol=0,atol=1e-6):
            raise RuntimeError(f"Inclined tile bounds disagree: {root}, {local}")
        normal = np.array(matrix.TransformDir(Gf.Vec3d(0,0,1)))
        normal /= np.linalg.norm(normal)
        if not np.allclose(normal,rotation[:,2],rtol=0,atol=1e-7):
            raise RuntimeError("Collision top normal differs from registered uphill frame")
        if not UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get():
            raise RuntimeError("Ground is not immobile")
        view = robot._physics_sim_view.create_rigid_body_view(root)
        if view.count != 1: raise RuntimeError("Missing PhysX ground actor")
        material = view.get_material_properties()[0].cpu().numpy()
        expected = cfg["conditions"][condition if name == "strip" else "dry"]
        if not np.allclose(material,[*expected,0.],rtol=0,atol=1e-6):
            raise RuntimeError("Incorrect active PhysX material")
        api = PhysxSchema.PhysxCollisionAPI(prim)
        if not np.allclose([api.GetContactOffsetAttr().Get(),api.GetRestOffsetAttr().Get()],
                           [g["contact_offset_m"],g["rest_offset_m"]]):
            raise RuntimeError("Contact offsets changed")
        results.append(dict(name=name,collision_path=str(prim.GetPath()),world_corners_m=corners.tolist(),
            slope_bounds_min_m=local.min(axis=0).tolist(),slope_bounds_max_m=local.max(axis=0).tolist(),
            actual_normal_world=normal.tolist(),physx_material=material.tolist(),shape_count=int(view.max_shapes)))
    collisions = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/ground")) if p.HasAPI(UsdPhysics.CollisionAPI)]
    if set(collisions) != {r["collision_path"] for r in results}: raise RuntimeError("Unexpected ground collider")
    planes = [p for p in stage.Traverse() if p.GetTypeName() == "Plane" and p.HasAPI(UsdPhysics.CollisionAPI)]
    if planes: raise RuntimeError("Unexpected infinite ground plane")
    seams = [float(results[i+1]["slope_bounds_min_m"][0]-results[i]["slope_bounds_max_m"][0]) for i in range(2)]
    if max(abs(x) for x in seams)>1e-6: raise RuntimeError("Ground seam discontinuity")
    return dict(tiles=results,grade_percent=grade_percent,angle_deg=float(np.degrees(np.arctan(grade_percent/100))),
        tangent_world=rotation[:,0].tolist(),normal_world=rotation[:,2].tolist(),seam_gaps_m=seams,
        no_infinite_ground=True,single_uniform_slope=True,no_grade_change_at_material_entry=True,
        geometry_status="Adjacent rotated cuboids; shared top plane; geometry tolerance1um. No external force/drag.")


def validate_seal(path, cfg, grade_percent, offset):
    from .long_strip import digest
    path = Path(path).resolve(strict=True)
    seal = json.loads(path.read_text())
    if seal["configuration"] != cfg or seal["config_sha256"] != digest(Path(__file__).with_suffix(".json")):
        raise RuntimeError("Slope configuration changed after dry assessment")
    if seal["grade_percent"] != grade_percent or seal["offset_m"] != offset or not seal["integrity_passed"]:
        raise RuntimeError("Wrong grade/offset or invalid dry evidence")
    for file, sha in seal["dry_raw_hashes"].items():
        if digest(Path(seal["dry_run"])/file) != sha: raise RuntimeError(f"Dry evidence changed: {file}")
    repo = Path(__file__).resolve().parents[6]
    for file, sha in seal["runtime_source_hashes"].items():
        if digest(repo/file) != sha: raise RuntimeError(f"Frozen source changed: {file}")
    return dict(path=str(path),sha256=digest(path),dry_run=seal["dry_run"],dry_gate=seal["dry_gate"],
                config_sha256=seal["config_sha256"],dry_failure_disables_target_attribution=not all(seal["dry_gate"].values()))
