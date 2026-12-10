"""Matched coplanar strip geometry and dry-run seal, separate from control inputs."""

import hashlib
import json
from pathlib import Path
import numpy as np


def settings():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tile_specs(cfg):
    g=cfg["geometry"]
    edges=[g["ground_x_min_m"],g["start_x_m"],g["end_x_m"],g["ground_x_max_m"]]
    if not all(a<b for a,b in zip(edges,edges[1:])): raise ValueError("Invalid tile order")
    return [(name,a,b,-g["half_width_m"],g["half_width_m"])
            for name,a,b in zip(("approach","strip","exit"),edges,edges[1:])]


def validate_seal(path,cfg):
    path=Path(path).resolve(strict=True)
    seal=json.loads(path.read_text())
    if not all(seal["dry_gate"].values()) or seal["config_sha256"]!=digest(Path(__file__).with_suffix(".json")):
        raise RuntimeError("Dry seal missing passes or configuration changed")
    for file,sha in seal["dry_raw_hashes"].items():
        if digest(Path(seal["dry_run"])/file)!=sha: raise RuntimeError(f"Dry evidence changed: {file}")
    if seal["configuration"]!=cfg: raise RuntimeError("Seal configuration mismatch")
    repo=Path(__file__).resolve().parents[6]
    for file,sha in seal["runtime_source_hashes"].items():
        if digest(repo/file)!=sha: raise RuntimeError(f"Frozen runtime source changed: {file}")
    return {"path":str(path),"sha256":digest(path),"dry_run":seal["dry_run"],"config_sha256":seal["config_sha256"]}


def spawn_tiles(cfg,condition):
    from pxr import UsdGeom
    from isaacsim.core.utils.stage import get_current_stage
    import isaaclab.sim as sim_utils
    stage=get_current_stage()
    if stage.GetPrimAtPath("/World/ground"):
        raise RuntimeError("Strip must replace, not overlay, the original ground")
    UsdGeom.Xform.Define(stage,"/World/ground")
    expected={}
    g=cfg["geometry"]
    for name,xa,xb,ya,yb in tile_specs(cfg):
        friction=cfg["conditions"][condition] if name=="strip" else cfg["conditions"]["A"]
        material=sim_utils.RigidBodyMaterialCfg(static_friction=friction[0],dynamic_friction=friction[1],
            restitution=0.,friction_combine_mode="min",restitution_combine_mode="min")
        tile=sim_utils.CuboidCfg(size=(xb-xa,yb-ya,g["thickness_m"]),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=g["contact_offset_m"],rest_offset=g["rest_offset_m"]),
            physics_material=material,visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.45,.47,.42)))
        root="/World/ground/"+name
        tile.func(root,tile,translation=((xa+xb)/2,(ya+yb)/2,g["top_z_m"]-g["thickness_m"]/2))
        expected[root+"/geometry/mesh"]=friction
    return expected


def audit_tiles(cfg,condition,robot):
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema
    from isaacsim.core.utils.stage import get_current_stage
    stage=get_current_stage()
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render","proxy"])
    result=[]
    g=cfg["geometry"]
    for name,xa,xb,ya,yb in tile_specs(cfg):
        root="/World/ground/"+name
        body=stage.GetPrimAtPath(root)
        prim=stage.GetPrimAtPath(root+"/geometry/mesh")
        bbox=cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo,hi=list(bbox.GetMin()),list(bbox.GetMax())
        if not np.allclose(lo,[xa,ya,-g["thickness_m"]],rtol=0,atol=1e-6) or not np.allclose(hi,[xb,yb,0.],rtol=0,atol=1e-6):
            raise RuntimeError(f"Incorrect coplanar tile bounds: {root}: {lo}, {hi}")
        if not UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get(): raise RuntimeError("Ground must stay immobile")
        view=robot._physics_sim_view.create_rigid_body_view(root)
        if view.count!=1: raise RuntimeError(f"Missing PhysX ground actor: {root}")
        values=view.get_material_properties()[0].cpu().numpy()
        expected=cfg["conditions"][condition] if name=="strip" else cfg["conditions"]["A"]
        if not np.allclose(values,[*expected,0.],rtol=0,atol=1e-6): raise RuntimeError(f"Wrong PhysX tile material: {root}")
        api=PhysxSchema.PhysxCollisionAPI(prim)
        if not np.allclose([api.GetContactOffsetAttr().Get(),api.GetRestOffsetAttr().Get()],
                           [g["contact_offset_m"],g["rest_offset_m"]]): raise RuntimeError("Contact offsets changed")
        result.append(dict(name=name,collision_path=str(prim.GetPath()),bounds_min_m=lo,bounds_max_m=hi,
                           physx_static_dynamic_restitution=values.tolist(),shape_count=int(view.max_shapes),
                           immobile_kinematic=True,contact_offset_m=g["contact_offset_m"],rest_offset_m=g["rest_offset_m"]))
    ground_collisions=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/ground")) if p.HasAPI(UsdPhysics.CollisionAPI)]
    if set(ground_collisions)!={r["collision_path"] for r in result}: raise RuntimeError("Unexpected overlapping ground collider")
    planes=[str(p.GetPath()) for p in stage.Traverse() if p.GetTypeName()=="Plane" and p.HasAPI(UsdPhysics.CollisionAPI)]
    if planes: raise RuntimeError(f"Unexpected infinite collision planes: {planes}")
    return {"tiles":result,"no_infinite_ground":True,"no_positive_area_overlap":True,
            "geometry_status":"Three adjacent immobile kinematic cuboids, flat topz=0; same actors and seams in A/B. No external force or drag."}
