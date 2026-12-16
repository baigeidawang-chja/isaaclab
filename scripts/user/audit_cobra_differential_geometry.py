"""Read USD only using bundled USD libraries, without starting Isaac Sim."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Gf


def main():
    p=argparse.ArgumentParser();p.add_argument('--usd',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    stage=Usd.Stage.Open(str(a.usd));xf=UsdGeom.XformCache()
    # Collision prims are invisible; the ordinary render-visible bbox is empty.
    bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
    bodies=[];colliders=[]
    for prim in stage.Traverse():
        T=xf.GetLocalToWorldTransform(prim)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass=UsdPhysics.MassAPI(prim)
            bodies.append(dict(name=prim.GetName(),mass_kg=mass.GetMassAttr().Get(),
                origin_m=list(T.ExtractTranslation()),
                com_m=list(T.Transform(Gf.Vec3d(*mass.GetCenterOfMassAttr().Get()))),
                inertia_diagonal_kg_m2=list(mass.GetDiagonalInertiaAttr().Get()),
                principal_axes=str(mass.GetPrincipalAxesAttr().Get())))
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            bound=bbox.ComputeWorldBound(prim).ComputeAlignedRange()
            lo,hi=np.array(bound.GetMin()),np.array(bound.GetMax());assert (hi>=lo).all() and (abs(lo)<10).all()
            r=dict(path=str(prim.GetPath()),type=prim.GetTypeName(),bbox_min_m=lo.tolist(),bbox_max_m=hi.tolist(),
                center_world_m=((lo+hi)/2).tolist(),transform_origin_m=list(T.ExtractTranslation()),
                transform=np.asarray(T).tolist(),visibility=str(UsdGeom.Imageable(prim).ComputeVisibility()))
            if prim.IsA(UsdGeom.Cylinder):
                c=UsdGeom.Cylinder(prim);r.update(axis=c.GetAxisAttr().Get(),radius_m=c.GetRadiusAttr().Get(),width_m=c.GetHeightAttr().Get())
            parent=xf.GetLocalToWorldTransform(prim.GetParent()).ExtractTranslation()
            r['bbox_center_minus_body_origin_m']=((lo+hi)/2-np.array(parent)).tolist()
            colliders.append(r)
    mass=sum(x['mass_kg'] for x in bodies);com=sum(x['mass_kg']*np.array(x['com_m']) for x in bodies)/mass
    inertia=np.zeros((3,3))
    for b in bodies:
        r=np.array(b['com_m'])-com
        inertia+=np.diag(b['inertia_diagonal_kg_m2'])+b['mass_kg']*((r@r)*np.eye(3)-np.outer(r,r))
    result=dict(usd=str(a.usd),sha256=hashlib.sha256(a.usd.read_bytes()).hexdigest(),usd_version=Usd.GetVersion(),
        bodies=bodies,collisions=colliders,mass_kg=mass,system_com_m=com.tolist(),rigid_system_inertia_at_source_kg_m2=inertia.tolist(),
        correction='Runtime v1 geometry_audit bbox omitted guide-purpose invisible collisions and is invalid for collision extents. This separate read-only audit includes guide and ignoreVisibility=True. No geometry changed, no physics launch.',
        limit='Authored rigid-body inertia includes entire236g motor per rotating wheel; actual rotor-only inertia is not established.')
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
