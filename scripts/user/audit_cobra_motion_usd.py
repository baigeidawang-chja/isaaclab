"""Read-only OpenUSD audit, no SimulationApp or physics launch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def audit(path, runtime):
    from pxr import Usd, UsdGeom, UsdPhysics
    import numpy as np
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','render','proxy'])
    xf = UsdGeom.XformCache()
    bodies, collisions, joints = {}, [], []
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            m = UsdPhysics.MassAPI(p)
            bodies[p.GetName()] = dict(path=str(p.GetPath()), mass_kg=m.GetMassAttr().Get(),
                com_local_m=list(m.GetCenterOfMassAttr().Get()), inertia=list(m.GetDiagonalInertiaAttr().Get()),
                principal_axes=str(m.GetPrincipalAxesAttr().Get()),
                center_m=list(xf.GetLocalToWorldTransform(p).ExtractTranslation()))
            box = cache.ComputeWorldBound(p).ComputeAlignedRange()
            z = bodies[p.GetName()]['center_m'][2]
            bodies[p.GetName()]['bbox_radius_m'] = max(abs(box.GetMax()[2]-z),abs(box.GetMin()[2]-z))
        if p.HasAPI(UsdPhysics.CollisionAPI):
            c = dict(path=str(p.GetPath()), type=p.GetTypeName())
            if p.IsA(UsdGeom.Cylinder):
                cy = UsdGeom.Cylinder(p)
                c.update(radius_m=cy.GetRadiusAttr().Get(),height_m=cy.GetHeightAttr().Get(),axis=cy.GetAxisAttr().Get())
            collisions.append(c)
        if p.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(p)
            joints.append(dict(path=str(p.GetPath()),axis=j.GetAxisAttr().Get(),
                local_rot0=str(j.GetLocalRot0Attr().Get()),local_rot1=str(j.GetLocalRot1Attr().Get()),
                body0=[str(x) for x in j.GetBody0Rel().GetTargets()],body1=[str(x) for x in j.GetBody1Rel().GetTargets()]))
    wheels = dict(zip(('front_left','front_right','rear_left','rear_right'),('FL','FR','RL','RR')))
    b = bodies['base_link']; fl,fr,rl = [np.array(bodies['wheel_'+s]['center_m']) for s in ('FL','FR','RL')]
    from protocol import encode_wheels, WHEELS
    rv = bodies['wheel_FL']['bbox_radius_m']; rc = next(c['radius_m'] for c in collisions if '/wheel_FL/' in c['path'])
    radius = runtime['geometry']['wheel_radius_m']
    from preentry_features import __file__ as feature_file
    quant = {str(v):{str(r):encode_wheels(dict.fromkeys(WHEELS,v/r))['M1'] for r in (rv,rc)} for v in (.05,.18,.20)}
    assert len(bodies)==5 and len(joints)==4
    assert np.isclose(sum(x['mass_kg'] for x in bodies.values()),2.375)
    assert np.isclose(rc,.03725) and radius==rv
    return dict(usd_path=str(path),usd_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        openusd_version=list(Usd.GetVersion()),physics_launches=0,bodies=bodies,collisions=collisions,joints=joints,
        base_mass_kg=b['mass_kg'],wheel_mass_kg={w:bodies['wheel_'+s]['mass_kg'] for w,s in wheels.items()},
        mass_kg=sum(x['mass_kg'] for x in bodies.values()),wheelbase_m=float(fl[0]-rl[0]),track_m=float(fl[1]-fr[1]),
        radius=dict(visual_bbox_m=rv,collision_cylinder_m=rc,runtime_m=radius,command_mapping_m=radius,
            feature_3A_m=.03725,dynamics_historical_m=rv,dynamics_new_primary_m=rc,
            effective_hardware_m=None,feature_source=feature_file,
            mapping_note='ground_stop uses source bbox radius; preserved. Collision-radius force estimate is separately labelled.'),
        quantization_units=quant,runtime_config=runtime)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--usd',type=Path,default=Path.home()/'myproject/CobraFlex_5Body.usd')
    p.add_argument('--runtime-config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    repo=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(repo/'source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex'))
    try:
        from pxr import Usd
    except ImportError:
        if os.environ.get('COBRA_OPENUSD_BOOTSTRAP'):raise
        candidates=list((repo/'_isaac_sim/extscache').glob('omni.usd.libs-*'))
        lib=next(x for x in candidates if (x/'pxr/Usd/_usd.so').exists())
        env=dict(os.environ,COBRA_OPENUSD_BOOTSTRAP='1',PYTHONPATH=str(lib)+os.pathsep+os.environ.get('PYTHONPATH',''),
                 LD_LIBRARY_PATH=str(lib/'bin')+os.pathsep+str(repo/'_isaac_sim/kit')+os.pathsep+os.environ.get('LD_LIBRARY_PATH',''))
        os.execve(sys.executable,[sys.executable,*sys.argv],env)
    result=audit(a.usd.resolve(strict=True),json.loads(a.runtime_config.read_text()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result['radius']))


if __name__=='__main__':main()
