"""Read-only USD precision reproducer; no AppLauncher/physics start."""
import argparse
import json
from pathlib import Path
import math
import struct
from pxr import Usd,UsdGeom,Gf


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    rows=[]
    for angle in (1e-5,-1e-5):
        q=[math.cos(angle/2),math.sin(angle/2),0.,0.]
        for mode,values in [('float32_promoted',[struct.unpack('f',struct.pack('f',v))[0] for v in q]),('double_preserved',q)]:
            s=Usd.Stage.CreateInMemory();x=UsdGeom.Xform.Define(s,'/Root')
            x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(values[0]),Gf.Vec3d(*map(float,values[1:]))))
            T=UsdGeom.XformCache().GetLocalToWorldTransform(x.GetPrim())
            left=T.Transform(Gf.Vec3d(0,.0765,.03725));right=T.Transform(Gf.Vec3d(0,-.0765,.03725))
            delta=float(left[2]-right[2]);rows.append(dict(requested_roll_rad=angle,mode=mode,w=float(values[0]),
                USD_rotation_quaternion=str(T.ExtractRotationQuat()),left_minus_right_height_m=delta))
            if mode=='double_preserved':assert abs(delta-.153*math.sin(angle))<1e-10
            else:assert abs(delta)<1e-14
    path=a.root/'spawn_precision_audit.json';path.write_text(json.dumps(dict(rows=rows,
        physical_runs=0,note='N01 original failure preserved. Correct root quaternion before physics, no settled-state rewrite.'),indent=2))
    print(path)

if __name__=='__main__':main()
