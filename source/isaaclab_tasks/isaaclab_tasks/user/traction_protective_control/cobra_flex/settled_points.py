"""One non-actuating R0 instrument. Endpoints are post-physics, contacts from the same solver step."""
import json
import traceback

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from .patrol import DT
from .protocol import WHEELS


class Observer:
    def __init__(self,env):
        self.env=env
        recorder=env.point_recorder
        self.view=recorder.view
        self.original=recorder.capture
        self.t=-2000
        self.poses=[]
        self.contacts=[]
        self.steps=[]
        self.error=None
        self.centers=np.array([17901,40952,55595,59922])
        self.info=dict(dt=DT,capacity=int(self.view.max_contact_data_count),ids=recorder.ids,
                       centers=self.centers.tolist(),normal_units="N; impulse = F * dt",
                       gap="USD finite cylinder support function versus top surface; not solver separation",
                       overflow_flag="Not exposed by tensor API. Check capacity and logs.",
                       ground=[],shapes=[])
        stage=env.scene.stage
        cache=UsdGeom.XformCache()
        for root in env.scene.env_prim_paths:
            for w in ("FL","FR","RL","RR"):
                base=stage.GetPrimAtPath(root+"/Cobra/wheel_"+w)
                p=next(p for p in Usd.PrimRange(base) if p.HasAPI(UsdPhysics.CollisionAPI))
                xf=cache.GetLocalToWorldTransform(p)*cache.GetLocalToWorldTransform(base).GetInverse()
                self.info["shapes"].append(dict(name=str(p.GetPath()),type=p.GetTypeName(),local=np.array(xf).tolist(),
                    **{k:p.GetAttribute(k).Get() for k in ("radius","height","axis","physxCollision:contactOffset","physxCollision:restOffset")}))
            for name in ("approach","strip","exit"):
                mesh=stage.GetPrimAtPath(root+"/ground/"+name+"/geometry/mesh")
                xf=cache.GetLocalToWorldTransform(mesh)
                ext=UsdGeom.Boundable(mesh).ComputeExtent(Usd.TimeCode.Default())
                self.info["ground"].append(dict(name=str(mesh.GetPath()),type=mesh.GetTypeName(),
                    extent=np.asarray(ext).tolist(),world=np.asarray(xf).tolist()))
        recorder.capture=self.capture

    def capture(self):
        self.original()
        self.t+=1
        if np.min(np.abs(self.centers-self.t))>1000:
            return
        self.steps.append(self.t)
        self.poses.append(self.env.robot.data.body_state_w[:,self.env.bids].clone().cpu().numpy())
        if not self.error:
            try:
                # Copy now: the tensor backend reuses its buffers on the next call.
                self.contacts.append([a.cpu().numpy().copy() for a in self.view.get_contact_data(DT)])
            except Exception:
                self.error=traceback.format_exc()

    def close(self):
        arrays=dict(step=self.steps,body=self.poses)
        if self.contacts:
            for i,k in enumerate(("force","xyz","normal","distance","count","start")):
                arrays[k]=np.stack([v[i] for v in self.contacts])
        np.savez_compressed(self.env.output/"detail.npz",**arrays)
        self.info.update(steps=len(self.steps),valid=len(self.contacts),backend_error=self.error,wheels=WHEELS)
        (self.env.output/"detail.json").write_text(json.dumps(self.info,indent=2))
