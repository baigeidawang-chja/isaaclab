"""One continuous simulation. No actuator state/reset between tasks. R7 acquisition adapted locally."""
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser()
parser.add_argument("--out",type=Path,required=True)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
out=args.out
args.kit_args=(getattr(args,"kit_args","") or "")+" --/log/file="+str(out/"kit.log")
app=AppLauncher(args).app

import numpy as np
import torch
import json
from setup_iv import ROOT,DATA,REG,read,put as write,assets,sha
import weights
from cobra_flex.rl4i1v2.control import Patrol, DryCheck
from cobra_flex.rl4i1v2.batch import Batch
import time
from cobra_flex.r2a_mobility.driver import Lane
from cobra_flex.grid_plan import observed_frames
from cobra_flex.coordination_env import CoordinationEnv
from cobra_flex.robust_plan import shifted_timing
from cobra_flex.patrol import Receiver,DT,navigation,command
from cobra_flex.critical_passage import demand
from cobra_flex.risk_stop import sensors
from cobra_flex.hybrid_gru import receive
from cobra_flex.flow4h_physics.mission import inside,TICK
from cobra_flex.flow4h_r1.plan import surface as layout, tangent, Direct, Dry, turn_packet
from cobra_flex.r2a_mobility.fleet import Configured
from types import SimpleNamespace

cfg=read(out/"launch.json")
assert out.parent==ROOT and not (ROOT/"closed.json").exists() and (out/"pid.json").exists()
assert cfg["registration"]==sha(REG) and cfg["models"]==assets()
legacy=cfg["stage"].startswith("legacy")
light=cfg["stage"]=="train" or cfg.get("compact",False)
if not legacy:
    weights.restrict(out)
AXIS=tangent(8)
cases=cfg["cases"]
n=len(cases)

class Track(CoordinationEnv,Configured):
    model_code=cfg["model"]
    def tile_layout(self,medium):
        return layout(medium)

    def reset_idx(self,ids):
        super().reset_idx(ids)
        for i in ids:
            self.receiver[i]=Receiver(self.times[i])

    def _observe(self):
        self.ref=np.where(self.tick<60,0.,np.where(self.tick>=np.array([c["switch"] for c in cases]),
                              np.array([c["speed"] for c in cases]),.10))
        self.pos=self._position()
        self.error=self.goal-(self.pos-self.origin)
        self.raw_nav,self.nav=navigation(self.ref,self.error)
        imu=self.scene["imu"].data
        self.imu=torch.stack((imu.lin_acc_b[:,0],imu.ang_vel_b[:,2]),1).cpu().numpy()
        if not legacy:
            return torch.as_tensor(self.imu,device=self.device)
        mask=getattr(self,"observed_interval",~self.done)
        rows=np.zeros((n,23),np.float32)
        for i in np.flatnonzero(mask):
            rows[i]=sensors(self.imu[i],self.receiver[i].row,self.tick[i]*.05)
        self.frames=observed_frames(self.frames,rows,self.done,mask)
        return torch.as_tensor(self.frames.reshape(n,-1),device=self.device)



class Tiles:
    def __init__(self,env):
        self.env=env
        self.views=[]
        self.extra=[]
        self.count=0
        self.detail=[]
        paths=[env.contacts.sensor_paths[i] for i in env.cids]
        layouts=[layout(r["scene"]) for r in cases]
        for length in sorted(set(map(len,layouts))):
            ids=[i for i,m in enumerate(layouts) if len(m)==length]
            bodies=[paths[4*i+k] for i in ids for k in range(4)]
            filters=[[p.split("/Cobra/")[0]+"/ground/"+row[0] for row in layouts[i]] for i in ids for p in paths[i*4:i*4+4]]
            view=env.sim.physics_sim_view.create_rigid_contact_view(bodies,filters,max_contact_data_count=64*len(bodies))
            order=[list(view.sensor_paths).index(p) for p in bodies]
            assert view.filter_count==length and len(set(order))==len(bodies)
            self.views.append((ids,order,view,[]))
        write(out/"filters.json",dict(paths=paths,layouts=layouts))

    def capture(self):
        d=self.env.robot.data
        self.extra.append(torch.cat([d.root_ang_vel_b[:,2:3],d.body_pos_w[:,self.env.bids,1],d.body_pos_w[:,self.env.bids,2],d.projected_gravity_b],1))
        self.count+=1
        for ids,order,view,blocks in self.views:
            blocks.append(view.get_contact_force_matrix(DT)[:,:,2].clone())
    def fetch(self):
        z=[None]*n
        for ids,order,view,blocks in self.views:
            x=torch.stack(blocks).cpu().numpy()[:,order,:].reshape(len(blocks),len(ids),4,view.filter_count)
            for h,i in enumerate(ids):
                z[i]=x[:,h]
            blocks.clear()
        y=torch.stack(self.extra).cpu().numpy()
        self.extra.clear()
        return y,z


def pose(env):
    view=env.robot.root_physx_view
    x=view.get_root_transforms().clone()
    return torch.cat((x[:,:3],x[:,6:7],x[:,3:6],view.get_root_velocities()),1).cpu().numpy()


def audit_mesh(env):
    from pxr import Gf, UsdGeom
    cache=UsdGeom.XformCache()
    up=np.cross(env.tangent,[0.,1.,0.])
    actual={}
    for i,base in enumerate(env.scene.env_prim_paths):
        for name,lo,hi,yl,yh,_ in layout(cases[i]["scene"]):
            path=base+"/ground/"+name+"/geometry/mesh"
            prim=env.scene.stage.GetPrimAtPath(path)
            a=UsdGeom.Cube(prim).GetSizeAttr().Get()*.5
            transform=cache.GetLocalToWorldTransform(prim)
            top=np.array([list(transform.Transform(Gf.Vec3d(x,y,a))) for x in (-a,a) for y in (-a,a)])
            s=top@env.tangent
            values=[s.min(),s.max(),top[:,1].min(),top[:,1].max(),abs(top@up).max()]
            np.testing.assert_allclose(values,[lo,hi,yl,yh,0.],atol=2e-6,rtol=0)
            actual[path]=values
    write(out/"surface.json",actual)


def spawn(env):
    audit_mesh(env)
    initial=pose(env)
    shifted=initial.copy()
    shifted[:,:3]+=np.outer([r["offset"] for r in cases],env.tangent)
    default=env.robot.data.default_root_state
    default.copy_(torch.as_tensor(shifted,device=env.device))
    ids=torch.tensor([i for i,r in enumerate(cases) if r["offset"]],device=env.device,dtype=torch.long)
    if len(ids):
        env.robot.write_root_state_to_sim(default[ids].clone(),env_ids=ids)
    after=pose(env)
    np.testing.assert_allclose(after,shifted,atol=2e-6,rtol=0)
    write(out/"pose.json",dict(before=initial.tolist(),requested=shifted.tolist(),actual=after.tolist()))
    env.times=[shifted_timing(env.timing,r.get("phase",0.),r.get("delay",0.)) for r in cases]
    env.receiver=[Receiver(t) for t in env.times]
    write(out/"timings.json",env.times)
    env.point_recorder=Tiles(env)



def location(x):
    center=x[:3]
    return np.array([center.astype(float)@AXIS,center[1],np.arctan2(np.sin(x[10])*AXIS[0],np.cos(x[10]))])


def flush(index,buffers):
    if not buffers["raw"]:
        return
    path=out/f"slot{index:02d}"
    path.mkdir(exist_ok=True)
    start=buffers["rows"][0]["k"]
    with (path/f"{start:04d}.npz").open("xb") as f:
        np.savez_compressed(f,**{key:np.array(values) for key,values in buffers.items() if key!="rows"})
    with (path/"control.jsonl").open("a") as f:
        for row in buffers["rows"]:
            print(json.dumps(row,allow_nan=False,default=lambda v:v.item(),ensure_ascii=False),file=f)
    for v in buffers.values():
        v.clear()


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    env=Track([("R3",r["scene"]) for r in cases],DATA,out,evaluation=True)
    np.testing.assert_allclose(env.tangent,AXIS)
    spawn(env)
    env.frames=np.zeros((n,40,23),np.float32)
    env.observed_interval=np.ones(n,bool)
    env.reset()
    y,z=env.point_recorder.fetch()
    assert len(y)==2000
    if cfg.get("reset_check"):
        import hashlib
        def signature(y,z):
            array=lambda v: hashlib.sha256(np.ascontiguousarray(v).view(np.uint8)).hexdigest()
            return dict(core=array(np.concatenate(env.settling)),extra=array(y),tiles=[array(v) for v in z],
                        imu=array(env.imu),rx=[array(receive(a,r.row)) for a,r in zip(env.imu,env.receiver)])
        cold=signature(y,z)
        initial=env.initial.copy()
    if light:
        from light import finish
        np.savez_compressed(out/"settled.npz",raw=env.initial)
    else:
        np.savez_compressed(out/"settled.npz",raw=np.concatenate(env.settling),extra=y,**{f"tiles{i}":v for i,v in enumerate(z)})
    env.settling.clear()
    cars=[]
    m3=Path(next(p for p in cfg["models"] if p.endswith("M3_42.pt")))
    if legacy:
        from legacy import original
        hu,cache,cars=original(n,cases,m3)
    else:
        nets={}
        for name,digest in cfg["weights"].items():
            assert digest==sha(ROOT/"weights"/(name+".pt"))
            nets[name]=Batch(weights.make(name)[0].eval(),n,cases[0]["seed"],cfg["stage"]=="train",
                             cfg.get("levels",{}).get(name,cfg["threshold"]),cfg.get("inference","cuda"))
            if light:
                nets[name].probe_scale=cfg.get("probe_bias",0.)
                nets[name].net.logstd.add_(np.log(cfg["noise"]))
                nets[name].evaluation={i:c["method"]=="panel" for i,c in enumerate(cases)
                                       if c["method"] in ("panel","argmax")}
        for i,c in enumerate(cases):
            if c["method"] in ("left","right"):
                cars.append(DryCheck(c))
                continue
            agent=c.get("checkpoint")
            cars.append(Patrol(i,c,agent,m3))
    logs=[dict(raw=[],extra=[],tiles=[],rx=[],wire=[],obs=[],rows=[]) for _ in cases]
    ends={}
    start=time.perf_counter()
    physics=infer=decisions=steps=0
    last=env.initial
    try:
        for k in range(max(c["timeout"] for c in cases)*20):
            ids=np.flatnonzero(~env.done)
            assert len(ids) and (env.tick[ids]==k).all()
            prob=hu.prob(env.frames,cache.data) if legacy else None
            issued=np.zeros((n,4))
            records={}
            groups={key:{} for key in nets} if not legacy else {}
            pending={}
            for i in ids:
                rx=receive(env.imu[i],env.receiver[i].row)
                pose_now=location(last[i])
                args=(float(env.ref[i]),float(env.nav[i]),env.radius)
                car=cars[i]
                extra={}
                if legacy:
                    wire,row=car.step(k,pose_now,rx,env.frames[i,-1],float(prob[i]),*args)
                    extra["hu_p"]=prob[i]
                elif isinstance(car,Lane):
                    wire,row=car.step(k,pose_now,rx,None,None,*args)
                    if k>=60 and not (rx[2:].reshape(4,5)[:,3]>0).all():
                        car.abort="lost_sensors"
                else:
                    state=car.prepare(k,pose_now,rx,*args)
                    if car.policy:
                        groups[car.policy][i]=state
                    pending[i]=rx,pose_now
                    continue
                issued[i]=wire
                records[i]=(rx,dict(k=k,p=pose_now.tolist(),original=env.ref[i],b1=env.nav[i],**extra,**row))
            t=time.perf_counter()
            proposals={}
            for key,g in groups.items():
                if g:
                    proposals.update(nets[key].tick(g))
            infer+=time.perf_counter()-t
            for i,(rx,pose_now) in pending.items():
                    wire,row=cars[i].finish(proposals.get(i,{}))
                    if cfg["cut"] and k>=cfg["cut"] and "d" in row and not row["done"]:
                        # Bootstrap from this next observation; the sampled proposal is discarded.
                        row.update(done="cut",bootstrap=True)
                    if cfg["cut"] and k>=cfg["cut"] and cases[i]["method"]=="B1" and (
                            not light or cases[i].get("section")):
                        row.update(done="cut")
                    issued[i]=wire
                    records[i]=(rx,dict(k=k,p=pose_now.tolist(),original=env.ref[i],b1=env.nav[i],**row))
                    decisions+=int("d" in row and not row.get("bootstrap") and i in proposals
                                   and cases[i]["method"] not in ("panel","argmax"))
            steps+=len(ids)
            assert np.isfinite(issued).all() and abs(issued).max()<=6*np.pi+1e-8
            env.sent[:]=issued
            t=time.perf_counter()
            env._advance(issued)
            env.tick+=1
            env.goal+=env.ref*TICK*(~env.done)
            y,z=env.point_recorder.fetch()
            physics+=time.perf_counter()-t
            last=env.last_raw[-1]
            if legacy:
                cache.sent(ids,issued[ids])
            for i in ids:
                env.receiver[i].update(k,env.raw["omega"][:,i],env.raw["submitted"][:,i])
                rx,row=records[i]
                raw=env.last_raw[:,i]
                # Keep the original kHz guard. Its world yaw and the next
                # controller's slope-projected yaw need not agree at an edge.
                endpoint=location(raw[-1])
                if not (inside(raw[:,:3]@AXIS,raw[:,1],raw[:,10]).all() and raw[:,3:7].min()>-2.8 and raw[:,3:7].max()<7.8
                        and np.isfinite(endpoint).all() and inside(*endpoint)):
                    row["endpoint_violation"]=not bool(inside(*endpoint))
                    row["done"]="corridor"
                if (k+1)>=cases[i]["timeout"]*20 and not row["done"]:
                    row["done"]="timeout"
                if row["done"]:
                    env.done[i]=True
                    ends[cases[i]["name"]]=dict(k=k,reason=row["done"])
                    print("end",cases[i]["name"],k,row["done"],location(last[i]),flush=True)
                for key,v in dict(raw=raw,extra=y[:,i],tiles=z[i],rx=rx,wire=issued[i],obs=getattr(cars[i],'frame',np.zeros(0)),rows=row).items():
                    logs[i][key].append(v.copy())
                if light and env.done[i]:
                    finish(out,i,cases[i],logs[i],env.radius)
                elif not light and ((k+1)%100==0 or env.done[i]):
                    flush(i,logs[i])
            if k%50==0:
                print("step",k,[(int(i),records[i][1]["phase"],location(last[i]).round(4).tolist()) for i in ids[:5]],"live",len(ids),flush=True)
            if env.done.all():
                break
            env.observed_interval=~env.done
            env._observe()
    finally:
        for i,b in enumerate(logs):
            if not light:
                flush(i,b)
    assert len(ends)==n
    if env.point_recorder.detail:
        np.savez_compressed(out/"anchors.npz",anchors=np.array(env.point_recorder.detail))
    if light:
        write(out/"analysis.json",[read(out/f"slot{i:02d}"/"score.json") for i in range(n)])
        np.savez(out/"rng.npz",**{s:b.rng.get_state().numpy() for s,b in nets.items()})
    sec=time.perf_counter()-start
    write(out/"profile.json",dict(loop_s=sec,inference_s=infer,physics_s=physics,other_s=sec-infer-physics,
          steps=steps,decisions=decisions,steps_per_s=steps/sec,decisions_per_s=decisions/sec))
    if cfg.get("reset_check"):
        begin=time.perf_counter()
        env.settling.clear()
        env.observed_interval[:]=True
        env.reset()
        after=signature(*env.point_recorder.fetch())
        write(out/"reset_check.json",dict(equal=cold==after,before=cold,after=after,
              peak_abs_per_field=np.max(abs(env.initial-initial),axis=0).tolist(),
              sec=time.perf_counter()-begin))
    write(out/"done.json",ends)
    env.sim.stop()


try:
    run()
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
