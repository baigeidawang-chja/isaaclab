"""Single Isaac process. Training batches reset as a whole, without carrying state."""
import argparse
import sys
import time
from pathlib import Path

from cobra_r3_config import (
    DATA, GROUPS, HU, LENGTHS, ROOT, digest, guard_training, layout, read, space, write, ROADS,
)


def arguments():
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args()
    root=args.out.resolve()
    assert root.parent==ROOT and read(ROOT/"state.json")["active"]==root.name
    assert not read(ROOT/"state.json")["closed"]
    launch=read(root/"launch.json")
    conf=launch["cfg"]
    assert all(r["road"] in ROADS[conf["grid"]] for r in conf["cases"])
    assert digest(ROOT/conf["model"])==conf["sha"]
    args.kit_args=(getattr(args,"kit_args","") or "")+" --/log/file="+str(root/"kit.log")
    return root,conf,AppLauncher(args).app


out,cfg,app=arguments()

import numpy as np
import torch
from isaaclab_tasks.user.traction_protective_control.cobra_flex.grid_plan import observed_frames
from isaaclab_tasks.user.traction_protective_control.cobra_flex.coordination_env import CoordinationEnv
from isaaclab_tasks.user.traction_protective_control.cobra_flex.robust_actor import Cache,load,MODEL
from isaaclab_tasks.user.traction_protective_control.cobra_flex.robust_plan import shifted_timing
from isaaclab_tasks.user.traction_protective_control.cobra_flex.patrol import Receiver,DT,navigation
from isaaclab_tasks.user.traction_protective_control.cobra_flex.critical_passage import demand
from isaaclab_tasks.user.traction_protective_control.cobra_flex.risk_stop import sensors,Interrupt
from cobra_flex.hybrid_gru import WARM,receive
from cobra_flex.distance_gru import History,load_net
from cobra_flex.patrol import command
from score_cobra_r3 import score,targets
from record_cobra_r3 import store,restore

cases=cfg["cases"]
forks=[r.get("actions",[]) for r in cases]
grid=cfg["grid"]
n=len(cases)
final=cfg["kind"] in ("validate","held","held_edge","reload")
storage="final" if final else "train"


class Track(CoordinationEnv):
    def tile_layout(self,medium):
        return layout(medium,grid)

    def reset_idx(self,ids):
        super().reset_idx(ids)
        for i in ids:
            self.receiver[i]=Receiver(self.times[i])

    def _observe(self):
        self.ref=demand(self.tick,"B1",149)
        self.pos=self._position()
        self.error=self.goal-(self.pos-self.origin)
        self.raw_nav,self.nav=navigation(self.ref,self.error)
        imu=self.scene["imu"].data
        self.imu=torch.stack((imu.lin_acc_b[:,0],imu.ang_vel_b[:,2]),1).cpu().numpy()
        mask=getattr(self,"observed_interval",~self.done)
        rows=np.zeros((n,23),np.float32)
        for i in np.flatnonzero(mask):
            rows[i]=sensors(self.imu[i],self.receiver[i].row,self.tick[i]*.05)
        self.frames=observed_frames(self.frames,rows,self.done,mask)
        return torch.as_tensor(self.frames.reshape(n,-1),device=self.device)


class Tiles:
    def __init__(self,env):
        self.env=env
        self.tiles=[]
        self.extra=[]
        paths=[env.contacts.sensor_paths[i] for i in env.cids]
        layouts=[layout(r["road"],grid) for r in cases]
        filters=[[p.split("/Cobra/")[0]+"/ground/"+row[0] for row in layouts[i//4]] for i,p in enumerate(paths)]
        self.view=env.sim.physics_sim_view.create_rigid_contact_view(paths,filters,max_contact_data_count=64*len(paths))
        self.ids=[list(self.view.sensor_paths).index(p) for p in paths]
        assert self.view.filter_count==len(layouts[0])==grid and len(set(self.ids))==len(paths)
        write(out/"filters.json",dict(paths=paths,filters=filters,ids=self.ids,layouts=layouts))

    def capture(self):
        d=self.env.robot.data
        self.extra.append(torch.cat([d.root_ang_vel_b[:,2:3],d.body_pos_w[:,self.env.bids,1],d.body_pos_w[:,self.env.bids,2]],1))
        self.tiles.append(self.view.get_contact_force_matrix(DT)[:,:,2].clone())

    def fetch(self):
        z=torch.stack(self.tiles).cpu().numpy()[:,self.ids,:].reshape(len(self.tiles),n,4,self.view.filter_count)
        y=torch.stack(self.extra).cpu().numpy()
        self.tiles.clear()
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
        for name,lo,hi,yl,yh,_ in layout(cases[i]["road"],grid):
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
    shifted[:,:3]+=np.outer([r["um"]/1e6 for r in cases],env.tangent)
    default=env.robot.data.default_root_state
    default.copy_(torch.as_tensor(shifted,device=env.device))
    ids=torch.tensor([i for i,r in enumerate(cases) if r["um"]],device=env.device,dtype=torch.long)
    if len(ids):
        env.robot.write_root_state_to_sim(default[ids].clone(),env_ids=ids)
    after=pose(env)
    np.testing.assert_allclose(after,shifted,atol=2e-6,rtol=0)
    write(out/"pose.json",dict(before=initial.tolist(),requested=shifted.tolist(),actual=after.tolist()))
    env.times=[shifted_timing(env.timing,r.get("phase",0.),r.get("delay",0.)) for r in cases]
    env.receiver=[Receiver(t) for t in env.times]
    write(out/"timings.json",env.times)
    env.point_recorder=Tiles(env)


def warm_state(net,history):
    return net(torch.as_tensor(np.array(history[-WARM:-1]),dtype=torch.double)[None])[-1]


def fingerprints(d):
    # Hash all physical endpoints through the observation, including PI, pose and axle loads.
    import hashlib
    h=hashlib.sha256(d["settled"].tobytes())
    a=[]
    for i in range(len(d["rx"])):
        h.update(d["rx"][i].tobytes())
        h.update(d["nav"][i].tobytes())
        a.append(h.digest())
        h.update(d["raw"][100*i:100*i+100].tobytes())
        h.update(d["tiles"][100*i:100*i+100].tobytes())
        h.update(d["wire"][i].tobytes())
    return np.frombuffer(b"".join(a),dtype=np.uint8).reshape(-1,32)


def empty():
    fields=("rx","x","base","est","hu","hu_active","active","proposal","stop","issued","applied","wire","nav","ref","dx",
            "edge","pos","raw","extra","tiles","override")
    return {s:[] for s in fields}


def pack(arrays):
    return {s:np.concatenate(a) if s in ("raw","extra","tiles") else np.array(a) for s,a in arrays.items()}

@torch.no_grad()
def rollout(env,hu,nets,folder,training):
    start=time.monotonic()
    env.frames=np.zeros((n,40,23),np.float32)
    env.observed_interval=np.ones(n,bool)
    env.settling.clear()
    obs,_=env.reset()
    assert obs.shape==(n,920) and np.isfinite(obs.cpu().numpy()).all()
    y,z=env.point_recorder.fetch()
    settled=np.concatenate(env.settling)
    assert len(y)==len(z)==len(settled)==2000
    cache=Cache(n)
    gate=Interrupt(["pure"]*n)
    streams=[History(env.radius) for _ in cases]
    alert=np.zeros(n,bool)
    est_hidden=[None]*n
    active=np.zeros(n,bool)
    state=[None]*n
    pending=np.ones(n)
    issued=np.full(n,-1)
    first=np.full(n,-1)
    logs=[empty() for _ in cases]
    infos=[None]*n
    for k in range(1500):
        ids=np.flatnonzero(~env.done)
        assert (env.tick[ids]==k).all()
        prob=hu.prob(env.frames,cache.data)
        alert|=(prob>.5)&(env.ref>0)&~env.done
        active|=alert
        proposal=np.zeros((n,7))
        request=np.zeros(n,bool)
        override=np.zeros(n,bool)
        old=pending.copy()
        batches={}
        for i in ids:
            d=logs[i]
            rx=receive(env.imu[i],env.receiver[i].row)
            d["rx"].append(rx)
            net=nets[i]
            base=streams[i].frame(rx,pending[i])
            est,est_hidden[i]=net.estimator(torch.from_numpy(base)[None,None],est_hidden[i])
            value=est[0,0].numpy()
            d["est"].append(value)
            d["base"].append(base)
            d["x"].append(np.r_[base,value])
            d["hu_active"].append(alert[i])
            if cfg["kind"]=="fork" and forks[i] and k>=forks[i][0][0]:
                active[i]=True
            d["issued"].append(issued[i])
            d["hu"].append(float(prob[i]))
            d["active"].append(active[i])
            d["nav"].append(env.nav[i])
            d["ref"].append(env.ref[i])
            if active[i]:
                net=nets[i]
                if state[i] is None:
                    assert k>=WARM-1
                    state[i]=warm_state(net,d["x"])
                batches.setdefault(net,[]).append(i)
        for net,idx in batches.items():
            x=torch.tensor(np.array([logs[i]["x"][-1] for i in idx]),dtype=torch.double)
            pred,h=net.decide(x[:,None,:],torch.cat([state[i] for i in idx],1),training)
            proposal[idx]=pred
            for r,i in enumerate(idx):
                state[i]=h[:,r:r+1].contiguous()
                a=pred[r,5]
                for first_j,until,action in forks[i]:
                    if first_j<=k<until:
                        assert cfg["kind"]=="fork" and (action==0 or .05<=action<=1.)
                        override[i]=True
                        a=float(action)
                        break
                request[i]=a==0.
                pending[i]=a
                issued[i]=k
        stopped=gate.decide(request,(env.ref>0)&~env.done,env.frames[:,-1],k*.05)
        assert (stopped[ids]==(old[ids]==0.)).all()
        env.observed_interval=~env.done
        obs,info=env.transition(np.repeat(old[:,None],4,axis=1))
        y1,z1=env.point_recorder.fetch()
        cache.sent(ids,info["sent"][ids])
        for i in ids:
            d=logs[i]
            wire=info["sent"][i]
            assert min(wire)>=0 and np.ptp(wire)==0
            streams[i].sent(wire,command(d["nav"][-1],env.radius),d["issued"][-1])
            for name,item in (("proposal",proposal[i]),("stop",request[i]),("override",override[i]),
                              ("wire",wire),("applied",old[i]),("dx",info["dx"][i]),
                              ("edge",info["edge"][i]),("pos",info["pos"][i]),("raw",env.last_raw[:,i]),
                              ("tiles",z1[:,i]),("extra",y1[:,i])):
                d[name].append(item.copy())
            if first[i]<0 and d["ref"][-1]>0 and wire[0]==0:
                first[i]=k
            if cases[i]["road"]=="L" and first[i]>=0:
                env.done[i]=info["edge"][i] or k+1>=min(1500,max(189,first[i]+120))
            if training and cases[i]["road"]=="L":
                failed=(env.last_raw[:,i,5:7]>=.30).any() or (z1[:,i,2:,1:]>.01).any()
                if failed:
                    env.done[i]=True
            if env.done[i]:
                end=receive(env.imu[i],env.receiver[i].row)
                last=streams[i].frame(end,pending[i])
                infos[i]=(last, bool(info["trunc"][i] and first[i]<0),obs[i].cpu().numpy().copy())
        if (k+1)%100==0 or env.done.all():
            print("rollout",folder.name,"step",k+1,"live",sum(~env.done),"active",sum(active),
                  "zero",sum(first>=0),round(time.monotonic()-start,1),flush=True)
        if env.done.all():
            break
    assert env.done.all()
    trajectories=[]
    summary=[]
    for i,hist in enumerate(logs):
        d=pack(hist)
        d["settled"]=settled[:,i]
        d["settled_y"]=y[:,i]
        d["settled_z"]=z[:,i]
        d["last"]=infos[i][0][None]
        d["timeout"]=np.array([infos[i][1]])
        d["final_observation"]=infos[i][2][None]
        s=score(d,cases[i]["road"],env.radius,grid)
        d["labels"]=targets(d,s,cases[i]["road"])
        s["alert"]=next((j for j,a in enumerate(d["hu_active"]) if a),None)
        s["controlled"]=bool(d["override"].any())
        d["fingerprint"]=fingerprints(d)
        from hashlib import sha256
        s.update(slot=i,**{k:v for k,v in cases[i].items() if k!="actions"},
                 prefix=sha256(d["raw"][:10000].tobytes()).hexdigest(),
                 sensor=sha256(d["rx"].tobytes()).hexdigest(),
                 packets=sha256(d["wire"].tobytes()).hexdigest())
        d["case"]=cases[i]
        d["score"]=s
        if not training:
            arrays={k:v for k,v in d.items() if isinstance(v,np.ndarray) and
                    (cfg.get("full") or k not in ("raw","tiles","extra","settled","settled_y","settled_z"))}
            ix=store(folder,i,arrays,storage)
            if cfg.get("full"):
                replay=restore(folder,ix)
                for key,v in arrays.items():
                    assert np.array_equal(v,replay[key],equal_nan=(key=="labels")),key
                assert all(v==s[k] for k,v in score(replay,cases[i]["road"],env.radius,grid).items())
            s["record"]=ix
        summary.append(s)
        trajectories.append(d)
    write(folder/"vehicles.json",summary)
    write(folder/"events.json",[r.events for r in gate.receivers])
    print("outcomes",[(s["road"],s["hu"],s["zero"],s["behavior"],s["C"]) for s in summary])
    return trajectories


@torch.no_grad()
def reset_check(env):
    """Two live slots, one forced termination for reset testing, no training credit."""
    import copy
    env.frames=np.zeros((n,40,23),np.float32)
    env.reset()
    env.point_recorder.fetch()
    for _ in range(4):
        env.observed_interval=~env.done
        env.transition(np.ones((n,4)))
        env.point_recorder.fetch()
    env.done[0]=True
    previous=env.frames[1].copy()
    state=env.servo.integral[1].clone()
    position=pose(env)[1]
    count=env.servo.count[1]
    receiver=copy.deepcopy(env.receiver[1].row)
    env.reset_idx(np.array([0]))
    assert env.tick[0]==-20 and not env.frames[0].any() and not env.servo.integral[0].any()
    assert not env.servo.torque_state[0].any() and not env.servo.count[0]
    assert not env.receiver[0].driver.pending and env.receiver[0].driver.cfg==env.times[0]
    np.testing.assert_array_equal(previous,env.frames[1])
    np.testing.assert_array_equal(position,pose(env)[1])
    assert torch.equal(state,env.servo.integral[1]) and env.receiver[1].row==receiver
    env.observed_interval=(env.tick>=0)&~env.done
    obs,_=env.transition(np.ones((n,4)))
    env.point_recorder.fetch()
    assert env.tick[1]==5 and env.tick[0]==-19 and env.servo.count[1]==count+100
    np.testing.assert_array_equal(env.frames[1,:-1],previous[1:])
    assert obs.shape==(n,920)
    write(out/"reset_check.json",dict(isolated=True,neighbor_steps=1,clocks=env.tick.tolist(),
                                     production="whole batch; new GRU and command queue every episode"))


def run():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    env=Track([("R3",r["road"]) for r in cases],DATA,out,evaluation=True)
    spawn(env)
    if cfg.get("test_reset"):
        reset_check(env)
    hu=load(MODEL,None,HU.parent)
    models={cfg["model"]:load_net(ROOT/cfg["model"])}
    nets=[]
    for case in cases:
        key=case.get("model",cfg["model"])
        if key not in models:
            assert digest(ROOT/key)==case["sha"]
            models[key]=load_net(ROOT/key)
        nets.append(models[key])
    if cfg["kind"]=="ppo":
        from ppo_cobra_r3 import train
        assert len(models)==1
        result=train(env,hu,nets,out,cfg,rollout)
    else:
        data=rollout(env,hu,nets,out,False)
        result=dict(ticks=[len(d["rx"]) for d in data],model=cfg["sha"])
    write(out/"done.json",result)
    env.sim.stop()


try:
    run()
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
