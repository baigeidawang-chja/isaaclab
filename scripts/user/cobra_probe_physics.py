"""Isolated 4G-1 forward simulation. Inherits ten-tile recorder and spawn from 4G-0."""
import argparse
import json
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

cli=argparse.ArgumentParser()
cli.add_argument("--output",type=Path,required=True)
cli.add_argument("--adaptive-study",action="store_true")
AppLauncher.add_app_launcher_args(cli)
args=cli.parse_args()
out=args.output
root=out.parent
data=root.parents[1]
app=AppLauncher(args).app

import numpy as np
import torch
from isaaclab_tasks.user.traction_protective_control.cobra_flex.grid_plan import layout, observed_frames
from isaaclab_tasks.user.traction_protective_control.cobra_flex.triad import (
    Trial, encode, choose, ratio as motor_ratio, controller, GO, PROBE, STOP, Traditional)
from isaaclab_tasks.user.traction_protective_control.cobra_flex.coordination_env import CoordinationEnv
from isaaclab_tasks.user.traction_protective_control.cobra_flex.robust_actor import Cache, Mission, load, MODEL
from isaaclab_tasks.user.traction_protective_control.cobra_flex.robust_plan import shifted_timing
from isaaclab_tasks.user.traction_protective_control.cobra_flex.patrol import Receiver, DT, navigation
from isaaclab_tasks.user.traction_protective_control.cobra_flex.critical_passage import demand
from isaaclab_tasks.user.traction_protective_control.cobra_flex.protocol import WHEELS, WIRE_FIELDS, RAD_S_PER_UNIT
from isaaclab_tasks.user.traction_protective_control.cobra_flex.recording import CsvStream
from isaaclab_tasks.user.traction_protective_control.cobra_flex.risk_stop import sensors, Interrupt

if args.adaptive_study:
    from isaaclab_tasks.user.traction_protective_control.cobra_flex.adaptive_probe import Drive as Trial, comparator
    assert root.parent.name=="cobra_flex_4g1r" and root.name.endswith("_4G1R")
cases=[Trial(**kw) for kw in json.loads((out/"registered.json").read_text())]
bridge=cases[0].bridge
assert all(r.bridge==bridge for r in cases)


def save(name, obj):
    (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item(),ensure_ascii=False))


class Track(CoordinationEnv):
    def tile_layout(self,medium):
        return layout(medium,bridge)

    def _observe(self):
        self.ref=demand(self.tick,"B1",149)
        self.pos=self._position()
        self.error=self.goal-(self.pos-self.origin)
        self.raw_nav,self.nav=navigation(self.ref,self.error)
        imu=self.scene["imu"].data
        self.imu=torch.stack((imu.lin_acc_b[:,0],imu.ang_vel_b[:,2]),1).cpu().numpy()
        # The common passage endpoint can precede an active protection tail.
        # A just-completed interval still supplies the next live observation.
        live=getattr(self,"observed_interval",~self.done)
        rows=np.zeros((self.num_envs,23),np.float32)
        for i in np.flatnonzero(live):
            rows[i]=sensors(self.imu[i],self.receiver[i].row,self.tick[i]*.05)
        self.frames=observed_frames(self.frames,rows,self.done,live)


class Recorder:
    def __init__(self,env):
        self.env=env
        self.tiles=[]
        self.extra=[]
        paths=[env.contacts.sensor_paths[i] for i in env.cids]
        layouts=[layout(r.road,r.bridge) for r in cases]
        filters=[[p.split("/Cobra/")[0]+"/ground/"+row[0] for row in layouts[i//4]] for i,p in enumerate(paths)]
        self.view=env.sim.physics_sim_view.create_rigid_contact_view(paths,filters,max_contact_data_count=64*len(paths))
        self.ids=[list(self.view.sensor_paths).index(p) for p in paths]
        assert self.view.filter_count==len(layouts[0]) and len(set(self.ids))==len(paths)
        save("filters.json",dict(paths=paths,filters=filters,ids=self.ids,layouts=layouts))

    def capture(self):
        d=self.env.robot.data
        self.extra.append(torch.cat([d.root_ang_vel_b[:,2:3],d.body_pos_w[:,self.env.bids,1]],1))
        self.tiles.append(self.view.get_contact_force_matrix(DT)[:,:,2].clone())

    def flush(self,name):
        z=torch.stack(self.tiles).cpu().numpy()[:,self.ids,:].reshape(len(self.tiles),-1,4,self.view.filter_count)
        np.save(out/f"tiles_{name}.npy",z)
        np.save(out/f"extra_{name}.npy",torch.stack(self.extra).cpu().numpy())
        self.tiles.clear()
        self.extra.clear()


def spawn(env):
    view=env.robot.root_physx_view
    def pose():
        x=view.get_root_transforms().clone()
        return torch.cat((x[:,:3],x[:,6:7],x[:,3:6],view.get_root_velocities()),1)
    initial=pose().cpu().numpy()
    shifted=initial.copy()
    shifted[:,:3]+=np.outer([r.offset for r in cases],env.tangent)
    default=env.robot.data.default_root_state
    default.copy_(torch.as_tensor(shifted,device=env.device))
    ids=torch.tensor([i for i,r in enumerate(cases) if r.offset],device=env.device,dtype=torch.long)
    if len(ids):
        env.robot.write_root_state_to_sim(default[ids].clone(),env_ids=ids)
    after=pose().cpu().numpy()
    np.testing.assert_allclose(after,shifted,atol=2e-6,rtol=0)
    save("reset_pose.json",dict(before=initial.tolist(),requested=shifted.tolist(),actual=after.tolist(),
                                joints=env.robot.data.joint_pos.tolist()))


@torch.no_grad()
def evaluate(env):
    n=len(cases)
    env.frames=np.zeros((n,40,23),np.float32)
    timing=[shifted_timing(env.timing,getattr(r,"phase",0.),r.delay) for r in cases]
    env.receiver=[Receiver(t) for t in timing]
    save("timings.json",timing)
    env.point_recorder=Recorder(env)
    hu=load(MODEL,None,data/"cobra_flex_first_brake/20261217_191041_4F1R7/fit_01")
    cache=Cache(n)
    gate=Interrupt(["pure"]*n)
    missions={i:Mission(r.key,r.key+"/forward") for i,r in enumerate(cases) if r.task}
    networks={r.model:controller(r) for r in cases if r.model}
    groups={}
    for i,r in enumerate(cases):
        if r.model:
            groups.setdefault((r.model,r.variant),[]).append(i)
    writers=[CsvStream(out/(r.key+".csv")) for r in cases]
    polls=CsvStream(out/"polls.csv")
    env.reset()
    env.point_recorder.flush("settling")
    np.save(out/"settling.npy",np.concatenate(env.settling))
    save("initial.json",dict(roots=list(env.scene.env_prim_paths),origin=env.origin.tolist(),
                             heading=env.robot.data.heading_w.tolist()))
    pending=np.zeros(n,int)
    rules={i:(comparator(r) if args.adaptive_study else Traditional()) for i,r in enumerate(cases) if r.mode=="Rule"}
    active=np.zeros(n,bool)
    first=np.full(n,-1)
    blocks=[]
    start=time.monotonic()
    for k in range(1500):
        live=np.flatnonzero(~env.done)
        prob=hu.prob(env.frames,cache.data)
        trigger=(prob>.5)&(env.ref>0)&~env.done
        newly=trigger&~active
        active|=trigger
        logits=np.zeros((n,3))
        for (model,kind),ids in groups.items():
            ids=[i for i in ids if active[i] and not env.done[i]]
            if ids:
                features=encode(env.frames[ids],cache.data[ids],kind)
                logits[ids]=networks[model](features).numpy()
        ratio=np.ones((n,4))
        records={}
        requests=np.zeros(n,bool)
        for i in live:
            r=cases[i]
            rx=env.receiver[i].row
            positive=env.ref[i]>0
            sent_before=int(pending[i])
            assert gate.pending[i]==(sent_before==STOP)
            fired=bool(active[i])
            decision=GO
            if fired:
                if r.model:
                    decision=int(choose(logits[i]))
                elif r.mode=="Probe":
                    decision=PROBE
                elif r.mode=="Rule":
                    decision=rules[i](env.frames[i],cache.data[i])
                elif r.mode=="HU":
                    decision=STOP if trigger[i] else GO
            chosen=decision
            if r.mode=="NoProbe" and decision==PROBE:
                chosen=GO
            teacher=r.replace_k>=0 and r.replace_k<=k+1<r.replace_k+r.duration
            if teacher:
                chosen=r.alternative
            if args.adaptive_study:
                teacher,chosen=r.intervene(k,GO if r.mode=="NoProbe" and decision==PROBE else decision)
                assert not teacher or fired
            requests[i]=bool(positive and chosen==STOP)
            denied=False
            if r.task:
                msg=missions[i].step(k,float(requests[i]),positive,env.nav[i],env.frames[i,-1])
                denied=msg["blocked"]
            pending[i]=chosen if positive else GO
            if sent_before==PROBE:
                ratio[i]=motor_ratio(PROBE,env.nav[i],r.cap)
            row=dict(t=k*.05,ref=env.ref[i],nav=env.nav[i],raw_nav=env.raw_nav[i],goal=env.goal[i],
                     error=env.error[i],imu_ax=env.imu[i,0],imu_yaw=env.imu[i,1],**rx,
                     hu=float(prob[i]),active=int(fired),new=int(newly[i]),decision=decision,chosen=chosen,
                     teacher=int(teacher),logit_G=logits[i,0],logit_P=logits[i,1],logit_S=logits[i,2],
                     pending=sent_before,request=int(requests[i]),queued=int(gate.pending[i]),denied=int(denied))
            records[i]=row
        applied=gate.decide(requests,(env.ref>0)&~env.done,env.frames[:,-1],k*.05)
        ratio[applied]=0.
        for i in live:
            if records[i]["denied"]:
                ratio[i]=0.
        env.observed_interval=~env.done
        _,info=env.transition(ratio)
        cache.sent(live,info["sent"][live])
        for i in live:
            row=records[i]
            row.update(pos=info["pos"][i],dx=info["dx"][i],edge=int(info["edge"][i]))
            sent=info["sent"][i]
            assert (sent>=0).all()
            for j,w in enumerate(WHEELS):
                row[w+"_sent"]=sent[j]
                row[WIRE_FIELDS[w]]=int(round(sent[j]/RAD_S_PER_UNIT))
                row[w+"_ratio"]=ratio[i,j]
            writers[i].append(row)
            for pkt in env.receiver[i].packets:
                polls.append(dict(slot=i,decision_tick=int(np.ceil(pkt["receive_time_s"]*20-1e-9)),**pkt))
            if row["ref"]>0 and not sent.any() and first[i]<0:
                first[i]=k
            if first[i]>=0:
                # Independent protection horizon; an edge is always terminal.
                env.done[i]=bool(row["edge"] or k+1>=min(1500,first[i]+600))
        blocks.append(env.last_raw)
        if (k+1)%50==0 or env.done.all():
            label=f"{k+1:04d}"
            env.point_recorder.flush(label)
            np.save(out/f"raw_{label}.npy",np.concatenate(blocks))
            blocks.clear()
            for w in writers+[polls]:
                w.flush()
            print("control",k+1,"live",len(live),"elapsed",time.monotonic()-start,flush=True)
        if env.done.all():
            break
    assert env.done.all()
    for w in writers+[polls]:
        w.close()
    save("reports.json",{r.key:rx.events for r,rx in zip(cases,gate.receivers)})
    save("acks.json",{cases[i].key:m.acks for i,m in missions.items()})
    save("done.json",dict(names=[r.key for r in cases],ticks=[w.count for w in writers],seconds=time.monotonic()-start))


try:
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    env=Track([(r.method,r.road) for r in cases],data,out,evaluation=True)
    spawn(env)
    evaluate(env)
    env.sim.stop()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc())
    raise
finally:
    app.close()
