"""One registered GPU batch or model. Use run_cobra_coordination.py."""
import argparse
import json
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--output",type=Path,required=True)
parser.add_argument("--stage",required=True)
parser.add_argument("--winner")
parser.add_argument("--updates",type=int)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
out = args.output
app = AppLauncher(args).app

import numpy as np
import torch
from isaaclab_tasks.user.traction_protective_control.cobra_flex.coordination import Feedback, cases, project
from isaaclab_tasks.user.traction_protective_control.cobra_flex.coordination_env import CoordinationEnv
from isaaclab_tasks.user.traction_protective_control.cobra_flex.protocol import RAD_S_PER_UNIT, WHEELS
from isaaclab_tasks.user.traction_protective_control.cobra_flex.recording import CsvStream
from isaaclab_tasks.user.traction_protective_control.cobra_flex.patrol import DT, CONTROL


def save(name,data):
    (out/name).write_text(json.dumps(data,indent=2,default=lambda x:x.item(),allow_nan=False))


class TileLoads:
    """Read-only sensor pair force matrix. Same collision filters as 4E-0."""
    def __init__(self,env):
        paths = [env.contacts.sensor_paths[i] for i in env.cids]
        filters = [[p.split("/Cobra/")[0]+"/ground/"+a for a in ("approach","strip","exit")] for p in paths]
        self.view = env.sim.physics_sim_view.create_rigid_contact_view(paths,filters,max_contact_data_count=32*len(paths))
        self.ids = [list(self.view.sensor_paths).index(p) for p in paths]
        assert self.view.filter_count==3 and len(set(self.ids))==len(paths)
        self.buffer = []
        save("filters.json",dict(paths=paths,filters=filters,ids=self.ids))

    def capture(self):
        self.buffer.append(self.view.get_contact_force_matrix(DT)[:,:,2].clone())

    def flush(self,label):
        z = torch.stack(self.buffer).cpu().numpy()[:,self.ids,:].reshape(len(self.buffer),-1,4,3)
        self.buffer.clear()
        np.save(out/f"tiles_{label}.npy",z)


@torch.no_grad()
def evaluate(env):
    models = {}
    if args.stage.startswith("play") or (args.winner or "").startswith("H"):
        from isaaclab_tasks.user.traction_protective_control.cobra_flex.coordination_ppo import reload_actor
        for name in sorted({b[:2] for b,_ in env.cases if b.startswith("H") or b.startswith("S")}):
            models[name] = reload_actor(env,out,name,args.updates)
    n = env.num_envs
    methods = [Feedback(b) for b,_ in env.cases]
    env.point_recorder = loads = TileLoads(env)
    obs,_ = env.reset()
    loads.flush("settling")
    raw = np.concatenate(env.settling)
    np.save(out/"settling.npy",raw)
    loads_mean = raw[:,:,19:23].sum(2).mean(0)
    assert np.all((loads_mean>15)&(loads_mean<31))
    save("initial.json",dict(origin=env.origin.tolist(),heading=env.robot.data.heading_w.tolist(),
          roots=list(env.scene.env_prim_paths),mean_weight=loads_mean.tolist(),collision_filter=True))
    keys = [m+"-"+b for b,m in env.cases]
    logs = [CsvStream(out/(key+".csv")) for key in keys]
    mismatch = env.radius*(raw[-1,:,15:19]-raw[-101,:,15:19])-(raw[-1,:,3:7]-raw[-101,:,3:7])
    mismatch = mismatch/CONTROL
    chunks = []
    st = time.monotonic()
    for k in range(1500):
        live = np.flatnonzero(~env.done)
        pred = {name:model.location(obs).clamp(0,1).cpu().numpy() for name,model in models.items()}
        a = np.ones((n,4))
        records = {}
        for i in live:
            b = env.cases[i][0]
            rx = env.receiver[i].row
            if b[:2] in pred:
                z = pred[b[:2]][i].astype(float)
                candidate = np.repeat(z,2) if len(z)==2 else z
            else:
                candidate = methods[i].propose(env.ref[i],env.nav[i],env.imu[i],rx,mismatch[i])
            a[i]=project(candidate,b,k)
            row = dict(t=k*.05,ref=env.ref[i],nav=env.nav[i],goal=env.goal[i],error=env.error[i],
                       raw_nav=env.raw_nav[i],imu_ax=env.imu[i,0],imu_yaw=env.imu[i,1],**rx)
            for j,w in enumerate(WHEELS):
                row[w+"_previous"]=env.sent[i,j]
                row[w+"_candidate"]=candidate[j]
                row[w+"_ratio"]=a[i,j]
            records[i]=row
        pre = env.last_raw[-1]
        obs,info = env.transition(a)
        post = env.last_raw[-1]
        mismatch = (env.radius*(post[:,15:19]-pre[:,15:19])-(post[:,3:7]-pre[:,3:7]))/CONTROL
        chunks.append(env.last_raw)
        for i in live:
            row=records[i]
            row.update(pos=info["pos"][i],dx=info["dx"][i],edge=int(info["edge"][i]))
            sent=info["sent"][i]
            methods[i].sent.append(sent.copy())
            for j,w in enumerate(WHEELS):
                row[w+"_v"]=info["v"][i,j]
                row[w+"_sent"]=sent[j]
                row[("M1","M2","M4","M3")[j]]=int(round(sent[j]/RAD_S_PER_UNIT))
            logs[i].append(row)
        if (k+1)%50==0 or env.done.all():
            label=f"{k+1:04d}"
            loads.flush(label)
            np.save(out/f"raw_{label}.npy",np.concatenate(chunks))
            chunks.clear()
            for log in logs:
                log.flush()
            print("control",k+1,"live",len(live),"elapsed",time.monotonic()-st,flush=True)
        if env.done.all():
            break
    for log in logs:
        log.close()
    save("done.json",dict(names=keys,ticks=[x.count for x in logs],seconds=time.monotonic()-st))


try:
    training=args.stage.startswith("train")
    env=CoordinationEnv(cases(args.stage,args.winner),out.parents[2],out,evaluation=not training)
    if training:
        from isaaclab_tasks.user.traction_protective_control.cobra_flex.coordination_ppo import train
        train(env,out,args.stage[6:],args.updates)
    else:
        evaluate(env)
    env.sim.stop()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc())
    raise
finally:
    app.close()
