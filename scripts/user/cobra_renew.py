"""One registered 4F-2A-R continuous simulation. Start with run_cobra_renew.py."""
import argparse
import json
from pathlib import Path
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--stage", required=True)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
out = args.output

import numpy as np
import torch
from isaaclab_tasks.user.traction_protective_control.cobra_flex.risk_env import RiskEnv
from isaaclab_tasks.user.traction_protective_control.cobra_flex.renew_plan import Job, timing, CHANGES, count_proposal
from isaaclab_tasks.user.traction_protective_control.cobra_flex.retreat_dispatch import Dispatch, wire
from isaaclab_tasks.user.traction_protective_control.cobra_flex.settled_actor import load as old_model
from isaaclab_tasks.user.traction_protective_control.cobra_flex.coordination import boundary
from isaaclab_tasks.user.traction_protective_control.cobra_flex.robust_actor import Cache, load, Mission
from isaaclab_tasks.user.traction_protective_control.cobra_flex.patrol import Receiver
from isaaclab_tasks.user.traction_protective_control.cobra_flex.recording import CsvStream
from isaaclab_tasks.user.traction_protective_control.cobra_flex.protocol import RAD_S_PER_UNIT, WHEELS, WIRE_FIELDS


def save(name, value):
    (out/name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2,
                                     default=lambda x: x.item()), encoding="utf-8")



root=out.parent
registry=[Job(**kw) for kw in json.loads((out/"registered.json").read_text())]
index=json.loads((root/"state.json").read_text())["stages"]


def path(stage):
    return root/index[stage]["dir"]


def read(p):
    return json.loads(p.read_text())


class Experiment(RiskEnv):
    def __init__(self,*args):
        super().__init__(*args)
        self.configs=[timing(self.timing,r.case) for r in registry]
        self.receiver=[Receiver(cfg) for cfg in self.configs]
        save("timings.json",self.configs)

    def reset_idx(self,indices):
        super().reset_idx(indices)
        for i in indices:
            self.receiver[i]=Receiver(self.configs[i])


    def extend_step(self,targets):
        assert (self.tick>=737).all() and self.done.all()
        self.sent[:]=targets
        self._advance(self.sent)
        for i,rx in enumerate(self.receiver):
            rx.update(self.tick[i], self.last_raw[:,i,11:15],self.last_raw[:,i,35:39])
        self.tick+=1
        pos=self._position()
        result=dict(pos=pos,dx=pos-self.pos,velocity=self.sent[:,0]*self.radius,
                    lost=boundary(self.last_raw).any(0),sent=self.sent.copy(),applied=self.sent[:,0]==0)
        self.observe_extension()
        return result

    def _observe(self):
        # RiskEnv would zero all history at the terminal tick. Defer exactly this call.
        if self.done.all() and (self.tick==737).all():
            return None
        return super()._observe()

    def observe_extension(self):
        assert self.done.all()
        self.done[:]=False
        super()._observe()
        self.done[:]=True


@torch.no_grad()
def evaluate(env):
    policies={}
    source=read(path("history")/"done.json")
    for name in sorted({r.network for r in registry}):
        policies[name]=(load(name,None,Path(source["robust"])) if name=="HU-Robust"
                        else old_model(name,Path(source["hu"])))
    model=None
    if any(r.learned for r in registry):
        from isaaclab_tasks.user.traction_protective_control.cobra_flex.retreat_net import restore
        rec=read(path({"dev":"fit","dev2":"tune"}.get(args.stage,"freeze"))/"done.json")
        model=restore(Path(rec["model"]),rec["sha"])
        save("model.json",dict(path=rec["model"],sha=rec["sha"]))
    ids=[root.name+"/"+out.name+"/"+r.key for r in registry]
    missions={i:Mission(v,v+"/original") for i,v in enumerate(ids)}
    dispatch=[]
    hidden={}
    outputs=[]
    inputs=[]
    sensor=[]
    decisions=CsvStream(out/"dispatch.csv")
    counts=[0]*env.num_envs
    packets=CsvStream(out/"polls.csv")
    authority=CsvStream(out/"permissions.csv") if missions else None
    n=env.num_envs
    cache=Cache(n)
    saved=[]
    obs, _ = env.reset()
    cache.reset(np.arange(n))
    env.point_recorder.flush("settling")
    save("filters.json", env.point_recorder.mapping)
    np.save(out/"settling.npy", np.concatenate(env.settling))
    np.save(out/"settling_yaw.npy", np.concatenate(env.yaw_settle))
    save("initial.json", dict(roots=list(env.scene.env_prim_paths), origin=env.origin.tolist(),
                              heading=env.robot.data.heading_w.tolist()))
    keys = [m+"-"+b for b, m in env.cases]
    writers = [CsvStream(out/(key+".csv")) for key in keys]
    blocks, yaw = [], []
    start = time.monotonic()
    for k in range(1037):
        j=k-737
        if j==0:
            assert env.done.all() and (env.cap==737).all() and env.gate.pending.all()
            env.observe_extension()
            dispatch=[Dispatch(missions[i]) for i in range(n)]
            save("grants.json",[b.issue() for b in dispatch])
            env.gate.pending[:]=False
            save("handoff.json",dict(k=k,raw=env.last_raw[-1].tolist(),origin=env.origin.tolist(),
                  ramp=env.ramp.tolist(),seq=[r.driver.sequence for r in env.receiver],acked=[len(m.acks) for m in missions.values()]))
        assert (env.tick==k).all()
        sensor.append(env.frames[:,-1].copy())
        live = np.arange(n) if j>=0 else np.flatnonzero(~env.done)
        assert len(live)==n
        saved.append(cache.data.copy())
        inference = {}
        for name, policy in (policies.items() if j<0 else []):
            t0 = time.perf_counter_ns()
            probs = policy.prob(env.frames, cache.data)
            inference[name] = (probs, (time.perf_counter_ns()-t0)/1e6)
        rows = {}
        env.fixed[:]=9999
        final={}
        decision = np.zeros(n,bool)
        targets=[]
        h_log=np.zeros((n,32))
        if j>=0:
            obs=np.concatenate([env.frames,cache.data[:,:,:,0]/8,cache.data[:,:,:,1]],axis=2)
            inputs.append(obs.copy() if not j else obs[:,-1:].copy())
        for i in live:
            r=registry[i]
            p,ms=0.,0.
            if j<0:
                probs,ms=inference[r.network]
                p=float(probs[i])
                assert np.isfinite(p)
                decision[i]=p>.5
                act=missions[i].step(k,p,env.ref[i]>0,env.nav[i],env.frames[i,-1])
                assert act["pending"]==env.gate.pending[i]
                authority.append(act)
                final[i]=act["final"]
                if act["blocked"]:
                    env.fixed[i]=k
                pending=act["pending"]
                forced=False
            else:
                p=None
                if r.learned:
                    pre=torch.from_numpy(inputs[-1][i:i+1])
                    logits,h=model(pre,hidden.get(i))
                    hidden[i]=h
                    p=float(logits[0,-1].sigmoid())
                    assert np.isfinite(p)
                    h_log[i]=h[0,0].numpy()
                if r.role=="count5":
                    decision[i]=count_proposal(counts[i],dispatch[i].queue,dispatch[i].valid(k*.05),r.cover(j),r.n)
                else:
                    decision[i]=r.propose(j,p,counts[i])
                act=dispatch[i].tick(k,decision[i],r.cover(j),r.role=="revoke" and j==1)
                pending=act["pending"]
                forced=act["override"] or not act["send_ok"]
                packet,desired=wire(act["actual"],env.radius)
                targets.append(desired)
                counts[i]+=int(act["actual"])
                decisions.append(dict(key=r.key,k=k,j=j,t=k*.05,vehicle=ids[i],permit=dispatch[i].p.nonce,
                    role=r.role,p=p,**act,**packet))
            rows[i] = dict(t=k*.05, ref=env.ref[i], nav=env.nav[i], drive=env.drive[i], raw_nav=env.raw_nav[i],
                           goal=env.goal[i], error=env.error[i], imu_ax=env.imu[i, 0], imu_yaw=env.imu[i, 1],
                           **env.receiver[i].row, prob=p,
                           source=r.network if j<0 else r.role,forced=int(forced),queued=int(pending),
                           decision=int(decision[i]), inference_ms=ms, request=int(j<0 and decision[i] and env.ref[i]>0))
        if j<0:
            obs,z=env.advance(decision)
        else:
            outputs.append(h_log)
            z=env.extend_step(np.stack(targets))
        for i,velocity in final.items():
            assert velocity==z["velocity"][i]
        cache.sent(live,z["sent"][live])
        for i in live:
            row = rows[i]
            row.update(applied=int(z["applied"][i]), pos=z["pos"][i], dx=z["dx"][i],
                       velocity=z["velocity"][i], edge=int(z["lost"][i]))
            for j, w in enumerate(WHEELS):
                u = z["sent"][i, j]
                row[w+"_sent"] = u
                row[WIRE_FIELDS[w]] = int(round(u/RAD_S_PER_UNIT))
            writers[i].append(row)
            for pkt in env.receiver[i].packets:
                packets.append(dict(vehicle=keys[i],slot=i,decision_tick=int(np.ceil(pkt["receive_time_s"]*20-1e-9)),**pkt))
        blocks.append(env.last_raw)
        yaw.append(env.yaw)
        if (k+1)%50 == 0 or k in (736,1036):
            label = f"{k+1:04d}"
            env.point_recorder.flush(label)
            np.save(out/f"raw_{label}.npy", np.concatenate(blocks))
            np.save(out/f"yaw_{label}.npy", np.concatenate(yaw))
            blocks.clear()
            yaw.clear()
            for writer in writers:
                writer.flush()
            print("control", k+1, "live", len(live), "elapsed", time.monotonic()-start, flush=True)
    assert env.done.all() and (env.tick==1037).all()
    decisions.close()
    np.savez_compressed(out/"network.npz",sensors=np.stack(sensor),inputs=np.concatenate(inputs,axis=1),
                        hidden=np.stack(outputs))
    for writer in writers:
        writer.close()
    packets.close()
    if authority:
        authority.close()
        save("ack.json",{keys[i]:m.acks for i,m in missions.items()})
    np.savez_compressed(out/"history.npz",packets=np.stack(saved))
    save("reports.json", {key:rx.events for key,rx in zip(keys,env.gate.receivers)})
    save("done.json", dict(names=keys, ticks=[w.count for w in writers], seconds=time.monotonic()-start))


try:
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(42)
    np.random.seed(42)
    env=Experiment([(r.method,r.material) for r in registry],root.parents[1],out,True)
    env.direct[:]=False
    env.gate.latching[:]=False
    env.fixed[:]=9999
    env.extend[:]=True
    save("routes.json",[r.row() for r in registry])
    assert not env.gate.pending.any() and (env.fixed==9999).all()
    from isaaclab_tasks.user.traction_protective_control.cobra_flex.night import reset_from_spawn
    # The asset parent is at 2 mm; the link used by write_root_state_to_sim is not.
    # Capture all slots before any settling, with their actual initial velocities.
    view = env.robot.root_physx_view
    pose = view.get_root_transforms().clone()
    state = torch.cat((pose[:, :3], pose[:, 6:7], pose[:, 3:6], view.get_root_velocities()), 1)
    default = env.robot.data.default_root_state
    initial = reset_from_spawn(state.cpu().numpy())
    legacy=default.tolist()
    shifted=initial.copy()
    shifted[:,:3]+=np.outer([CHANGES[r.case][2] for r in registry],env.tangent)
    default.copy_(torch.as_tensor(shifted, device=env.device))
    ids=torch.tensor([i for i,r in enumerate(registry) if CHANGES[r.case][2]],
                     device=env.device,dtype=torch.long)
    if len(ids):
        env.robot.write_root_state_to_sim(default[ids].clone(),env_ids=ids)
    actual=view.get_root_transforms().clone()
    after=torch.cat((actual[:,:3],actual[:,6:7],actual[:,3:6],view.get_root_velocities()),1)
    save("reset_pose.json",dict(legacy=legacy,before=initial.tolist(),requested=shifted.tolist(),
                                actual=after.tolist(),explicit=ids.tolist(),joints=env.robot.data.joint_pos.tolist()))
    np.testing.assert_allclose(after.cpu().numpy(),shifted,atol=2e-6,rtol=0)
    observer=None
    if args.stage=="contact":
        from isaaclab_tasks.user.traction_protective_control.cobra_flex.settled_points import Observer

        class Review(Observer):
            def capture(self):
                if self.t<73700:
                    self.t+=1
                    self.original()
                    return
                super().capture()
                self.base.append(self.env.robot.data.root_state_w.cpu().numpy().copy())

        observer=Review(env)
        observer.centers=np.arange(73700,103701,1000)
        observer.info["centers"]=observer.centers.tolist()
        observer.base=[]
    evaluate(env)
    if observer:
        observer.close()
        np.save(out/"body.npy",np.stack(observer.base))
    env.sim.stop()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc())
    raise
finally:
    app.close()
