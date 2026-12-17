"""One registered 4F-1R7 evaluation. Start with run_cobra_robust.py."""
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
from isaaclab_tasks.user.traction_protective_control.cobra_flex.robust_plan import Route, timing, CHANGES
from isaaclab_tasks.user.traction_protective_control.cobra_flex.robust_actor import Cache, load, Mission
from isaaclab_tasks.user.traction_protective_control.cobra_flex.patrol import Receiver
from isaaclab_tasks.user.traction_protective_control.cobra_flex.recording import CsvStream
from isaaclab_tasks.user.traction_protective_control.cobra_flex.protocol import RAD_S_PER_UNIT, WHEELS, WIRE_FIELDS


def save(name, value):
    (out/name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2,
                                     default=lambda x: x.item()), encoding="utf-8")



root=out.parent
registry=[Route(**kw) for kw in json.loads((out/"registered.json").read_text())]
index=json.loads((root/"state.json").read_text())["stages"]


def path(stage):
    return root/index[stage]["dir"]


from isaaclab_tasks.user.traction_protective_control.cobra_flex.robust_plan import require_freeze, routes
if args.stage=="c1":
    require_freeze(index)
    assert json.loads((path("freeze")/"done.json").read_text())["locked"]
assert registry==routes(args.stage)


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


@torch.no_grad()
def evaluate(env):
    policies={}
    for name in sorted({r.network for r in registry}):
        if name!="B1":
            previous=Path(json.loads((root/"preregistration.json").read_text())["old"])
            policies[name]=load(name,previous,path("fit"))
    missions={i:Mission(r.key,r.key+"/original") for i,r in enumerate(registry) if r.mode=="task"}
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
    for k in range(1500):
        live = np.flatnonzero(~env.done)
        saved.append(cache.data.copy())
        inference = {}
        for name, policy in policies.items():
            t0 = time.perf_counter_ns()
            probs = policy.prob(env.frames, cache.data)
            inference[name] = (probs, (time.perf_counter_ns()-t0)/1e6)
        rows = {}
        env.fixed[:]=9999
        final={}
        decision = np.zeros(n,bool)
        for i in live:
            r=registry[i]
            p,ms=0.,0.
            if r.network in policies:
                probs,ms=inference[r.network]
                p=float(probs[i])
                assert np.isfinite(p)
            decision[i]=p>.5
            forced=r.mode=="pulse" and k==61
            if forced:
                env.fixed[i]=k
            if i in missions:
                act=missions[i].step(k,p,env.ref[i]>0,env.nav[i],env.frames[i,-1])
                assert act["pending"]==env.gate.pending[i]
                authority.append(act)
                final[i]=act["final"]
                if act["blocked"]:
                    env.fixed[i]=k
            rows[i] = dict(t=k*.05, ref=env.ref[i], nav=env.nav[i], drive=env.drive[i], raw_nav=env.raw_nav[i],
                           goal=env.goal[i], error=env.error[i], imu_ax=env.imu[i, 0], imu_yaw=env.imu[i, 1],
                           **env.receiver[i].row, prob=p,
                           source=r.network,forced=int(forced),queued=int(env.gate.pending[i]),
                           decision=int(decision[i]), inference_ms=ms, request=int(decision[i] and env.ref[i]>0))
        obs, z = env.advance(decision)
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
        if (k+1)%50 == 0 or env.done.all():
            label = f"{k+1:04d}"
            env.point_recorder.flush(label)
            np.save(out/f"raw_{label}.npy", np.concatenate(blocks))
            np.save(out/f"yaw_{label}.npy", np.concatenate(yaw))
            blocks.clear()
            yaw.clear()
            for writer in writers:
                writer.flush()
            print("control", k+1, "live", len(live), "elapsed", time.monotonic()-start, flush=True)
        if env.done.all():
            break
    assert env.done.all()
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
    env.gate.latching[:]=[r.mode=='Z' for r in registry]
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
    evaluate(env)
    env.sim.stop()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc())
    raise
finally:
    app.close()
