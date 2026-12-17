"""One registered 4F-1R4 evaluation. Start with run_cobra_sequence.py."""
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
from isaaclab_tasks.user.traction_protective_control.cobra_flex.sequence_brake import Route, OLD, FITS, active_name, override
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


@torch.no_grad()
def evaluate(env):
    policies={}
    names={active_name(r,t) for r in registry for t in (0,146)}
    old=Path(json.loads((root/"preregistration.json").read_text())["old"])
    for name in sorted(names):
        from isaaclab_tasks.user.traction_protective_control.cobra_flex.first_policy import load_model
        folder=(old/json.loads((old/"state.json").read_text())["stages"]["learn"]["dir"]
                if name==OLD else path(FITS[name]))
        policies[name]=load_model(folder,name)
    n=env.num_envs
    obs, _ = env.reset()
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
        inference = {}
        for name, policy in policies.items():
            t0 = time.perf_counter_ns()
            probs = policy.prob(env.frames)
            inference[name] = (probs, (time.perf_counter_ns()-t0)/1e6)
        rows = {}
        decision = np.zeros(n,bool)
        for i in live:
            r=registry[i]
            p,ms=None,0.
            if r.network:
                probs,ms=inference[active_name(r,k)]
                p=float(probs[i])
                assert np.isfinite(p)
            decision[i]=override(r.method,k) or r.decision(k,p)
            rows[i] = dict(t=k*.05, ref=env.ref[i], nav=env.nav[i], drive=env.drive[i], raw_nav=env.raw_nav[i],
                           goal=env.goal[i], error=env.error[i], imu_ax=env.imu[i, 0], imu_yaw=env.imu[i, 1],
                           **env.receiver[i].row, prob=p,
                           source=active_name(r,k),forced=int(override(r.method,k)),queued=int(env.gate.pending[i]),
                           decision=int(decision[i]), inference_ms=ms, request=int(decision[i] and env.ref[i]>0))
        obs, z = env.advance(decision)
        for i in live:
            row = rows[i]
            row.update(applied=int(z["applied"][i]), pos=z["pos"][i], dx=z["dx"][i],
                       velocity=z["velocity"][i], edge=int(z["lost"][i]))
            for j, w in enumerate(WHEELS):
                u = z["sent"][i, j]
                row[w+"_sent"] = u
                row[WIRE_FIELDS[w]] = int(round(u/RAD_S_PER_UNIT))
            writers[i].append(row)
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
    save("reports.json", {key: (rx.events if route.method not in ("B","C","DSeq","DCorr") else []) for key,rx,route in zip(keys,env.gate.receivers,registry)})
    save("manual_edges.json",{key:rx.events for key,rx,route in zip(keys,env.gate.receivers,registry) if route.method in ("B","C","DSeq","DCorr")})
    save("done.json", dict(names=keys, ticks=[w.count for w in writers], seconds=time.monotonic()-start))


try:
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(42)
    np.random.seed(42)
    env=RiskEnv([(r.method,r.material) for r in registry],root.parents[1],out,True)
    env.direct[:]=[r.direct for r in registry]
    env.gate.latching[:]=[r.latch for r in registry]
    env.fixed[:]=[r.send if r.send>=0 else 9999 for r in registry]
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
    save("reset_pose.json", dict(legacy=default.tolist(), actual=initial.tolist()))
    default.copy_(torch.as_tensor(initial, device=env.device))
    evaluate(env)
    env.sim.stop()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc())
    raise
finally:
    app.close()
