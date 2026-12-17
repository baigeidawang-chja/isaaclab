"""One registered 4F-1 stage. Start with run_cobra_night.py."""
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
from isaaclab_tasks.user.traction_protective_control.cobra_flex.night import Monitor, median_alert, routes
from isaaclab_tasks.user.traction_protective_control.cobra_flex.recording import CsvStream
from isaaclab_tasks.user.traction_protective_control.cobra_flex.protocol import RAD_S_PER_UNIT, WHEELS, WIRE_FIELDS


def save(name, value):
    (out/name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2,
                                     default=lambda x: x.item()), encoding="utf-8")



root=out.parent
registry=routes(args.stage)
index=json.loads((root/"state.json").read_text())["stages"]


def path(stage):
    return root/index[stage]["dir"]


@torch.no_grad()
def evaluate(env):
    policies={}
    for name in sorted({r.network for r in registry if r.network}):
        from isaaclab_tasks.user.traction_protective_control.cobra_flex.night_ppo import reload_model
        policies[name]=reload_model(path("train_"+name),path("risk"),env.device,out)
    n=env.num_envs
    threshold=json.loads((path("history")/"done.json").read_text())["threshold"]
    rules=[Monitor() for _ in registry]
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
            probs, risk = (v.cpu().numpy() for v in policy(obs))
            inference[name] = (probs, risk, (time.perf_counter_ns()-t0)/1e6)
        rows = {}
        decision = np.zeros(n, bool)
        for i in live:
            b = env.cases[i][0]
            t0 = time.perf_counter_ns()
            f = rules[i].update(env.frames[i,-1],k*.05)
            score,r1,rh=f["axle"],f["R1"],f["RH"]
            alarm=median_alert(f,threshold)
            ms = (time.perf_counter_ns()-t0)/1e6
            p=risk=None
            if b in ("R1","RH"):
                decision[i]=bool(f[b])
            if b in ("M10","M10d"):
                decision[i]=alarm
            model=registry[i].network
            if model:
                prob,rs,ms=inference[model]
                p=float(prob[i])
                risk=float(rs[i]) if model not in ("H","S") else None
                decision[i]=p>.5
            rows[i] = dict(t=k*.05, ref=env.ref[i], nav=env.nav[i], drive=env.drive[i], raw_nav=env.raw_nav[i],
                           goal=env.goal[i], error=env.error[i], imu_ax=env.imu[i, 0], imu_yaw=env.imu[i, 1],
                           **env.receiver[i].row, score=score,m10=f.get("m10"),m10_alarm=int(alarm),risk=risk, r1=int(r1), rh=int(rh), prob=p,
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
    save("reports.json", {key: r.events for key, r in zip(keys, env.gate.receivers)})
    save("done.json", dict(names=keys, ticks=[w.count for w in writers], seconds=time.monotonic()-start))


try:
    training = args.stage.startswith("train_")
    env=RiskEnv([(r.method,r.material) for r in registry],root.parents[1],out,not training)
    env.direct[:]=[r.direct for r in registry]
    env.gate.latching[:]=[r.latch for r in registry]
    env.fixed[:]=[r.send if r.send>=0 else 9999 for r in registry]
    env.extend[:]=[not training and bool(r.network or r.send>=0) for r in registry]
    save("routes.json",[r.row() for r in registry])
    if training:
        from isaaclab_tasks.user.traction_protective_control.cobra_flex.night_ppo import train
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
        train(env,out,args.stage[6:],path("risk"),args.output.parent/"state.json")
    else:
        evaluate(env)
    env.sim.stop()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc())
    raise
finally:
    app.close()
