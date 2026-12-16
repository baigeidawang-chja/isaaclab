"""Run a single registered 4E-0 batch under Isaac Lab. Use run_cobra_critical.py."""
import argparse
import json
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--batch", required=True)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
out = args.output
app = AppLauncher(args).app

import torch
import numpy as np

from isaaclab_tasks.user.traction_protective_control.cobra_flex import slope_strip
from isaaclab_tasks.user.traction_protective_control.cobra_flex.patrol_env import PatrolEnv
from isaaclab_tasks.user.traction_protective_control.cobra_flex.patrol import DT, CONTROL, SUB
from isaaclab_tasks.user.traction_protective_control.cobra_flex.critical_passage import SPEC, Limit, demand
from isaaclab_tasks.user.traction_protective_control.cobra_flex.recording import CsvStream


def save(name, obj):
    (out/name).write_text(json.dumps(obj, indent=2, allow_nan=False))


class PassageEnv(PatrolEnv):
    def terrain_config(self):
        cfg = slope_strip.settings()
        cfg["conditions"].update(SPEC["materials"])
        return cfg

    def task_reference(self):
        return demand(self.tick, self.branches, self.switch)

    def _advance(self, desired):
        super()._advance(desired)
        if self.tick[0] < 0:
            self.settling.append(self.last_raw)
        if self.point_recorder is not None:
            self.point_recorder.pack()


class ContactPoints:
    """Read-only PhysX pair filters. Keep all reported points and tile IDs."""
    def __init__(self, env):
        self.buffers, self.data = [], []
        self.view = None
        sensors = [env.contacts.sensor_paths[i] for i in env.cids]
        filters = [[p.split("/Cobra/")[0]+"/ground/"+a for a in ("approach","strip","exit")]
                   for p in sensors]
        self.metadata = {"sensors": sensors, "filters": filters}
        try:
            view = env.sim.physics_sim_view.create_rigid_contact_view(
                sensors, filters, max_contact_data_count=32*len(sensors))
            order = list(view.sensor_paths)
            if sorted(order) != sorted(sensors) or view.filter_count != 3:
                raise RuntimeError("Unexpected contact filter dimensions or order")
            self.mapping = np.array([sensors.index(p) for p in order])
            self.view = view
            self.metadata.update(status="read", order=order)
        except Exception as exc:
            self.failed(exc)
        save("contact_source.json", self.metadata)

    def failed(self, exc):
        self.view = None
        self.metadata.update(status="unavailable", reason=repr(exc))
        save("contact_source.json", self.metadata)

    def capture(self):
        if self.view is None:
            return
        try:
            self.buffers.append(tuple(x.clone() for x in self.view.get_contact_data(DT)))
        except Exception as exc:
            self.failed(exc)

    def pack(self):
        if self.view is None:
            return
        try:
            force, xyz, normal, gap, counts, starts = [
                torch.stack(field).cpu().numpy() for field in zip(*self.buffers)]
            self.buffers.clear()
            k, sensor, tile = np.nonzero(counts)
            n = counts[k,sensor,tile].astype(int)
            inds = starts[k,sensor,tile].astype(int)
            if len(k) and (inds+n).max() > force.shape[1]:
                raise ValueError("Invalid contact buffer indices")
            idx = np.repeat(inds-n.cumsum()+n,n)+np.arange(n.sum())
            step = np.repeat(k,n)
            a = np.column_stack((step, np.repeat(self.mapping[sensor],n), np.repeat(tile,n),
                                 force[step,idx], xyz[step,idx], normal[step,idx], gap[step,idx]))
            a[:,0] += SUB*len(self.data)
            self.data.append(a.astype(np.float32))
        except Exception as exc:
            self.failed(exc)

    def flush(self, label):
        if self.data:
            np.save(out/f"points_{label}.npy", np.concatenate(self.data))
            self.data.clear()


def main():
    names = SPEC["order"][args.batch]
    cases = [tuple(reversed(name.split("-"))) for name in names]
    env = PassageEnv(cases, out.parents[2], out, detailed=True, evaluation=True)
    env.branches = [b for b,m in cases]
    env.switch = 1501 if args.batch=="anchor" else json.loads((out.parent/"clock.json").read_text())["tick"]
    env.settling = []
    env.point_recorder = points = ContactPoints(env)
    env.reset()
    np.save(out/"settling.npy", np.concatenate(env.settling))
    points.flush("settling")
    save("initial.json", dict(origin=env.origin.tolist(), heading=env.robot.data.heading_w.tolist(),
                               roots=list(env.scene.env_prim_paths), collision_filter=len(names)>1,
                               switch=env.switch, branches=env.branches))
    logs = [CsvStream(out/(s+".csv")) for s in names]
    policies = [Limit(b) for b in env.branches]
    chunks = []
    for k in range(1500):
        active = np.flatnonzero(~env.done)
        actions = np.zeros(len(names))
        records = {}
        for i in active:
            actions[i], cap = policies[i].send(env.ref[i], env.nav[i])
            records[i] = dict(t=k*CONTROL, cap=cap, last_sent=env.sent[i], goal=env.goal[i],
                              imu_ax=env.imu[i,0], imu_yaw=env.imu[i,1], **env.receiver[i].row)
        _,_,_,_,info = env.step(torch.as_tensor(actions))
        chunks.append(env.last_raw)
        # End a slot's log at the first boundary-control interval, never feed geometry to Limit.
        rows = env.last_raw
        edge = (np.abs(rows[:,:,1]) >= 1.80) | (rows[:,:,3:7].max(2) >= 7.80) | (rows[:,:,3:7].min(2) <= -2.80)
        env.done |= edge.any(0)
        for i in active:
            records[i].update({key: info[key][i] for key in
                               ("ref","raw_nav","nav","error","v","sent","action","pos","dx")})
            logs[i].append(records[i])
        if (k+1)%50 == 0 or env.done.all():
            np.save(out/f"raw_{k+1:04d}.npy", np.concatenate(chunks))
            chunks.clear()
            points.flush(f"{k+1:04d}")
            for log in logs:
                log.flush()
            print(names,k+1,info["pos"],env.exit_tick*DT,flush=True)
        if env.done.all():
            break
    for log in logs:
        log.close()
    save("done.json", dict(names=names, ticks=[x.count for x in logs]))
    env.sim.stop()


try:
    main()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc())
    raise
finally:
    sys.stdout.flush()
    app.close()
