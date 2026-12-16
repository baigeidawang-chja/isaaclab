"""Single-process GPU entry for the Cobra straight Gym task. One stage per process."""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

start = time.monotonic()
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--stage", choices=["bench","dry","oil","train","play"], required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--checkpoint", type=Path)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
out = args.output
args.headless = True
launcher = AppLauncher(args)
app = launcher.app

import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.user.traction_protective_control.cobra_flex.patrol import CFG, CASES, OBS, Comparator
from isaaclab_tasks.user.traction_protective_control.cobra_flex.recording import CsvStream


def save(name, data):
    (out/name).write_text(json.dumps(data, indent=2, default=lambda x:x.item(), allow_nan=False))


def bench(env):
    n = env.num_envs
    startup = time.monotonic()-start
    st = time.monotonic()
    obs, _ = env.reset()
    reset_time = time.monotonic()-st
    assert obs.shape == (n,len(OBS)) and env.action_space.shape == (1,)
    load = env.raw["normal_z"].mean((0,2))*4
    if not np.all((load > 15) & (load < 31)):
        raise RuntimeError(f"Check collision filtering {load}")
    rates = []
    trace = []
    fixed = 400 if n==32 else 79
    for k in range(fixed+11):
        a = torch.ones((n,1),device=env.device) if k<=fixed else torch.rand((n,1),device=env.device)
        if k==fixed:
            a.zero_()
            before = env.servo.integral.clone()
        tic = time.monotonic()
        obs, reward, term, trunc, info = env.step(a)
        torch.cuda.synchronize()
        rates.append(time.monotonic()-tic)
        trace.append([k,*info["pos"]])
        if k==fixed:
            assert (info["sent"]==0).all() and before.abs().max()>0 and env.servo.integral.abs().max()>0
            assert env.raw["omega"][0].any()
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        assert not term.any() and not trunc.any()
    tic = time.monotonic()
    counts = env.servo.count.copy()
    integral = env.servo.integral.clone()
    tick = env.tick.copy()
    seq = [x.driver.sequence for x in env.receiver]
    env.reset_idx(np.array([0]))
    partial = time.monotonic()-tic
    assert env.servo.count[0]==0 and not env.servo.integral[0].any()
    assert np.array_equal(counts[1:],env.servo.count[1:]) and torch.equal(integral[1:],env.servo.integral[1:])
    env._observe()
    for _ in range(21):
        env.step(torch.ones((n,1),device=env.device))
    assert list(env.tick)==[1,*list(tick[1:]+21)]
    assert env.receiver[0].driver.sequence==2
    assert all(env.receiver[i].driver.sequence>seq[i] for i in range(1,n))
    assert np.array_equal(env.servo.count[1:],counts[1:]+2100)
    free,total = torch.cuda.mem_get_info()
    rate = 1/np.mean(rates[10:90])
    np.savetxt(out/"positions.csv", trace, delimiter=",")
    result = dict(n=n, startup_s=startup, reset_s=reset_time, partial_dispatch_s=partial,
                  free_mib=free/2**20, gpu_used_mib=(total-free)/2**20, peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,
                  steps_s=rate, samples_s=n*rate, mean_load_n=load.tolist(), partial_reset=True,
                  zero_without_reset=True, fixed_steps=fixed, obs_dim=len(OBS), observations_finite=True)
    save("bench.json",result)
    print(result,flush=True)


def matrix(env):
    obs,_ = env.reset()
    np.save(out/"initial.npy",env.initial)
    save("initial.json",dict(origin=env.origin.tolist(), heading=env.robot.data.heading_w.tolist()))
    logs = [CsvStream(out/f"{v}-{c}.csv") for v,c in CASES]
    drivers = [CsvStream(out/f"{v}-{c}_driver.csv") for v,c in CASES]
    methods = [Comparator() for _ in CASES]
    bypass = np.array([c=="B0" for _,c in CASES])
    chunks = []
    for k in range(1500):
        live = ~env.done
        a = [0. if not live[i] else 1. if bypass[i] else methods[i].action(c,env.ref[i],env.receiver[i].row)
             for i,(_,c) in enumerate(CASES)]
        for i in np.flatnonzero(live):
            drivers[i].append(dict(t=k*.05, **env.receiver[i].row, imu_ax=env.imu[i,0],
                                   imu_yaw=env.imu[i,1], previous_cmd=env.sent[i], previous_action=env.prev[i]))
        obs,_,_,_,info = env.step(torch.tensor(a, dtype=torch.float64), bypass=bypass)
        chunks.append(env.last_raw)
        for i in np.flatnonzero(live):
            logs[i].append(dict(t=k*.05, **{key:info[key][i] for key in
                ("ref","raw_nav","nav","error","v","sent","action","pos","dx")},
                saturated=int(not bypass[i] and info["raw_nav"][i]!=info["nav"][i])))
        if k%50==49 or env.done.all():
            np.save(out/f"raw_{k+1:04d}.npy",np.concatenate(chunks))
            chunks.clear()
            for log in logs+drivers:
                log.flush()
            print(k+1,env.exit_tick*.0005,info["pos"],time.monotonic()-start,flush=True)
        if env.done.all():
            break
    for log in logs+drivers:
        log.close()
    save("done.json",dict(steps=[x.count for x in logs],wall_s=time.monotonic()-start))


def main():
    mode = args.stage
    n = args.num_envs
    if mode in ("dry","oil"):
        cases = [(v,mode) for v,c in CASES]
    else:
        cases = [(("V2","V1")[i//2%2], ("dry","oil")[i%2]) for i in range(n)]
    print("Gym registration",gym.spec(CFG["id"]),flush=True)
    env = gym.make(CFG["id"],cases=cases, data_root=out.parents[2],output=out,
                   detailed=mode in ("dry","oil"), evaluation=mode in ("dry","oil","play")).unwrapped
    with torch.no_grad():
        if mode=="bench":
            bench(env)
        elif mode in ("dry","oil"):
            matrix(env)
        else:
            from isaaclab_tasks.user.traction_protective_control.cobra_flex.patrol_ppo import execute
            with torch.enable_grad():
                execute(env, mode, out, args.checkpoint)
    env.sim.stop()


try:
    main()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc())
    traceback.print_exc()
    raise
finally:
    sys.stdout.flush()
    app.close()
