"""Pair gates and learner checks, without any simulator or training entry."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from analyze_cobra_patrol import read, save, batch, CFG, CASES, SLOPE, TANGENT, DT, contact, spans
from cobra_flex.patrol import rewards


def summarize(root):
    out = root/"analysis"
    frames = [pd.read_csv(out/(m+".csv")) for m in ("dry","oil")]
    results = pd.concat(frames,ignore_index=True)
    pair_rows = []
    dry, oil = (root/(m+"_v2") for m in ("dry","oil"))
    for k in ("timing","clock","source","actuator","geometry","reference_hashes"):
        assert read(dry/"runtime.json")[k]==read(oil/"runtime.json")[k]
    dry0,oil0 = [np.load(p/"initial.npy") for p in (dry,oil)]
    dry_trace,oil_trace = [np.concatenate(list(batch(p))[:5]) for p in (dry,oil)]
    g = SLOPE["pair_gate"]
    for i,(v,c) in enumerate(CASES):
        dr,op = frames[0].iloc[i],frames[1].iloc[i]
        keep = dry_trace[:,i,3:7].max(axis=1) < .30-g["pre_entry_margin_m"]
        stop = np.flatnonzero(~keep)[0]
        delta = dry_trace[:stop,i].astype(float)-oil_trace[:stop,i]
        peak = lambda z:float(np.max(np.abs(z)))
        diffs = dict(initial=peak(dry0[i]-oil0[i]),pre_speed=peak(delta[:,7:10]@TANGENT),
                     pre_s=peak(delta[:,:3]@TANGENT),pre_heading=peak(delta[:,10]))
        passed = (diffs["initial"]<=g["initial_state_atol"] and diffs["pre_speed"]<=g["pre_entry_speed_atol_m_s"]
                  and diffs["pre_s"]<=g["pre_entry_position_atol_m"] and diffs["pre_heading"]<=g["pre_entry_heading_atol_rad"])
        pair_rows.append(dict(demand=v,mode=c,pre_end_s=stop*DT,**diffs,prefix_pass=passed,
                              dry_gate=dr.strict_dry_pass,oil_contact=op.contact_ok,
                              qualified=passed and dr.strict_dry_pass and op.contact_ok))
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(out/"pairs.csv",index=False)
    rows=[]
    for (v,m),f in results.groupby(["demand","medium"]):
        for base in ("B0","B1"):
            b = f[f["mode"]==base].iloc[0]
            for _,x in f.iterrows():
                metrics = ("deficit30_m","bad30_s","confirmed30_s","exit_s","rollback_mm","moving_rollback_mm",
                           "slip30_rms_m_s","intervention30_m","zero_command30_s","deficit_eligible_m")
                rows.append(dict(id=x.id,versus=base,**{"delta_"+k:x[k]-b[k] for k in metrics}))
    pd.DataFrame(rows).to_csv(out/"deltas.csv",index=False,na_rep="NA")
    results.merge(pairs,on=["demand","mode"]).to_csv(out/"conditions.csv",index=False,na_rep="NA")
    pd.concat([pd.read_csv(out/("historical_"+m+".csv")) for m in ("dry","oil")]).to_csv(out/"historical.csv",index=False)
    print(pairs.to_string(index=False))


def benchmark(root):
    out = root/"analysis"
    sizes = CFG["benchmark_sizes"]
    records = []
    for n in sizes:
        path = root/f"bench{n}_v2"
        record = read(path/"bench.json")
        positions = np.loadtxt(path/"positions.csv",delimiter=",")[:record["fixed_steps"],1:]
        delta = []
        for i in range(n):
            v,m = ("V2","V1")[i//2%2], ("dry","oil")[i%2]
            ref = pd.read_csv(out/f"{v}-B1-{m}.csv")
            delta.append(float(np.max(abs(positions[:,i]-ref.pos.to_numpy()[:len(positions)]))))
        record["max_a1_difference_m"]=max(delta)
        record["launch_to_exit_s"]=read(path/"exit.json")["end"]-read(path/"exit.json")["start"]
        records.append(record)
    df=pd.DataFrame(records).drop(columns="mean_load_n")
    print(df.to_string(index=False))
    df.to_csv(out/"benchmark.csv",index=False)
    assert df.max_a1_difference_m.max()<1e-6
    candidates = df[df.partial_reset & df.zero_without_reset & df.observations_finite & (df.free_mib>=1024)]
    n = int(candidates.loc[candidates.samples_s.idxmax(),"n"])
    save(out/"selection.json",dict(n=n,rule=CFG["selection"]))
    return n


def replay_comparison(out, log, contacts):
    """Only compare intervals actually observed; repeated slots are not blind trials."""
    rows = []
    for i, trace in log.groupby("env"):
        demand, medium = trace[["demand", "ground"]].iloc[0]
        baseline = pd.read_csv(out/f"{demand}-B1-{medium}.csv").iloc[:600]
        np.testing.assert_allclose(trace.t, baseline.t)
        np.testing.assert_allclose(trace.ref, baseline.ref)
        eligible = trace.t >= 4
        deficit = (.05 * trace.ref - trace.dx).clip(lower=0)[eligible].sum()
        starts, ends = spans((eligible & (trace.dx < .025*trace.ref)).to_numpy())
        lengths = ends - starts
        cost = (.05 * (trace.nav - trace.v)).sum()
        rows.append(dict(env=i, demand=demand, medium=medium, deficit30_m=deficit,
                         b1_m=baseline.eligible_loss.iat[-1],
                         delta_m=deficit-baseline.eligible_loss.iat[-1],
                         confirmed30_s=.05*lengths[lengths>=20].sum(),
                         intervention30_m=cost, mean_ratio=trace.action[trace.ref>0].mean(),
                         zero_command30_s=.05*((trace.ref>0)&(trace.sent==0)).sum(),
                         contact30=contacts[i]["passed"]))
    table = pd.DataFrame(rows)
    table.to_csv(out/"replay_comparison.csv", index=False)
    print(table.groupby(["demand","medium"]).mean(numeric_only=True).to_string())


def reward_audit(out):
    """Offline diagnostic only. No comparator trajectory goes into skrl."""
    rows = []
    for run in pd.read_csv(out/"conditions.csv").itertuples():
        if run.mode == "B0":
            continue  # B0 bypasses the navigation command used by the policy.
        f = pd.read_csv(out/(run.id+".csv")).iloc[:600]
        first_exit = (f.t.to_numpy() < run.exit_s) & (f.t.to_numpy()+.05 >= run.exit_s)
        parts = rewards(f.dx.to_numpy(), f.ref.to_numpy(), f.nav.to_numpy(), f.action.to_numpy(),
                        f.action.shift(fill_value=1.).to_numpy(), first_exit)
        total = sum(parts.values())
        rows.append(dict(id=run.id, total=total.sum(),
                         from_step_discounted=np.dot(total[300:], CFG["ppo"]["discount_factor"]**np.arange(300)),
                         **{k:v.sum() for k,v in parts.items()}))
    pd.DataFrame(rows).to_csv(out/"reward_audit.csv",index=False)


def learner(root):
    out=root/"analysis"
    train = read(root/"train/summary.json")
    play = read(root/"play/summary.json")
    assert train["updates"]==3 and train["after_step_samples"]>0
    assert train["checkpoint_sha256"]==play["checkpoint_sha256"] and play["loaded_probe_match"]
    n=read(out/"selection.json")["n"]
    contacts=[]
    for mode in ("train","play"):
        path=root/mode
        log=pd.read_csv(path/"steps.csv")
        obs=np.load(path/"actor.npy")
        load=np.load(path/"normal_z.npy")
        assert obs.shape==(len(log)//n,n,29) and np.isfinite(obs).all()
        assert load.shape==(100*len(obs),n,4)
        assert np.allclose(log.reward,log[list(CFG["reward"])].sum(axis=1),atol=1e-6)
        assert np.allclose(log.action*log.nav,log.v)
        x=obs.reshape(-1,29)
        np.testing.assert_allclose(x[:,0]*.20,log.ref,atol=1e-6)
        np.testing.assert_allclose(x[:,1]*.30,log.nav,atol=1e-6)
        np.testing.assert_allclose(x[n:,4],log.action.to_numpy()[:-n],atol=1e-6)
        for i in range(n):
            q=contact(load[:,i])
            contacts.append(dict(stage=mode,env=i,**q,passed=q["contact_min_fraction"]>=.95 and
                q["max_no_contact_s"]<=.002 and q["both_axles_supported_fraction"]==1))
        for j in range(4):
            cmd,enc,age,recv,valid,fresh=x[:,5+j*6:11+j*6].T
            np.testing.assert_allclose(cmd[n:]*8,log.sent.to_numpy()[:-n],atol=1e-6)
            assert ((age>=recv)&(recv>=0)&(age<=1)&(valid>=fresh)).all()
        table=log.groupby(["demand","ground","k","t"],as_index=False).mean(numeric_only=True)
        table.to_csv(out/(mode+"_curves.csv"),index=False)
        if mode=="play":
            replay_comparison(out,log,contacts[-n:])
            reward_audit(out)
            # Same policy inputs as the recorded actor. Compare freshness groups within each task.
            moving = log[log.ref>0].copy()
            moving["fresh_count"] = x[log.ref.to_numpy()>0,10::6].sum(axis=1)
            moving.groupby(["demand","ground","fresh_count"]).action.agg(
                ["count","mean","std","min","max"]).to_csv(out/"replay_freshness.csv")
        else:
            roll=CFG["ppo"]["rollouts"]
            log["zero"] = log.action==0
            log["full"] = log.action==1
            by_update=log.groupby(log.k//roll+1)
            stats=by_update[["zero","full","action","reward",*CFG["reward"]]].mean()
            stats["action_std"]=by_update.action.std()
            stats.join(pd.read_csv(path/"updates.csv").set_index("update")).to_csv(out/"learning.csv")
    pd.DataFrame(contacts).to_csv(out/"learner_contact.csv",index=False)
    save(out/"throughput.json", {str(size):size/train["samples_per_second"]/60 for size in (100000,1000000)})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("stage",choices=["summarize","benchmark","learner"])
    args=parser.parse_args()
    dict(summarize=summarize,benchmark=benchmark,learner=learner)[args.stage](args.root)
