"""Keep compact decision evidence in the repository and immutable raw hashes on the experiment disk."""
import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd

from run_cobra_coordination import REPO, SCRIPTS, STAGES, BASE, sha, read, save
from analyze_cobra_coordination import table, vec, WHEELS


def independent_recheck(root, df):
    """Read physical chunks directly. No derived traces, geometry or event helpers."""
    rows=[]
    for stage,batch in df.groupby("stage"):
        raw=[np.load(p,mmap_mode="r") for p in sorted((root/stage).glob("raw_*.npy"))]
        for r in batch.itertuples():
            x=np.concatenate([c[:,r.slot,:23] for c in raw])[:r.controls*100]
            horizon=150000
            hit=None
            lost=False
            for i in np.flatnonzero((x[:,3:7].min(1)>=2.3)|(np.abs(x[:,1])>=1.8)|
                                    (x[:,3:7].min(1)<=-2.8)|(x[:,3:7].max(1)>=7.8)):
                if i>=horizon:
                    break
                if abs(x[i,1])>=1.8 or x[i,3:7].min()<=-2.8 or x[i,3:7].max()>=7.8:
                    horizon=int(i)
                    lost=True
                    break
                if hit is None:
                    hit=int(i)+1
                    horizon=min(150000,max(60000,hit+4000))
            assert r.n==horizon and lost==r.route_lost, r.id
            x=x[:horizon]
            along=(x[:,0].astype(float)+.08*x[:,2].astype(float))/np.hypot(1,.08)
            ok=0
            post=None
            if hit is not None:
                for end in range(((hit+99)//100+1)*100,horizon+1,100):
                    speed=(along[end-1]-along[end-101])*20
                    ok=ok+1 if abs(speed-.20)<=.01+1e-12 else 0
                    if ok==20:
                        post=end/2000
                        break
            deficit=None
            if horizon>=60000:
                dx=np.diff(along[7999:60000:100])
                deficit=np.maximum(0,np.where(np.arange(80,600)<149,.005,.010)-dx).sum()
            contact=x[:,19:23]>.01
            both=int((contact[:,:2].any(1)&contact[:,2:].any(1)).sum())
            vals=[np.nan if hit is None else hit/2000,np.nan if post is None else post,
                  np.nan if deficit is None else deficit,both/horizon]
            np.testing.assert_allclose(vals,[r.exit_s,r.post_exit_confirm_s,r.deficit30_m,
                                       r.both_axles_supported_fraction],rtol=0,atol=1e-9,equal_nan=True)
            rows.append(dict(id=r.id,n=horizon,exit_s=vals[0],post_exit_confirm_s=post,
                             deficit30_m=deficit,support_steps=both,route_lost=lost))
    return rows


def action_audit(root,df):
    import torch
    import gymnasium as gym
    from cobra_flex.coordination import frame
    from cobra_flex.coordination_ppo import Wheels, HISTORY, WIDTH
    torch.set_num_threads(2)
    rows=[]
    for model in ("H4","H2","S4"):
        src=root/("train_"+model)
        done=read(src/"done.json")
        path=src/("agent_%s.pt"%done["updates"])
        policy=Wheels(gym.spaces.Box(-np.inf,np.inf,(HISTORY*WIDTH,),dtype=np.float32),
                      gym.spaces.Box(0,1,(2 if model=="H2" else 4,),dtype=np.float32),
                      "cpu",single=model=="S4")
        policy.load_state_dict(torch.load(path,map_location="cpu",weights_only=False)["policy"])
        policy.eval()
        for _,row in df[df.method.str.startswith(model+"-")].iterrows():
            log=pd.read_csv(root/"analysis"/row.stage/(row.id+".csv"))
            r=log.to_dict("records")
            frames=np.stack([frame(x["t"],x["ref"],x["nav"],[x[w+"_previous"] for w in WHEELS],
                                     [x["imu_ax"],x["imu_yaw"]],x) for x in r])
            padded=np.pad(frames,((HISTORY-1,0),(0,0)))
            window=np.stack([padded[k:k+HISTORY] for k in range(len(log))])
            with torch.no_grad():
                mu=policy.location(torch.tensor(window).flatten(1)).clip(0,1).numpy()
            if model=="H2":
                mu=np.repeat(mu,2,axis=1)
            err=abs(mu-vec(log,"candidate"))
            assert err.max()<2e-5,(row.id,err.max())
            rows.append(dict(id=row.id,ticks=len(err),worst_abs_error=err.max(),weights=sha(path)))
    return rows


def baseline(root,df):
    from analyze_cobra_critical import raw_data
    old=Path(read(root/"audit.json")["previous"])
    rows=[]
    for medium in ["D","O070","O080","O075"]:
        a=df[df.id==medium+"-B1"].iloc[0]
        src=old/("dry" if medium=="D" else medium)
        i=read(src/"done.json")["names"].index(a.id)
        x=np.load(root/"analysis"/a.stage/(a.id+".npy"))
        y=raw_data(src)[:len(x),i]
        rows.append(dict(id=a.id,n=len(x),max_abs=float(np.max(abs(x-y))),same=np.array_equal(x,y)))
    return rows


def compare_swap(root,df):
    if not read(root/"swap_decision.json")["winner"]:
        return []
    out=root/"analysis"
    rows=[]
    for _,r in pd.read_csv(out/"swap/conditions.csv").iterrows():
        src=df[df.id==r.id]
        if not len(src):
            rows.append(dict(id=r.id,same=None,outcome=r.outcome))
            continue
        a=src.iloc[0]
        arr=lambda s:np.load(out/s/(r.id+".npy"))
        x,y=arr(a.stage),arr("swap")
        rows.append(dict(id=r.id,same=np.array_equal(x,y),outcome=r.outcome,
                         old=a.outcome,contact_ok=r.contact_ok,old_slot=a.slot,new_slot=r.slot))
    return rows


def attribution(df,pairs):
    """Keep passage, full recovery and pre-entry effectiveness distinct."""
    main=df.loc[df.medium=="O070"].set_index("method")
    contrasts=pairs[~pairs.cross].set_index(["control","case"])
    table_rows=[]
    for model in ("F","T","H4"):
        for d in ("1","2","4"):
            early=model+"-E"+d
            late=model+"-L"+d
            er=main.loc[early]
            lr=main.loc[late] if late in main.index else None
            contrast=contrasts.loc[("O070-"+late,"O070-"+early)] if lr is not None else None
            timed=bool(contrast is not None and contrast.effective and er.phase=="between")
            table_rows.append(dict(model=model,dimensions=d,early=early,early_result=er.outcome,
                late=late if lr is not None else None,late_result=lr.outcome if lr is not None else None,
                early_lead_s=er.lead_rear_s,late_lead_s=lr.lead_rear_s if lr is not None else None,
                direct_action_effect=contrast.effective if contrast is not None else None,
                between_first_wheels=er.phase=="between",
                rescue_observed=bool(timed and er.all_exited and lr.outcome=="no_exit") if lr is not None else None,
                qualified=contrast.qualified if contrast is not None else None))
    return table_rows


def finalize(root):
    out=root/"analysis"
    dest=BASE.parent/root.name
    dest.mkdir(exist_ok=True)
    df=pd.read_csv(out/"conditions.csv")
    pairs=pd.read_csv(out/"contrasts.csv")
    valid=pairs[~pairs.cross & pairs.qualified]
    assert len(df)==72 and df.id.is_unique
    assert len(df[df.medium=="O070"])==26
    assert (df.n>0).all() and (df.loc[df.outcome=="no_exit","n"]==150000).all()
    assert not (df.sent_zero_s<0).any()
    table(independent_recheck(root,df),out/"independent_recheck.csv")
    rows=action_audit(root,df)
    assert len(rows)==36
    table(rows,out/"actor_reconstruction.csv")
    table(baseline(root,df),out/"b1_regression.csv")
    timing=attribution(df,pairs)
    table(timing,out/"timing.csv")
    swap=compare_swap(root,df)
    if swap:
        table(swap,out/"swap_comparison.csv")
        for name in ("conditions","tiles","contacts","geometry"):
            shutil.copyfile(out/"swap"/(name+".csv"),dest/("swap_"+name+".csv"))
    audit=read(root/"audit.json")
    assert sha(root/"preregistration.json")==audit["preregistration"]
    index=[]
    snapshots=root/"analysis_source"
    snapshots.mkdir(exist_ok=True)
    for f in [*SCRIPTS.glob("*cobra_coordination*.py"),SCRIPTS/"test_coordination_review.py"]:
        shutil.copy2(f,snapshots/f.name)
    save(dest/"analysis_hashes.json",{f.name:sha(f) for f in snapshots.iterdir()})
    for stage in STAGES:
        path=root/stage
        if not path.exists():
            continue
        launch,stop=read(path/"launch.json"),read(path/"exit.json")
        index.append(dict(stage=stage,cmd=launch["cmd"],start=launch["at"],end=stop["at"],
                          elapsed_s=stop["end"]-launch["start"],code=stop["code"],source=str(path)))
        assert stop["code"]==0
        for f in ["done.json","runtime.json","initial.json","updates.csv","launch.json","exit.json",
                  "H4_reload.json","H2_reload.json","S4_reload.json","filters.json"]:
            if (path/f).exists():
                shutil.copy2(path/f,dest/(stage+"_"+f))
    elapsed=read(root/index[-1]["stage"]/"exit.json")["end"]-read(root/"start.json")["time"]
    save(dest/"index.json",index)
    for name in ["audit.json","preregistration.json","start.json","tests.txt","review_tests.txt","budget.json","regression.csv","swap_decision.json"]:
        shutil.copy2(root/name,dest/name)
    for note in (root/"review_final.txt",out/"first_guard_analysis_error.txt",out/"recalculation.sha256"):
        if note.exists():
            shutil.copy2(note,dest/note.name)
    for path in out.glob("*.csv"):
        if path.stem=="gaps":
            pd.read_csv(path).to_csv(dest/"gaps.csv.gz",index=False,compression={"method":"gzip","mtime":0})
        else:
            shutil.copy2(path,dest/path.name)
    shutil.copytree(root/"figures",dest/"figures",dirs_exist_ok=True)
    original=read(root/"swap_decision.json")
    main=df.loc[df.medium=="O070"].set_index("method")
    summary=dict(branches=len(df),reused=0,starts=len(index),evaluation_slots=int(len(df)+len(swap)),
                 training_slots_per_process=32,training_processes=3,interruptions=0,
                 registered_exits=main[main.all_exited].index.tolist(),
                 weekly_decision="stop_expansion_no_rescue" if not main.all_exited.any() else "review_evidence",
                 evidence="development_only" if not main.loc["B1","qualified"] else "audit_each_contrast",
                 independent_recheck=len(df),
                 o070_recovered=main[main.outcome=="success"].index.tolist(),
                 o070_status=main.outcome.to_dict(),timing_rescues=[r["early"] for r in timing if r["rescue_observed"]],
                 history_comparison={m:main.loc[m].outcome for m in ("H4-N","S4-N","H2-N","H4-N1","H4-N2","H4-NS")},
                 matched_b1_eligible=bool(main.loc["B1","qualified"]),
                 swap=swap,elapsed_s=elapsed,within_budget=elapsed<=7200,unseen=0,
                 exits=int(df.all_exited.sum()),success=int((df.outcome=="success").sum()),
                 contact=int(df.contact_ok.sum()),qualified=int(df.qualified.sum()),
                 outcomes=df.groupby(["medium","outcome"]).size().unstack(fill_value=0).to_dict(),
                 prefix_failures=int((~pairs.prefix_ok).sum()),effective_contrasts=int(pairs.loc[~pairs.cross,"effective"].sum()),
                 qualified_contrasts=len(valid),actor_recomputed=len(rows),o070=original,
                 o070_qualified=int(valid.case.str.startswith("O070-").sum()),
                 common_budget=read(root/"budget.json")["updates"],physical_steps=int(df.n.sum()))
    save(dest/"decision.json",summary)
    raw={str(f.relative_to(root)):sha(f) for f in root.rglob("*") if f.is_file() and f.name!="raw_hashes.json"}
    save(root/"raw_hashes.json",raw)
    save(dest/"raw_index.json",dict(path=str(root/"raw_hashes.json"),sha256=sha(root/"raw_hashes.json"),
        files=len(raw),weights={k:v for k,v in raw.items() if k.endswith(".pt")}))
    manifest={str(f.relative_to(dest)):sha(f) for f in dest.rglob("*") if f.is_file() and f.name!="manifest.json"}
    save(dest/"manifest.json",manifest)
    names=set(subprocess.check_output(["git","ls-files","--cached","--others","--exclude-standard",
                                       "--",str(dest.relative_to(REPO))],cwd=REPO,text=True).splitlines())
    assert all(str(p.relative_to(REPO)) in names for p in dest.rglob("*") if p.is_file())
    print(read(dest/"decision.json"))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    finalize(cli.parse_args().root)
