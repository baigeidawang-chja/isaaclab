"""Post hoc diagnostics. Neither timed runs nor credit summaries enter learning."""
from pathlib import Path
import sys
import shlex
import numpy as np
import pandas as pd
from run_cobra_night import stage, finished, read, write, digest, simulator


def diagnose(root, dest):
    dest.mkdir(exist_ok=False)
    meta=read(root/"state.json")
    prior=Path(meta["revision"]["prior"])
    audit=stage(root,"audit")
    assert finished(root,"audit")["audited"]
    # Across revisions, count each real launched process once; report invalid trials too.
    rows=[]
    for parent in (prior,root):
        for launch in sorted(parent.glob("*/launch.json")):
            path=launch.parent
            info=read(launch)
            if not simulator(info["stage"]):
                continue
            exit_info=read(path/"exit.json") if (path/"exit.json").exists() else {}
            tag="corrected" if parent==root else "quarantine"
            if info["stage"] in meta["revision"]["reused"]:
                tag="shared"
            if path.name in read(parent/"state.json")["failed"]:
                tag="rejected"
            rows.append(dict(start=info["started"],pid=info["pid"],stage=info["stage"],root=parent.name,
                folder=path.name,status=tag,code=exit_info.get("exit"),elapsed=exit_info.get("seconds"),
                physics_end=exit_info.get("end"),log_sha256=digest(path/"console.txt"),
                command=shlex.join(info["cmd"])))
    pd.DataFrame(rows).sort_values("start").to_csv(dest/"starts.csv",index=False,na_rep="NA")
    # A2 overlaps only if the randomly discovered real episode used the same packet.
    hp=stage(root,"train_HP")
    event=pd.read_csv(audit/"train_HP_attempts.csv")
    timed=[]
    for row in event[event.confirmation].itertuples():
        key=f"O070-L{row.tick}"
        baseline=stage(root,"check")/"analysis"/"start"/(key+".npy")
        if not baseline.exists():
            continue
        t=row.step-row.tick
        end=row.step+int(row.eligible_ticks)
        x=np.concatenate([np.load(hp/f"physics_{j+1:02}.npy",mmap_mode="r")[
              max(0,t-j*128)*100:(end-j*128)*100,row.slot,:43]
              for j in range(t//128,(end-1)//128+1)])
        y=np.load(baseline,mmap_mode="r")[:len(x)]
        timed.append(dict(id=key,slot=row.slot,episode=row.episode,tick=row.tick,
             through_s=(end-t)*.05,rows=len(x),channels=43,max_abs=float(np.max(abs(x-y))),
             exact=bool(np.array_equal(x,y)),training_exits=row.breaks))
    write(dest/"trajectory_overlap.json",timed)
    # At the sampling logit, d log q / d logit = a-q. These are local terms, not parameter gradients.
    groups=[]
    eligibility=[]
    for model in pd.read_csv(audit/"training.csv").model:
        sets=[]
        for csv in sorted(stage(root,model).glob("steps_*.csv")):
            d=pd.read_csv(csv)
            mask=d.valid.eq(1)
            d.loc[mask,"norm_adv"]=(d.loc[mask,"adv"]-d.loc[mask,"adv"].mean())/(d.loc[mask,"adv"].std()+1e-8)
            sets.append(d)
        allrows=pd.concat(sets,ignore_index=True)
        first=allrows.loc[allrows.material.eq("O070") & allrows.first_zero.eq(1)].copy()
        first["model"]=model
        first["decision_s"]=(first.tick-1)*.05
        first["send_s"]=first.tick*.05
        first["classification"]=np.select(
            [first.eligible,first.window & first.previous_window & first.rear,first.rear],
            ["eligible_start","rear_crosses_in_packet","already_rear"],default="premature")
        eligibility.append(first[["model","slot","episode","step","decision_s","send_s",
                                  "previous_window","window","rear","margin","classification"]])
        q=allrows.p_behavior.shift(32)
        a=allrows[(allrows.valid==1)&(allrows.material=="O070")].copy()
        a["slope"]=a.norm_adv*(a.applied-q[a.index])
        a["stage"]=np.select([a.queued_version<24,a.queued_version<48],["full","anneal"],default="none")
        a["phase"]=np.select([a.rear,~a.previous_window,a.eligible],["rear","pre","eligible"],default="mixed_other")
        summary=a.groupby(["stage","phase","explore","applied"]).agg(
            n=("step","size"),mean_slope=("slope","mean"),sum_slope=("slope","sum"),
            first_zero=("first_zero","sum"),confirm=("confirmation","sum"),hold=("holding","sum"),
            bonus=("r_confirm","sum")).reset_index()
        summary.insert(0,"model",model)
        groups.append(summary)
    pd.concat(groups).to_csv(dest/"sensitivity.csv",index=False)
    pd.concat(eligibility).to_csv(dest/"first_zero.csv",index=False)
    checks=[]
    for a in sorted(audit.glob("train_*_reset.csv")):
        d=pd.read_csv(a)
        z=d.loc[~d.cold]
        checks.append(dict(model=a.stem[:-6],cold=len(d)-len(z),resets=len(z),
            max_delta_h_mm=z.initial_dh_mm.abs().max(),max_delta_s_mm=z.last_ds_mm.abs().max(),
            max_delta_heading_rad=z.last_heading_diff_rad.abs().max(),
            max_delta_w_rad_s=z.last_w_diff_rad_s.abs().max(),max_delta_tau_Nm=z.last_tau_diff_Nm.abs().max(),
            max_delta_pi=z.last_pi_diff.abs().max(),max_delta_ax=z.imu_ax_diff_m_s2.abs().max(),
            no_zero_before6_O070_front_s=sorted(z.no_brake_O070_front_before_6s.dropna().unique())))
    write(dest/"reset_summary.json",checks)
    write(dest/"hashes.json",{p.name:digest(p) for p in dest.iterdir() if p.is_file()})
    print(pd.DataFrame(rows).status.value_counts(),timed,checks)


if __name__=="__main__":
    diagnose(Path(sys.argv[1]),Path(sys.argv[2]))
