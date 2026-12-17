"""Secondary audit of 4F-1. Recompute acceptance from recorded physical chunks, not plotted series."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from run_cobra_risk import read, sha, PREV
from analyze_cobra_risk import table, WHEELS, TANGENT, DT, arrays, runs, contact, save, wheel_check
from cobra_flex.risk_stop import WIDTH, TRAIN, MEDIA, sensors, matrix
from cobra_flex.patrol import Receiver, command


def same(actual,expected):
    if actual is None:
        assert pd.isna(expected),expected
    else:
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=1.e-8)


def independent(root,stage):
    src=root/stage
    out=root/"analysis"/stage
    cases=pd.read_csv(root/'analysis/conditions.csv')
    cases=cases[cases.stage==stage]
    initial=read(src/"initial.json")
    audit=[]
    for r in cases.itertuples():
        log=pd.read_csv(src/(r.id+".csv"))
        n=len(log)*100
        x=arrays(src,"raw",r.slot,n)
        yaw=arrays(src,"yaw",r.slot,n)
        denom=np.hypot(1.,.08)
        s=(x[:,0].astype(float)+.08*x[:,2].astype(float))/denom
        p=np.r_[initial["origin"][r.slot],s]
        edge=np.flatnonzero((np.abs(x[:,1])>=1.80)|(x[:,3:7].max(1)>=7.8)|(x[:,3:7].min(1)<=-2.8))
        cutoff=edge[0] if len(edge) else len(x)
        rear=np.flatnonzero(x[:cutoff,5:7].max(1)>=.30)
        passed=np.flatnonzero(x[:cutoff,3:7].min(1)>=2.30)
        exit_s=(passed[0]+1)/2000 if len(passed) else None
        h=150000 if exit_s is None else min(150000,max(60000,passed[0]+4001))
        request=(log.decision.to_numpy(bool)&(np.arange(len(log))>=60))
        sent=np.flatnonzero(log.applied.values)
        assert request.sum()==r.requests
        assert bool(request.any() and r.medium in ("D","O080"))==bool(r.false_request)
        clock=np.arange(len(log))
        wire=(log[["M1","M2","M3","M4"]].values==0).all(1) & (clock>=60)
        np.testing.assert_array_equal(wire,log.applied)
        same(float(np.flatnonzero(request)[0])*.05 if request.any() else None,r.first_request_s)
        same(sent[0]/20 if len(sent) else None,r.send_s)
        if len(sent) and r.medium=="O070":
            trial=pd.notna(r.network) or r.method.startswith("L")
            between=(x[:100*sent[0],3:5]>=.30).any() and not (x[:100*sent[0],5:7]>=.30).any()
            h=max(18900,sent[0]*100+(60000 if trial and between else 12000))
        n=min(cutoff,h)
        assert n==r.n
        same((rear[0]+1)*DT if len(rear) and rear[0]<n else None,r.rear_center_s)
        same(exit_s,r.exit_s)
        clearance_mm=(.30-x[:n,5:7].astype(float).max())*1000
        same(clearance_mm,r.full_dmin_mm)
        v=np.diff(p[:n+1:100])*20
        start=0
        newnear=False
        for speed in v[80:]:
            start=start+1 if abs(speed)<=.01 else 0
            newnear |= start>=10
        assert newnear==r.near_stop
        if n>=60000:
            same(np.maximum(0.,np.r_[np.full(69,.1),np.full(451,.2)]-v[80:600]).sum()/20,r.deficit30_m)
        first=broken=None
        if len(sent):
            a=sent[0]*100
            last=min(n,max(a+12000,18900)) if r.medium=="O070" else n
            along=(x[:,7].astype(float)+.08*x[:,9].astype(float))/denom
            good=(np.sqrt(along**2+x[:,8].astype(float)**2)<=.01)&(np.abs(yaw)<=.05)
            for j in range(11,15):
                good &= abs(x[:,j])<=.20
            count=0
            for k in range(a,last):
                if good[k]:
                    count+=1
                    if count==1001 and first is None:
                        first=(k+1)*DT
                else:
                    count=0
                    if first is not None:
                        broken=(k+1)*DT
                        break
            same(first,r.confirm_s)
            same(broken,r.hold_exit_s)
            same((.30-x[:last,5:7].astype(float).max())*1000,r.dmin_mm)
        support=x[:n,19:23]>.01
        supported=(support[:,:2].any(1)&support[:,2:].any(1)).sum()
        same(supported/n,r.both_axles_supported_fraction)
        audit.append(dict(id=r.id,n=n,requests=int(request.sum()),rear=r.rear_center_s,dmin_mm=clearance_mm,
                          first_confirm_s=first,first_hold_exit_s=broken,near_stop=newnear,supported=int(supported)))
    table(audit,out/"recheck.csv")

    print(stage,len(audit),"raw rechecks passed")

import torch
from run_cobra_night import stage as where,finished,write,digest,PLAN
from analyze_cobra_night import evaluate_main,features
from analyze_cobra_risk import reconstruct,onset
from cobra_flex.night_score import windows
from cobra_flex.night_ppo import reload_model,coverage
from cobra_flex.night import routes,median_alert,MODELS
from score_cobra_night import replay_one


@torch.no_grad()
def infer(model,x):
    parts=[model(u) for u in x.split(128)]
    return [torch.cat(v).numpy() for v in zip(*parts)]


def shadow(root,out,df):
    tests=[]
    matches=[]
    policies={s[6:]:reload_model(where(root,s),where(root,"risk"),"cpu") for s in
              read(root/"state.json")["stages"] if s.startswith("train_")}
    base={}
    limit=finished(root,"history")["threshold"]
    for r in df.itertuples():
        if r.method not in ("B1","B0"):
            continue
        d=pd.read_csv(out/r.stage/(r.id+".csv"))
        f=reconstruct(d)
        x=windows(f)
        u=features(d)
        u["M10"]=u.m10>limit+1e-10
        u["t"]=d.t
        for k,model in policies.items():
            if r.medium=="O075" and k not in ("HP","H","S"):
                continue
            u[k],u[k+"_risk"]=infer(model,x)
            blank=x.clone()
            blank[:,:-1]=0
            u[k+"_masked"]=infer(model,blank)[0]
            if k=="S":
                np.testing.assert_array_equal(u[k],u[k+"_masked"])
        base[r.id]=(f,u)
        table(u,out/("shadow_"+r.id+".csv"))
        if r.medium=="O075":
            table(replay_one(r.id,d,r,where(root,"risk"),limit,out),out/"stress_events.csv")
    d=pd.read_csv(out/"start/O070-B1.csv")
    f=windows(reconstruct(d))
    for i in [0,39,60,115,121,149,200,len(d)-1]:
        other=d.copy()
        for name in d:
            if name=="t" or name.endswith(("_receive_time_s","_sample_time_s")):
                other[name]+=20.
            elif name not in ("imu_ax","imu_yaw") and not name.endswith(("_encoder_rad_s","_age_s","_feedback_valid","_fresh")):
                other[name]=-100
        for name in ("slot","truth","material","step","future","boundary"):
            other[name]=999
        other.loc[i+1:,["imu_ax","imu_yaw"]]=1000
        if i>=40:
            other.loc[:i-40,["imu_ax","imu_yaw"]]=-100
        y=windows(reconstruct(other))
        torch.testing.assert_close(f[i],y[i],rtol=0,atol=0)
        for k,model in policies.items():
            b=f[i:i+1].repeat(2,1,1)
            q,risk=infer(model,b)
            b[0]=y[i]
            b[1,:,:22]=-123
            b[1,:,22]=1
            q2,r2=infer(model,b)
            assert q2[0]==q[0] and risk[0]==r2[0]
            tests.append(dict(name=k,end=i,p=q[0],changed=q2[0],score=risk[0]))
    for r in df.itertuples():
        if r.method in ("B1","B0") or r.method.startswith("L"):
            continue
        d=pd.read_csv(out/r.stage/(r.id+".csv"))
        f=reconstruct(d)
        prev,scores=base[r.control]
        n=min(len(prev),len(f),r.prefix_ticks+1)
        np.testing.assert_allclose(f[:n],prev[:n],atol=1.e-7,rtol=0)
        if pd.notna(r.network):
            p,score=infer(policies[r.network],windows(f))
            np.testing.assert_allclose(p,d.prob,rtol=0,atol=2.e-5)
            if r.network not in ("H","S"):
                np.testing.assert_allclose(score,d.risk,rtol=0,atol=2.e-5)
            np.testing.assert_array_equal(p>.5,d.decision)
            field=r.network
            err=float(abs(d.prob-p).max())
        else:
            field="M10" if r.method=="M10d" else r.method
            p=d.decision.values
            err=0.
        np.testing.assert_allclose(p[:n],scores[field].values[:n],atol=2.e-5,rtol=0)
        matches.append(dict(id=r.id,prefix_frames=n,checked=len(f),max_replay_error=err))
    table(matches,out/"score_audit.csv")
    table(tests,out/"invariance.csv")


def train_check(root,out,s):
    path=where(root,s)
    done=finished(root,s)
    n=done["updates"]
    update=pd.read_csv(path/"updates.csv")
    assert n==len(update)
    records=[]
    for u in range(1,n+1):
        df=pd.read_csv(path/f"steps_{u:02}.csv")
        p=np.load(path/f"physics_{u:02}.npy",mmap_mode="r")
        f=np.load(path/f"frames_{u:02}.npy",mmap_mode="r")
        assert len(df)==4096 and p.shape==(12800,32,44) and f.shape==(128,32,23)
        assert np.isfinite(f).all() and np.isfinite(p).all()
        assert df.valid.sum()==update.valid.iat[u-1]
        assert (df.valid==((df.tick>60)&(df.ref>0))).all()
        mask=df.valid==1
        np.testing.assert_allclose(p[:,:,5:7].reshape(128,100,32,2).astype(float).max((1,3)).ravel(),
                                     .30-df.margin,atol=1.e-7)
        lp=np.where(df.decision==1,np.log(df.p_behavior),np.log1p(-df.p_behavior))
        np.testing.assert_allclose(np.exp(lp),np.exp(df.logp),atol=1.e-6)
        assert (df.loc[mask&df.applied.eq(1),"sent"]==0).all()
        records.append(df)
    d=pd.concat(records,ignore_index=True)
    from reset_cobra_night import scan
    table(scan(path,d),out/(s+"_reset.csv"))
    assert len(d)==n*4096 and d.valid.sum()==done["valid"]
    active=d.valid==1
    for now,prior in [("applied","decision"),("queued_logp","logp"),("queued_offset","offset")]:
        np.testing.assert_array_equal(d.loc[active,now],d[prior].shift(32)[active])
    assert (d.loc[active,"queued_version"]==((d.loc[active,"step"]-1)//128)).all()
    assert (d.loc[(d.explore==0)|(d.step>=47*128),"offset"]==0).all()
    assert (d.groupby(["episode","slot"]).r_process.sum()<=3.0000001).all()
    audit=coverage(d)
    pd.testing.assert_frame_equal(audit.reset_index(drop=True),pd.read_csv(path/f"coverage_{n:02}.csv"),
                                  check_dtype=False)
    table(audit,out/(s+"_episodes.csv"))
    group=d[active].groupby(["material","explore","applied"]).agg(
          valid=("step","count"),mean_adv=("adv","mean"),mean_p=("p","mean"),mean_reward=("reward","mean"),
          confirmation=("confirmation","sum"),held=("holding","sum"),hold_exit=("hold_break","sum"))
    table(group.reset_index(),out/(s+"_advantages.csv"))
    # Align diagnostic fields to the decision actually executed (not the action just queued).
    vv=d.loc[active].copy()
    vv["behavior"]=d.p_behavior.shift(32)[active]
    vv["raw_prob"]=d.p.shift(32)[active]
    vv["score"]=d.risk.shift(32)[active]
    vv["logit_sensitivity"]=abs(vv.applied-vv.behavior)
    vv["phase"]=np.select([vv.rear,~vv.previous_window,vv.eligible],
                          ["rear","pre","eligible"],default="mixed_other")
    vv["schedule"]=np.select([vv.queued_version<24,vv.queued_version<48],["full","anneal"],default="off")
    by=vv.groupby(["material","schedule","explore","phase","applied"])
    table(by.agg(n=("tick","size"),raw_p=("raw_prob","mean"),p_sample=("behavior","mean"),
          mean_abs_dlogp=("logit_sensitivity","mean"),risk=("score","mean"),adv=("adv","mean"),
          reward=("reward","mean"),confirm=("confirmation","sum"),hold=("holding","sum")).reset_index(),
          out/(s+"_credit.csv"))
    episodes=[]
    for (slot,episode),b in d[d.material.eq("O070")].groupby(["slot","episode"]):
        first=b.loc[b.first_zero==1]
        if first.empty:
            continue
        start=first.iloc[0]
        continued=b[(b.step>=start.step)&b.eligible]
        release=b.loc[(b.step>start.step)&(b.applied==0)]
        episodes.append(dict(slot=slot,episode=episode,tick=int(start.tick),step=int(start.step),
                eligible=bool(start.eligible),eligible_ticks=len(continued),
                later_attempts=int(((b.applied.diff()==1)&(b.step>start.step)&b.window).sum()),
                confirmation=bool(b.confirmation.any()),breaks=int(b.hold_break.sum()),
                reward_confirm=b.r_confirm.sum(),reward_hold=b.r_hold.sum(),
                delay_release_s=(release.step.iloc[0]-start.step)*.05 if len(release) else None,
                best_eligible_ms=(continued.dwell_peak.max()-1)*.5 if len(continued) and continued.dwell_peak.max()>0 else None))
    table(episodes,out/(s+"_attempts.csv"))
    o=audit[audit.material=="O070"]
    normal=audit[audit.material!="O070"]
    assert not d.loc[d.material!="O070",["r_confirm","r_hold","r_break","r_process"]].to_numpy().any()
    assert (d.r_confirm>0).sum()==o.first_confirm.sum() and (d.r_hold>0).sum()==o.holds.sum()
    return dict(model=s,updates=n,valid=int(active.sum()),nominal=len(d),
       longest_all=int(audit.longest.max()),physical_confirm_all=int(audit.first_confirm.sum()),
       normal_confirmations=int(normal.first_confirm.sum()),normal_holds=int(normal.holds.sum()),
       longest=int(o.longest.max()),confirmations=int(o.first_confirm.sum()),holds=int(o.holds.sum()),
       breaks=int(o.exits.sum()),coverage=int(o.clear40.sum()),
       reward_confirm=d.r_confirm.sum(),reward_hold=d.r_hold.sum(),reward_process=d.r_process.sum(),
       seconds=done["seconds"],sha256=done["sha256"])


def audit(root,out):
    torch.set_num_threads(2)
    evaluate_main(root,out)
    df=pd.read_csv(out/"analysis/conditions.csv")
    rechecks=[]
    for s in df.stage.unique():
        independent(out,s)
        rechecks.append(pd.read_csv(out/"analysis"/s/"recheck.csv"))
    table(pd.concat(rechecks),out/"recheck.csv")
    shadow(root,out,df)
    checked=[]
    for s,rec in read(root/"state.json")["stages"].items():
        path=where(root,s)
        assert digest(path/"hashes.json")==rec["seal"] and not (path/"failure.txt").exists()
        for p,h in read(path/"hashes.json").items():
            assert digest(path/p)==h,(s,p)
        if s.startswith("train_"):
            checked.append(train_check(root,out,s))
    table(checked,out/"training.csv")
    info=read(out/"done.json")
    info.update(audited=True,blind_tests=0,physical_rows=len(df),training_cases=len(checked))
    write(out/"done.json",info)


if __name__=="__main__":
    import sys
    root,s,out=sys.argv[1:]
    audit(Path(root),Path(out))
