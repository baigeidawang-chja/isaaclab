"""Secondary audit of 4F-0. Recompute acceptance from recorded physical chunks, not plotted series."""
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


def compare_encoding_retry(root):
    before=root/"failed_reference"
    if not before.exists():
        return
    target=root/"reference"
    assert "UnicodeEncodeError" in (before/"failure.txt").read_text()
    blobs=list(before.glob("*.npy"))
    assert len(blobs)>90
    for b in blobs:
        assert sha(b)==sha(target/b.name),b.name
    rows=0
    for p in before.glob("*.csv"):
        d=pd.read_csv(p)
        e=pd.read_csv(target/p.name)
        pd.testing.assert_frame_equal(d.drop(columns="inference_ms"),e.drop(columns="inference_ms"),check_exact=True)
        rows+=len(d)
    save(root/"analysis/encoding_retry.json",dict(identical_physics_blocks=len(blobs),
        identical_control_rows_excluding_cost=rows,preexisting_log_failure=str(before/"failure.txt")))


def independent(root,stage):
    src=root/stage
    out=root/"analysis"/stage
    cases=pd.read_csv(out/"cases.csv")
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
        same(float(np.flatnonzero(request)[0])*.05 if request.any() else None,r.first_request_s)
        same(sent[0]/20 if len(sent) else None,r.send_s)
        if len(sent) and r.medium=="O070":
            trial=r.method in ("H","S","H-Z","H0")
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
    if stage=="reference":
        compare_encoding_retry(root)
    print(stage,len(audit),"raw rechecks passed")


def train_review(root,name):
    path=root/("train_"+name)
    rt=read(path/"runtime.json")
    assert rt["cases"]==[list(c) for c in matrix(path.name)]
    cfg=read(PREV/"base_main_runtime.json")
    for k in ("timing","clock","geometry","joint_ids","body_ids","actuator","iq_valid"):
        assert rt[k]==cfg[k]
    assert rt["source"]["usd_sha256"]==cfg["source"]["usd_sha256"]
    done=read(path/"done.json")
    assert done["sha256"]==sha(path/"agent_24.pt") and done["updates"]==24
    updates=pd.read_csv(path/"updates.csv")
    assert len(updates)==24 and np.isfinite(updates.values).all()
    frames=np.concatenate([np.load(path/f"frames_{k:02}.npy") for k in range(1,25)])
    settling=np.load(path/"settling.npy")
    assert settling.shape==(2000,32,43)
    steps=pd.concat([pd.read_csv(path/f"steps_{k:02}.csv") for k in range(1,25)],ignore_index=True)
    assert frames.shape==(3072,32,WIDTH) and len(steps)==98304
    valid=steps.valid.astype(bool)
    assert valid.sum()==updates.valid.sum() and (valid==(steps.tick>60)).all()
    assert not frames.reshape(-1,WIDTH)[steps.tick<0].any()
    np.testing.assert_array_equal(steps.applied[32:],steps.request.values[:-32]*steps.valid.values[32:])
    np.testing.assert_array_equal(steps.tick.values[32:],np.where((steps.term+steps.timeout).values[:-32],-20,steps.tick.values[:-32]+1))
    np.testing.assert_allclose(steps.filter(regex="^r_").values.sum(1),steps.reward,atol=1.e-7)
    assert not (steps.loc[~valid,"applied"]>0).any()
    assert not (steps.loc[steps.material!="O070","r_confirm"]>0).any()
    assert not (steps.loc[steps.material=="O070","r_exit"]>0).any()
    assert not steps.loc[steps.applied.astype(bool),"sent"].any()
    radius=rt["source"]["wheels"]["front_left"]["radius_m"]
    np.testing.assert_allclose(steps.sent,command(steps.velocity.values,radius),atol=1.e-7)
    sources=[np.load(path/f"physics_{k:02}.npy",mmap_mode="r") for k in range(1,25)]
    assert all(a.shape==(12800,32,44) for a in sources)
    events=[]
    for slot,d in steps.groupby("slot"):
        # Keep episode and settling boundaries explicit. Verify receiver from measured omega, not sent targets.
        x=np.concatenate([a[:,slot] for a in sources])
        assert np.isfinite(x).all()
        for number,seg in d[d.tick>=0].groupby((d.tick==0).cumsum()):
            lo,hi=seg.step.iloc[0],seg.step.iloc[-1]+1
            assert len(seg)==hi-lo and seg.tick.iloc[0]==0
            pre=x[lo*100-2000:lo*100,:43] if lo else settling[:,slot]
            assert len(pre)==2000
            hist=x[lo*100:hi*100,:43]
            targets=np.repeat(seg.sent.to_numpy()[:,None],4,axis=1)
            wheel_check(hist,pre,targets,rt["actuator"]["no_load_speed_rad_s"])
            seen=(hist[:,3:7].reshape(len(seg),100,2,2)>=.30).any((1,3))
            prior=np.vstack([np.zeros(2,bool),np.logical_or.accumulate(seen[:-1],axis=0)])
            np.testing.assert_array_equal(prior[:,0]&~prior[:,1],seg.window)
            np.testing.assert_array_equal(prior[:,1]|seen[:,1],seg.rear)
            np.testing.assert_array_equal(seg.attempt,seg.applied.astype(bool)&seg.window)
            ref=Receiver(rt["timing"])
            exact=0.
            for j in range(lo,hi):
                fr=frames[j,slot]
                rec=sensors([fr[0]*9.81,fr[1]],ref.row,(j-lo)*.05)
                exact=max(exact,float(abs(fr-rec).max()))
                step=x[j*100:(j+1)*100]
                ref.update(j-lo,step[:,11:15],step[:,35:39])
            assert exact<1.e-6
            loads=contact(hist[:,19:23])
            ok=(loads["contact_min_fraction"]>=.95 and loads["max_no_contact_s"]<=.002
                and loads["both_axles_supported_fraction"]==1)
            req=seg.request.to_numpy(bool)
            first=np.flatnonzero(req)
            forced=seg.applied.to_numpy(bool)
            send=np.flatnonzero(forced)
            window=seg.window.to_numpy(bool)
            actual=seg[seg.valid==1]
            # A sampled request pending at the end of a rollout/episode is not an executed action.
            active_samples=int((seg.applied*seg.valid).sum())
            events.append(dict(model=name,slot=slot,episode=number,material=seg.material.iloc[0],
                 complete=bool(seg.term.iloc[-1] or seg.timeout.iloc[-1]),ticks=len(seg),valid=seg.valid.sum(),
                 trunc=seg.timeout.sum(),edge=seg.edge_event.sum(),front_window=seg.window.any(),
                 in_window_request=bool((req & seg.window.values).any()),in_window_send=seg.attempt.any(),
                 first_request=first[0]/20 if len(first) else None,stopped=bool(seg.first_zero.sum()),
                 first_send=send[0]/20 if len(send) else None,executed=active_samples,
                 first_requested_in_window=bool(len(first) and window[first[0]]),
                 first_sent_in_window=bool(len(send) and window[send[0]]),
                 request_events=len(runs(req)),longest_applied_ticks=max((b-a for a,b in runs(forced)),default=0),
                 wait_alerts=int(seg.loc[seg.tick<60,"decision"].sum()),
                 front_window_ticks=int(window.sum()),training_reward=actual.reward.sum(),
                 clipped_end=bool(not(seg.term.iloc[-1] or seg.timeout.iloc[-1])),
                 max_run_ticks=max((b-a for a,b in runs(req)),default=0),
                 requests=int(req.sum()),mis_requests=int(req.sum()) if seg.material.iloc[0]!="O070" else 0,
                 brake_bonus=bool((seg.r_brake>0).any()),confirm_bonus=bool((seg.r_confirm>0).any()),
                 hold_ticks=(seg.r_hold>0).sum(),hold_breaks=seg.hold_break.sum(),exits=seg.exited.sum(),
                 contact_ok=ok,feedback_error=exact))
    result=pd.DataFrame(events)
    assert result.valid.sum()==valid.sum()
    table(result,root/"analysis"/("episodes_"+name+".csv"))
    summary=result.groupby("material").agg(episodes=("complete","sum"),valid=("valid","sum"),
        truncated=("trunc","sum"),edge=("edge","sum"),window=("front_window","sum"),
        attempts=("in_window_send","sum"),decisions=("in_window_request","sum"),first_stop=("stopped","sum"),
        longest=("max_run_ticks","max"),mis_requests=("mis_requests","sum"),brake=("brake_bonus","sum"),
        confirm=("confirm_bonus","sum"),hold_ticks=("hold_ticks","sum"),breaks=("hold_breaks","sum"),
        exits=("exits","sum"),request_events=("request_events","sum"),requests=("requests","sum"),
        reachable=("first_sent_in_window","sum"),executed=("executed","sum"),longest_applied=("longest_applied_ticks","max"),
        incomplete=("clipped_end","sum"),mask_wait=("wait_alerts","sum")).reset_index()
    reward_totals=steps[valid].groupby("material")[[k for k in steps if k.startswith("r_")]+["reward"]].sum()
    table(reward_totals.reset_index(),root/"analysis"/("reward_"+name+".csv"))
    summary.insert(0,"model",name)
    print(summary.to_string(index=False))
    table(summary,root/"analysis"/("training_"+name+".csv"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("stages",nargs="+")
    args=parser.parse_args()
    for stage in args.stages:
        if stage in ("H","S"):
            train_review(args.root,stage)
        else:
            independent(args.root,stage)
