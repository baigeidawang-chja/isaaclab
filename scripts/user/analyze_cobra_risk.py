"""Full-rate, read-only evaluation. No policy accesses this module."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_cobra_risk import PREV, read, sha
from analyze_cobra_coordination import (
    DT, SLOPE, TANGENT, WHEELS, contact_stats, contact, geometry, geometry_limit, longest, dry_gates,
    gate_pass, evaluate, recovery, first_step, wheel_check, vec, IDS, table, save)
from cobra_flex.risk_stop import (matrix, sensors, tolerance, hold_runs, deadline, AxleEvidence, SPEC)
from cobra_flex.critical_passage import demand
from cobra_flex.patrol import navigation, command, Receiver
from cobra_flex.protocol import RAD_S_PER_UNIT


def onset(mask, shift=0, dt=.05):
    i = np.flatnonzero(mask)
    return float((i[0]+shift)*dt) if len(i) else None


def runs(mask):
    edges = np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


def clearance(x):
    return (0.30-x[:,5:7].astype(float).max(0))*1000


def arrays(path, stem, i, count):
    return np.concatenate([np.load(f,mmap_mode="r")[:,i] for f in sorted(path.glob(stem+"_[0-9]*.npy"))])[:count]


def reconstruct(d):
    return np.stack([sensors((r["imu_ax"],r["imu_yaw"]),r,r["t"]) for r in d.to_dict("records")])


def check(d,x,settle,origin,b,runtime):
    k = np.arange(len(d))
    np.testing.assert_allclose(d.t,k*.05,rtol=0,atol=1.e-10)
    np.testing.assert_array_equal(d.ref,demand(k,"B1",149))
    pos = np.r_[origin,x[:,:3].astype(float)@TANGENT]
    dx = np.diff(pos[::100])
    goal = np.r_[0,np.cumsum(d.ref.values[:-1]*.05)]
    error = goal-(pos[:len(d)*100:100]-origin)
    raw,nav = navigation(d.ref.values,error)
    drive = d.ref.values if b in ("B0","H0") else nav
    for col,a in zip(["goal","error","raw_nav","nav","drive"],[goal,error,raw,nav,drive]):
        np.testing.assert_allclose(d[col],a,rtol=0,atol=1.e-9)
    np.testing.assert_allclose(dx,d.dx[:len(dx)],atol=1.e-9)
    moves = d.ref.values>0
    req = (d.decision.values>0)&moves
    sent = np.r_[False,req[:-1]]
    if b in ("R1","RH","H-Z"):
        sent = np.maximum.accumulate(sent)
    if b.startswith("G"):
        sent = k>=int(b[1:])
    np.testing.assert_array_equal(d.request,req)
    np.testing.assert_array_equal(d.applied,sent)
    np.testing.assert_allclose(d.velocity,np.where(sent,0.,drive),atol=1.e-9)
    radius=runtime["source"]["wheels"]["front_left"]["radius_m"]
    targets=vec(d,"sent")
    np.testing.assert_allclose(targets,np.repeat(command(d.velocity.values,radius)[:,None],4,1),atol=1.e-9)
    np.testing.assert_allclose(d[IDS]*RAD_S_PER_UNIT,targets,atol=1.e-9)
    wheel_check(x,settle,targets,runtime["actuator"]["no_load_speed_rad_s"])
    rx = Receiver(runtime["timing"])
    packets=[]
    for i in k:
        packets.append(rx.row)
        if i<len(dx):
            part=x[i*100:i*100+100]
            rx.update(i,part[:,11:15],part[:,35:39])
    for col,v in pd.DataFrame(packets).items():
        np.testing.assert_allclose(pd.to_numeric(v),d[col],rtol=0,atol=1.e-8,equal_nan=True)
    assert not vec(d,"iq_valid").any()
    frames=reconstruct(d)
    rule=AxleEvidence()
    replay=[rule.update(frame,i*.05) for i,frame in enumerate(frames)]
    np.testing.assert_allclose(d.score,[np.nan if r[0] is None else r[0] for r in replay],equal_nan=True)
    np.testing.assert_array_equal(d[["r1","rh"]].values,[r[1:] for r in replay])
    if b in ("R1","RH"):
        np.testing.assert_array_equal(d.decision,d[b.lower()])
    if b in ("H","H0","H-Z","S"):
        np.testing.assert_array_equal(d.decision,d.prob>.5)
    return pos,dx,frames


def stopping(key,x,yaw,s,send,end,breaks,label):
    j=round(send/DT)
    if end<=j:
        return {}
    ok=tolerance(x[j:end],yaw[j:end],TANGENT)
    parts=hold_runs(ok)
    stops=[j+c for a,b,c in parts if c is not None]
    c=stops[0] if stops else None
    t=lambda k: None if k is None else (k+1)*DT
    first=onset(ok,j+1,DT)
    exits=[]
    if c is not None:
        for a,b in runs(~ok[c-j:]):
            lo,hi=c+a,c+b
            v=x[lo:hi,7:10].astype(float)
            peaks=abs(x[lo:hi,11:15]).max(0)
            exits.append(lo)
            breaks.append(dict(id=key,window=label,first_s=t(lo),last_s=t(hi-1),duration_s=(hi-lo)*DT,
                               net_mm=1000*(s[hi]-s[lo]),wheel_ids=",".join(w for w,p in zip(WHEELS,peaks) if p>.20),
                               peak_wheel=peaks.max(),peak_speed=np.hypot(v@TANGENT,v[:,1]).max(),
                               peak_yaw=abs(yaw[lo:hi]).max(),**dict(zip(WHEELS,peaks))))
    tail=s[j:end+1]
    last=stops[-1] if stops and ok[-1] else None
    hold=None if c is None else (end-c-1)*DT
    span=None if c is None else ((exits[0] if exits else end)-1-c)*DT
    margins=clearance(x[:end])
    drift=lambda dt: None if c is None or hold+1e-9<dt else (s[end]-s[end-round(dt/DT)])*1000/dt
    return dict(first_tolerance_s=first,confirm_s=t(c),hold_exit_s=t(exits[0]) if exits else None,
                hold_breaks=len(exits),last_confirmation_s=t(last),unbroken_s=span,observed_s=hold,
                hold_status="unconfirmed" if c is None else "broken" if exits else "short" if hold<2 else "held",
                strict_hold=c is not None and not exits and hold>=2,
                advance_mm=(tail.max()-tail[0])*1000,rollback_mm=(np.maximum.accumulate(tail)-tail).max()*1000,
                net_mm=(tail[-1]-tail[0])*1000,drift_mm=(s[end]-s[c+1])*1000 if c is not None else None,
                drift1_mm_s=drift(1),drift5_mm_s=drift(5),dmin_mm=margins.min(),rl_mm=margins[0],rr_mm=margins[1],
                **{f"margin_{mm}mm":bool(margins.min()>mm) for mm in [1,2,5,10,20]})


def evaluate_one(key,b,m,x,z,yaw,d,settle,init,i,rt,extra):
    edge=geometry_limit(x)
    hit=first_step((x[:edge,3:7]>=2.30).all(1))
    sent=onset(d.applied.values>0)
    requested=onset(d.request.values>0)
    braking=m=="O070" and sent is not None
    horizon=min(150000,max(60000,hit+4000)) if hit else 150000
    short=None
    if braking:
        j=round(sent/DT)
        long=b in ("H","S","H-Z","H0") and x[:j,3:5].max()>=.30 and x[:j,5:7].max()<.30
        horizon=deadline(round(sent*20),long)*100
        short=deadline(round(sent*20))*100
    n=min(horizon,edge) if edge is not None else horizon
    assert n<=len(x)<n+100 and len(x)==len(d)*100==len(yaw)==len(z)
    x,z,yaw=x[:n],z[:n],yaw[:n]
    assert np.isfinite(x).all() and np.isfinite(z).all() and np.isfinite(yaw).all()
    s,dx,frames=check(d,x,settle,init["origin"][i],b,rt)
    t=np.arange(len(dx))*.05
    bad,deficit,events=evaluate(t,t+.05,d.ref.values[:len(t)]*.05,dx,t>=4,SLOPE["failure"])
    sustained=[e for e in events if e["confirmation_s"] is not None]
    extra["progress"].extend(dict(id=key,**e) for e in events)
    stat=contact_stats(key,x,extra["gaps"])
    geom=geometry(key,x[:,3:7],149,extra["geometry"])
    heading=abs(x[:,10]-init["heading"][i]).max()
    metrics=dict(logs_complete=True,all_exited=hit is not None,failure_count=len(sustained),
                 heading_max_rad=heading,**stat,**geom)
    gates=dry_gates(metrics,SLOPE,"V1")
    gates["moving_acceleration_after_rear_entry"]=geom["both_rear_s"] is not None and geom["both_rear_s"]<7.45
    reentry=bool(hit and (x[hit:,3:7]<2.3).any())
    rec=recovery(dx,hit)[1]
    near=runs((abs(dx/.05)<=.01)&(t>=4))
    for lo,hi in near:
        if hi-lo>=10:
            extra["near"].append(dict(id=key,onset_s=lo*.05,confirm_s=(lo+10)*.05,end_s=hi*.05,
                                      duration_s=(hi-lo)*.05))
    central=z[:,:,1]>.01
    for j,w in enumerate(WHEELS):
        mixed=central[:,j] & (z[:,j,0]>.01)
        joint=central[:,j] & (z[:,j,2]>.01)
        extra["support"].append(dict(id=key,wheel=w,central_s=onset(central[:,j],1,DT),
            mixed_s=onset(mixed,1,DT),mixed_duration_s=mixed.sum()*DT,
            exit_mixed_s=onset(joint,1,DT),exit_mixed_duration_s=joint.sum()*DT,
            **{f"block_{k}_n":z[:,j,k].max() for k in range(3)}))
    start=onset((d.ref.values>0)&(vec(d,"sent")==0).all(1))
    first=onset((x[:,3:5]>=.30).any(1),1,DT)
    rear=onset((x[:,5:7]>=.30).any(1),1,DT)
    margins=clearance(x)
    summary=dict(id=key,method=b,medium=m,slot=i,n=n,end_s=n*DT,controls=len(d),
          edge="lateral" if n<horizon and d.edge.iloc[-1] else "none",route_lost=n<horizon,
          exit_s=hit*DT if hit else None,post_exit_confirm_s=rec,reentry=reentry,
          deficit30_m=deficit[80:600].sum() if n>=60000 else None,
          sustained_s=sum(e["duration_s"] for e in sustained),max_y=abs(x[:,1]).max(),
          fail_confirm_s=sustained[0]["confirmation_s"] if sustained else None,
          near_stop=any(b-a>=10 for a,b in near),near_count=sum(b-a>=10 for a,b in near),
          waiting_alerts=int(((d.ref==0)&(d.decision==1)).sum()),first_request_s=requested,send_s=sent,
          first_actual_zero_s=start,requests=int(d.request.sum()),request_events=len(runs(d.request.values>0)),
          zero_ticks=int(((d.ref.values>0)&(vec(d,"sent")==0).all(1)).sum()),
          applied_s=float(np.minimum(.05,n*DT-d.t.values)@d.applied.values),
          switches=int(abs(np.diff(d.applied.values)).sum()),contact_ok=gates["contact_ok"],
          dry_ok=gate_pass(gates) if m=="D" else None,full_dmin_mm=margins.min(),
          first_center_s=first,rear_center_s=rear,front_support_s=onset(central[:,:2].any(1),1,DT),
          rear_support_s=onset(central[:,2:].any(1),1,DT),
          split_axle_support_s=onset(central[:,:2].any(1)&(z[:,2:,0]>.01).any(1),1,DT),
          split_axle_both_rears_s=onset(central[:,:2].any(1)&(z[:,2:,0]>.01).all(1),1,DT),
          contact30=contact(x[:60000,19:23])["contact_min_fraction"] if n>=60000 else None,
          latency_max_ms=d.inference_ms.max(),latency_median_ms=d.inference_ms.median(),**metrics)
    for label,limit in [("short",min(n,short or n)),("long",n)]:
        if label=="long" and (not short or short>=n):
            continue
        if sent is not None:
            stop=stopping(key,x,yaw,s,sent,limit,extra["breaks"],label)
            if label=="short":
                summary.update(stop)
            extra["windows"].append(dict(id=key,window=label,end_s=limit*DT,**stop))
    for w in WHEELS:
        # A no-alert trajectory has no decision window. Retain comparable, labelled end/front histories.
        cutoffs={"end":len(d)-1}
        if requested is not None:
            cutoffs["request"]=round(requested*20)
        if b.startswith("G"):
            cutoffs["before_clock_send"]=round(sent*20)-1
        if rear is not None:
            cutoffs["before_rear"]=int(np.ceil(rear*20-1.e-9))-1
        for tag,k in cutoffs.items():
            a=d.iloc[max(0,k-39):k+1]
            valid=a[w+"_feedback_valid"]==1
            stamp=a.loc[valid,w+"_sample_time_s"].drop_duplicates()
            extra["samples"].append(dict(id=key,wheel=w,cutoff=tag,cutoff_s=d.t.iloc[k],
                distinct=stamp.nunique(),fresh=int(a[w+"_fresh"].sum()),invalid=int((~valid).sum()),
                current_fresh=int(a[w+"_fresh"].iloc[-1]),current_age_s=a[w+"_age_s"].iloc[-1],
                max_sample_gap=stamp.diff().max(),gaps=int((stamp.diff()>.1150001).sum())))
    return summary,x,frames


def batch(root,stage):
    path=root/stage
    assert read(path/"exit.json")["code"]==0
    rt=read(path/"runtime.json")
    init=read(path/"initial.json")
    prev=read(PREV/"base_main_runtime.json")
    assert rt["cases"]==[list(c) for c in matrix(stage)]
    for name in ("timing","clock","geometry","joint_ids","body_ids","actuator","iq_valid","full_config_equal"):
        assert rt[name]==prev[name],name
    assert rt["source"]["usd_sha256"]==prev["source"]["usd_sha256"]
    done=read(path/"done.json")
    out=root/"analysis"/stage
    out.mkdir(exist_ok=True,parents=True)
    settle=np.load(path/"settling.npy")
    assert len(settle)==2000
    rows=[]
    extra={k:[] for k in ("windows","breaks","samples","support","geometry","gaps","progress","near")}
    materials=read(PREV/"preregistration.json")["previous"]["materials"]
    for i,(b,m) in enumerate(matrix(stage)):
        key=m+"-"+b
        mats={k:v for k,v in rt["materials_min"].items() if k.startswith(init["roots"][i]+"/")}
        assert len(mats)==7
        for k,v in mats.items():
            np.testing.assert_allclose(v,[[*materials[m if k.endswith("/strip") else "D"],0]],atol=1.e-6)
        d=pd.read_csv(path/(key+".csv"))
        assert done["names"][i]==key and len(d)==done["ticks"][i]
        x,z,yaw=[arrays(path,k,i,len(d)*100) for k in ("raw","tiles","yaw")]
        entry,valid,frames=evaluate_one(key,b,m,x,z,yaw,d,settle[:,i],init,i,rt,extra)
        if entry["route_lost"]:
            entry["edge"]="lateral" if abs(x[entry["n"],1])>=1.80 else "longitudinal"
        entry["stage"]=stage
        reports=read(path/"reports.json")[key]
        assert len(reports)==entry["request_events"]
        entry["first_report_s"]=reports[0]["monotonic_s"] if reports else None
        rows.append(entry)
        np.save(out/(key+".npy"),valid)
        np.save(out/(key+"_frames.npy"),frames)
        np.save(out/(key+"_yaw.npy"),yaw[:len(valid)])
    for k,v in extra.items():
        if v:
            table(v,out/(k+".csv"))
    table(rows,out/"cases.csv")
    fields=["id","n","exit_s","rear_center_s","first_request_s","send_s","confirm_s","hold_status","full_dmin_mm","contact_ok"]
    print(pd.DataFrame(rows).reindex(columns=fields).to_string(index=False))
    if stage=="baseline":
        hist=Path(read(root/"audit.json")["old"])
        index=pd.read_csv(PREV/"conditions.csv").set_index("id")
        audit=[]
        for r in rows:
            key=r["id"]
            ref=index.loc[key]
            a=np.load(out/(key+".npy"))
            b=np.load(hist/"analysis"/ref.stage/(key+".npy"))
            assert a.shape==b.shape and np.array_equal(a,b)
            original=pd.read_csv(hist/ref.stage/(key+".csv"))
            log=pd.read_csv(path/(key+".csv"))
            cols=[k for k in original if k in log]
            np.testing.assert_allclose(original[cols],log[cols],atol=1e-9,equal_nan=True)
            assert r["n"]==ref.n and r["contact_ok"]==ref.contact_ok
            assert r["edge"]==ref.route_reason and r["rear_center_s"]==ref.first_rear_s
            audit.append(dict(id=key,n=len(a),raw_error=float(abs(a-b).max()),columns=cols))
        assert rows[2]["n"]==150000 and rows[2]["exit_s"] is None
        assert all(r["exit_s"] for r in rows[:2]) and rows[3]["edge"]=="lateral"
        save(root/"analysis/baseline_gate.json",dict(matched=True,regression=audit))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("stages",nargs="+")
    args=parser.parse_args()
    for s in args.stages:
        batch(args.root,s)
