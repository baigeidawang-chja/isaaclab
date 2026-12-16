"""Read-only 4E-1R replay of wire, servo, contact and response evidence."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_cobra_coordination import STAGES, SPEC, cases, read, sha, save, BASE
from analyze_cobra_critical import (DT, SLOPE, TANGENT, WHEELS, contact_stats, contact, geometry,
                                    geometry_limit, dry_gates, gate_pass, longest, evaluate, recovery, first_step)
from summarize_cobra_critical import describe_contacts
from cobra_flex.coordination import result, project, Feedback
from cobra_flex.critical_passage import demand
from cobra_flex.patrol import command, navigation, Receiver
from cobra_flex.protocol import RAD_S_PER_UNIT

FIELDS = list(WHEELS)
IDS = ["M1","M2","M4","M3"]


def vec(df,field):
    return df[[w+"_"+field for w in FIELDS]].to_numpy(float)


def first(mask,dt=.05,offset=0):
    hit=np.flatnonzero(mask)
    return float((hit[0]+offset)*dt) if len(hit) else None


def wheel_check(x,settle,targets,free):
    # A geometry cutoff may fall between update and hold. Audit the last update below.
    np.testing.assert_array_equal(x[:-1:2,23:],x[1::2,23:])
    prev=np.vstack([settle[-1],x[1:-1:2]])
    now=x[::2]
    w=prev[:,11:15]
    ramp=prev[:,23:27].astype(float)
    expected=ramp+np.clip(np.repeat(targets,50,axis=0)[:len(now)]-ramp,-np.pi/30,np.pi/30)
    np.testing.assert_allclose(now[:,23:27],expected,atol=1e-6,rtol=0)
    error=now[:,23:27]-w
    request=.012*error+prev[:,39:43]
    limited=request.clip(-.08*np.clip(1+w/free,0,1),.08*np.clip(1-w/free,0,1))
    applied=prev[:,35:39]+np.float32(-np.expm1(-.001/.005))*(limited-prev[:,35:39])
    integral=prev[:,39:43]+.001*(.010*error+(limited-request)/.05)
    np.testing.assert_allclose(now[:,27:],np.column_stack([request,limited,applied,integral]),atol=5e-8,rtol=0)


def verify(x,settle,log,method,runtime,origin):
    radius=runtime["source"]["wheels"]["front_left"]["radius_m"]
    n=len(x)//100
    k=np.arange(len(log))
    np.testing.assert_allclose(log.t,k*.05)
    np.testing.assert_array_equal(log.ref,demand(k,"B1",149))
    s=np.r_[origin,x[:,:3].astype(float)@TANGENT]
    np.testing.assert_allclose(log.pos[:n],s[100::100],atol=1e-10,rtol=0)
    goal=np.r_[0.,np.cumsum(log.ref.to_numpy()[:-1]*.05)]
    err=goal-(s[::100][:len(log)]-origin)
    np.testing.assert_allclose(log.goal,goal,atol=1e-10)
    np.testing.assert_allclose(log.error,err,atol=1e-10)
    raw,nav=navigation(log.ref.to_numpy(),err)
    np.testing.assert_allclose(log.nav,nav,atol=1e-10)
    np.testing.assert_allclose(log.raw_nav,raw,atol=1e-10)
    c=vec(log,"candidate")
    a=vec(log,"ratio")
    v=vec(log,"v")
    sent=vec(log,"sent")
    assert ((a>=0)&(a<=1)).all() and ((c>=0)&(c<=1)).all()
    np.testing.assert_allclose(a,[project(z,method,j) for j,z in enumerate(c)],atol=1e-9)
    np.testing.assert_allclose(v,a*nav[:,None],atol=1e-10)
    np.testing.assert_allclose(sent,command(v,radius),atol=1e-10)
    np.testing.assert_allclose(log[IDS]*RAD_S_PER_UNIT,sent,atol=1e-10)
    np.testing.assert_allclose(vec(log,"previous")[1:],sent[:-1],atol=1e-10)
    wheel_check(x,settle,sent,runtime["actuator"]["no_load_speed_rad_s"])
    rx=Receiver(runtime["timing"])
    rec=[]
    prev=settle[-1]
    control=Feedback(method)
    for i,row in enumerate(log.itertuples(index=False)):
        rec.append(rx.row)
        if method[0] not in "HS":
            if not i:
                prior=settle[-101]
            else:
                prior=settle[-1] if i==1 else x[(i-1)*100-1]
            mismatch=(radius*(prev[15:19]-prior[15:19])-(prev[3:7]-prior[3:7]))/.05
            u=control.propose(row.ref,row.nav,(row.imu_ax,row.imu_yaw),rx.row,mismatch)
            if np.max(abs(u-c[i]))>1e-7:
                raise ValueError((method,i,u,c[i]))
            control.sent.append(sent[i])
        if i<n:
            sub=x[100*i:100*i+100]
            prev=sub[-1]
            rx.update(i,sub[:,11:15],sub[:,35:39])
    for col,vals in pd.DataFrame(rec).items():
        np.testing.assert_allclose(log[col],pd.to_numeric(vals),atol=1e-9,rtol=0,equal_nan=True)
    return s,radius


def score(key,raw,tiles,settle,log,runtime,init,i,details):
    medium,b=key.split("-",1)
    edge=geometry_limit(raw)
    hit=first_step((raw[:edge,3:7]>=2.3).all(1))
    horizon=150000 if not hit else min(150000,max(60000,hit+4000))
    n=min(horizon,edge) if edge is not None else horizon
    lost=n<horizon
    reason="none"
    if lost:
        reason="lateral" if abs(raw[n,1])>=1.8 else "longitudinal"
    assert n<=len(raw)<=n+100, (key,n,len(raw))
    x,z=raw[:n],tiles[:n]
    assert np.isfinite(x).all() and np.isfinite(z).all() and n>14900
    s,radius=verify(x,settle,log,b,runtime,init["origin"][i])
    k=n//100
    start=np.arange(k)*.05
    dx=np.diff(s[::100])
    bad,deficit,events=evaluate(start,start+.05,log.ref.to_numpy()[:k]*.05,dx,start>=4,SLOPE["failure"])
    confirmed=[e for e in events if e["confirmation_s"] is not None]
    for e in events:
        details["events"].append(dict(id=key,**e))
    reentry=bool(hit and (x[hit:,3:7]<2.30).any())
    before,early=recovery(dx,14900)
    after,post=recovery(dx,hit)
    outcome=result(hit,n,lost,reentry,post)
    geom=geometry(key,x[:,3:7],149,details["geometry"])
    stats=contact_stats(key,x,details["gaps"])
    fraction=contact(x[:60000,19:23]) if n>=60000 else {}
    heading=float(np.max(np.abs(x[:,10]-init["heading"][i])))
    metrics=dict(logs_complete=True,all_exited=hit is not None,failure_count=len(confirmed),
                 heading_max_rad=heading,**geom,**stats)
    gates=dry_gates(metrics,SLOPE,"V1")
    gates["moving_acceleration_after_rear_entry"]=geom["both_rear_s"] is not None and geom["both_rear_s"]<7.45
    describe_contacts(key,x,z,149,details["tiles"])
    for label,lo,hi in [("pre",0,11500),("early",11500,14900),("step",14900,18900),
                        ("common",0,60000),("full",0,n)]:
        if n>=hi:
            details["contacts"].append(dict(id=key,phase=label,start=lo*DT,end=hi*DT,
                                             **contact(x[lo:hi,19:23])))
    omega=x[:,11:15]
    mid=(omega+np.vstack([settle[-1,11:15],omega[:-1]]))*.5
    mismatch=radius*mid-np.diff(np.vstack([settle[-1,3:7],x[:,3:7]]).astype(float),axis=0)/DT
    rollback=lambda v:1000*float((np.maximum.accumulate(v)-v).max())
    sent=vec(log,"sent")
    width=np.minimum(.05,n*DT-log.t.to_numpy()).clip(0.)
    ratio=vec(log,"ratio")
    moving=log.ref.to_numpy()>0
    nominal=command(log.nav.to_numpy(),radius)
    pair=abs(sent[:,::2]-sent[:,1::2])>1e-7
    different=abs(sent-nominal[:,None])>1e-7
    t=first(different.any(1))
    mean_sent=sent.mean(1)*radius
    changed=(ratio.mean(1)<1-1e-7)&moving
    take=lambda mask: float(width@mask)
    rec=dict(id=key,medium=medium,method=b,n=n,end_s=n*DT,outcome=outcome,route_lost=lost,route_reason=reason,
             exit_s=hit*DT if hit else None,reentry=reentry,terminal_outside=bool((x[-1,3:7]>=2.30).all()),
             recovery_start_s=before,recovery_confirm_s=early,post_exit_start_s=after,post_exit_confirm_s=post,
             contact_ok=gates["contact_ok"],dry_pass=gate_pass(gates) if medium=="D" else None,
             contact30=dry_gates({**metrics,**fraction},SLOPE,"V1")["contact_ok"] if fraction else None,
             first_deficit_s=confirmed[0]["onset_s"] if confirmed else None,
             confirm_s=confirmed[0]["confirmation_s"] if confirmed else None,
             sustained_s=sum(e["duration_s"] for e in confirmed),
             deficit30_m=deficit[80:600].sum() if n>=60000 else None,
             bad30_s=.05*bad[:600].sum() if n>=60000 else None,
             rollback_mm=rollback(s[6000:]),step_rollback_mm=rollback(s[14900:]),
             max_y=abs(x[:,1]).max(),last5_v=(s[-1]-s[-10001])/5,
             mismatch_rms=np.sqrt(np.mean(mismatch[6000:]**2)),
             saturated_s=take(abs(log.nav-log.raw_nav)>1e-10),
             sent_zero_s=take(moving&(sent==0).all(1)),near_stop=longest((abs(dx/.05)<=.01)&(start>=4))>=10,
             withheld_m=width@(log.nav.to_numpy()-vec(log,"v").mean(1)),
             mean_ratio=np.average(ratio[moving].mean(1),weights=width[moving]),
             reduction_fraction=take(changed)/take(moving),
             max_quantization_m_s=abs(mean_sent-vec(log,"v").mean(1)).max(),
             first_packet_s=t,first_side_s=first(pair.any(1)),**metrics)
    tr=log.copy()
    ends=np.minimum(np.arange(1,len(tr)+1)*100,n)
    tr["duration"]=width
    tr["pos"]=s[ends]
    tr["dx"]=np.diff(np.r_[s[0],s[ends]])
    tr["actual"]=tr.dx/np.where(width>0,width,np.nan)
    tr["y"]=x[ends-1,1]
    tr["yaw"]=x[ends-1,10]
    for j,w in enumerate(WHEELS):
        tr[w+"_s"]=x[ends-1,3+j]
        tr[w+"_omega"]=omega[ends-1,j]
        tr[w+"_applied"]=x[ends-1,35+j]
        tr[w+"_target"]=x[ends-1,23+j]
    return rec,tr


def table(df,path):
    pd.DataFrame(df).to_csv(path,index=False,na_rep="NA")


def audit_batch(root,stage):
    path=root/stage
    done=read(path/"done.json")
    runtime=read(path/"runtime.json")
    init=read(path/"initial.json")
    names=done["names"]
    assert read(path/"exit.json")["code"]==0
    assert runtime["cases"]==[[b,m] for m,b in (key.split("-",1) for key in names)]
    assert init["collision_filter"] and len(set(init["roots"]))==len(names)
    old=read(BASE/"dry_runtime.json")
    for field in ["clock","geometry","timing","joint_ids","body_ids","actuator","iq_valid","full_config_equal"]:
        assert runtime[field]==old[field],field
    assert runtime["source"]["usd_sha256"]==old["source"]["usd_sha256"]
    materials=read(BASE/"preregistration.json")["materials"]
    settle=np.load(path/"settling.npy")
    raw=[np.load(f,mmap_mode="r") for f in sorted(path.glob("raw_*.npy"))]
    tiles=[np.load(f,mmap_mode="r") for f in sorted(path.glob("tiles_[0-9]*.npy"))]
    assert len(raw)==len(tiles) and sum(map(len,raw))==max(done["ticks"])*100
    details={k:[] for k in ("tiles","events","geometry","contacts","gaps")}
    output=root/"analysis"/stage
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,key in enumerate(names):
        p=init["roots"][i]
        mats={k:v for k,v in runtime["materials_min"].items() if k.startswith(p+"/")}
        assert len(mats)==7
        for k,v in mats.items():
            mu=materials[key.split("-")[0] if k.endswith("/strip") else "D"]
            np.testing.assert_allclose(v,[[*mu,0]],atol=1e-6)
        log=pd.read_csv(path/(key+".csv"))
        assert len(log)==done["ticks"][i]
        x=np.concatenate([a[:,i] for a in raw])[:len(log)*100]
        z=np.concatenate([a[:,i] for a in tiles])[:len(log)*100]
        row,tr=score(key,x,z,settle[:,i],log,runtime,init,i,details)
        assert row["outcome"]!="incomplete"
        row.update(stage=stage,slot=i,controls=len(log))
        rows.append(row)
        table(tr,output/(key+".csv"))
        np.save(output/(key+".npy"),x[:row["n"]])
    for name,records in details.items():
        table(records,output/(name+".csv"))
    table(rows,output/"conditions.csv")
    print(pd.DataFrame(rows)[["id","end_s","outcome","exit_s","post_exit_confirm_s","first_packet_s","contact_ok"]].to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("stages",nargs="+")
    args=cli.parse_args()
    for stage in args.stages:
        audit_batch(args.root,stage)

