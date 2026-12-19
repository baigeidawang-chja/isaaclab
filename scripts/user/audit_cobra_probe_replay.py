"""Offline receiver reconstruction, dispatch replay and per-window evaluation."""
from collections import defaultdict
from hashlib import sha256
import sys

import numpy as np
import pandas as pd
import torch

from run_cobra_triad import ID, ROOT, OLD, path, read, write, digest, now, ROBUST
from score_cobra_grid import (Batch, a, DT, first, at, at_last, frames, history, table,
                              load_gate, passage, layout, LENGTHS, SPLIT, FAMILY)
from analyze_cobra_triad import parking, prefix, travel, demo
from cobra_flex.robust_actor import load, MODEL, Mission
from cobra_flex.triad import Trial, controller, encode, Traditional, GO, PROBE, STOP

class ReviewBatch(Batch):
    def __init__(self,p,route_type=Trial):
        self.p=p
        self.cfg=read(p/"runtime.json")
        self.radius=self.cfg["source"]["wheels"]["front_left"]["radius_m"]
        self.routes=[route_type(**kw) for kw in read(p/"registered.json")]
        self.init=read(p/"initial.json")
        self.settle=np.load(p/"settling.npy")
        self.extra=np.load(p/"extra_settling.npy")
        self.time=read(p/"timings.json")
        self.maps=read(p/"filters.json")["layouts"]
        self.games=read(p/"done.json")["ticks"]
        self.arrays={k:[np.load(f,mmap_mode="r") for f in sorted(p.glob(k+"_[0-9]*npy"))]
                     for k in ("raw","extra","tiles")}
        assert len(self.settle)==2000
        assert self.cfg["full_config_equal"] and not self.cfg["iq_valid"]
        for i,r in enumerate(self.routes):
            assert self.maps[i]==[list(u) for u in layout(r.road,r.bridge)]
            prefix=self.init["roots"][i]+"/ground/"
            for tile,*_,material in self.maps[i]:
                mu=dict(D=[.8,.6],O070=[.10,.070],O080=[.10,.08])[material]
                np.testing.assert_allclose(self.cfg["materials_min"][prefix+tile],[[*mu,0]],atol=1e-6)


        assert self.cfg["source_USD_equal"]
        self.polls=pd.read_csv(p/"polls.csv",float_precision="round_trip")
        f=read(p/"filters.json")
        assert len(set(f["ids"]))==len(set(f["paths"]))==4*len(self.routes)
        for j,r in enumerate(self.routes):
            prefix=self.init["roots"][j]
            for i in range(j*4,j*4+4):
                assert f["paths"][i].startswith(prefix+"/Cobra/")
                assert f["filters"][i]==[prefix+"/ground/"+t[0] for t in self.maps[j]]
        self.acks=read(p/"acks.json")
        self.messages=read(p/"reports.json")
        self.records={}
        self.models={}


def replay(batch,i,d,x,policy,out):
    r=batch.routes[i]
    sent=a.vec(d,"sent")
    n=len(d)
    np.testing.assert_allclose(d.t,np.arange(n)*.05,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(d.ref,a.demand(np.arange(n),"B1",149))
    np.testing.assert_allclose(d[a.IDS]*a.RAD_S_PER_UNIT,sent,atol=1e-10,rtol=0)
    origin=batch.init["origin"][i]
    s=np.r_[origin,x[:,:3].astype(float)@a.TANGENT]
    np.testing.assert_allclose(d.pos,s[100::100],atol=1e-10,rtol=0)
    np.testing.assert_allclose(d.dx,np.diff(s[::100]),atol=1e-10,rtol=0)
    goal=np.r_[0.,np.cumsum(d.ref.to_numpy()[:-1]*.05)]
    _,nav=a.navigation(d.ref.values,goal-s[:-1:100]+origin)
    np.testing.assert_allclose(nav,d.nav,atol=1e-10,rtol=0)
    a.wheel_check(x,batch.settle[:,i],sent,batch.cfg["actuator"]["no_load_speed_rad_s"])
    recv=a.Receiver(batch.time[i])
    rows=[]
    packets=[]
    for k in range(n):
        rows.append(recv.row)
        sub=x[k*100:k*100+100]
        recv.update(k,sub[:,11:15],sub[:,35:39])
        packets.extend(recv.packets)
    polled=batch.polls[batch.polls.slot==i]
    assert len(packets)==len(polled) and not polled.iq_valid.any()
    for col,vals in pd.DataFrame(packets).items():
        if col in ("wheel","source","wire_field"):
            np.testing.assert_array_equal(polled[col],vals)
        else:
            np.testing.assert_allclose(polled[col],pd.to_numeric(vals),atol=1e-9,rtol=0,equal_nan=True)
    receiver=pd.DataFrame(rows)
    for col,v in receiver.items():
        np.testing.assert_allclose(d[col],pd.to_numeric(v),atol=1e-9,rtol=0,equal_nan=True)
    # Recompute with the physics-driven receiver, not any cached model outputs.
    reconstructed=d.copy()
    reconstructed[receiver.columns]=receiver
    f,u=history(reconstructed)
    f0,u0=history(d)
    assert np.array_equal(f,f0) and np.array_equal(u,u0)
    with torch.no_grad():
        p=policy.prob(f,u)
    err=float(abs(p-d.hu.values).max())
    assert err<1e-8,(err,r.key)
    trig=(p>.5)&(d.ref.values>0)
    call=np.maximum.accumulate(trig)
    np.testing.assert_array_equal(call,d.active)
    t0=first(trig)
    assert first(d.new)==t0 and d.new.sum()==int(t0 is not None)
    logits=np.zeros((n,3))
    proposal=np.zeros(n,int)
    model_error=0.
    if r.model:
        if r.sha not in batch.models:
            batch.models[r.sha]=controller(r)
        net=batch.models[r.sha]
        with torch.no_grad():
            features=encode(f,u,r.variant)
            logits[call]=net(features[call]).numpy()
        proposal[call]=np.argmax(logits[call],axis=1)
        if out is not None:
            np.savez_compressed(out/(r.key+".npz"),f=f,u=u,x=features.numpy(),active=call,logits=logits)
    elif r.mode=="Probe":
        proposal[call]=PROBE
    elif r.mode=="Rule":
        traditional=Traditional()
        if getattr(r,"fixed",-1)>0:
            from cobra_flex.adaptive_probe import Timer
            traditional=Timer(r.fixed)
        proposal[call]=[traditional(f[k],u[k]) for k in np.flatnonzero(call)]
    elif r.mode=="HU":
        proposal[trig]=STOP
    model_error=float(abs(logits-d[["logit_G","logit_P","logit_S"]].values).max())
    assert model_error<1e-8,(r.key,model_error)
    np.testing.assert_array_equal(proposal,d.decision)
    if r.mode=="NoProbe":
        proposal[proposal==PROBE]=GO
    teacher=np.zeros(n,bool)
    if r.replace_k>=0:
        begin=r.replace_k-1
        switch=begin+getattr(r,"wait",0)
        teacher[begin:switch+r.duration]=True
        proposal[teacher]=r.alternative
        proposal[begin:switch]=PROBE
        proposal[begin:begin+getattr(r,"common_go",0)]=GO
    np.testing.assert_array_equal(teacher,d.teacher)
    np.testing.assert_array_equal(proposal,d.chosen)
    req=(proposal==STOP)&(d.ref.values>0)
    pending=np.r_[GO,proposal[:-1]]
    np.testing.assert_array_equal(req,d.request)
    np.testing.assert_array_equal(pending,d.pending)
    np.testing.assert_array_equal(pending==STOP,d.queued)
    zero=pending==STOP
    if r.task:
        stopped=np.maximum.accumulate(zero)
        mission=Mission(r.key,r.key+"/forward")
        for j in range(n):
            mission.step(j,float(req[j]),d.ref.iat[j]>0,nav[j],f[j,-1])
        assert mission.acks==batch.acks[r.key]
        np.testing.assert_array_equal(stopped&~zero&(nav>0),d.denied)
        zero=stopped
    else:
        assert not d.denied.any() and r.key not in batch.acks
    events=np.flatnonzero(req&~np.r_[False,req[:-1]])
    recorded=batch.messages[r.key]
    np.testing.assert_allclose(events*.05,[row["monotonic_s"] for row in recorded],atol=1e-10,rtol=0)
    v=np.where(zero,0.,np.where(pending==PROBE,np.minimum(r.cap,nav),nav))
    expected=a.command(np.repeat(v[:,None],4,1),batch.radius)
    packet_error=float(abs(expected-sent).max())
    assert packet_error<=1e-8 and sent.min()>=0
    probe=(pending==PROBE)&~zero&(sent[:,0]<a.command(nav,batch.radius)-1e-8)
    release=(pending==GO)&~zero&np.maximum.accumulate(probe)
    batch.records[r.key]=dict(mode=r.mode,task=r.task,cap=r.cap,weight=r.sha,teacher=int(teacher.sum()),
        hu_tick=t0,calls=int(call.sum()) if r.model else 0,go=int(((d.decision==GO)&call).sum()),
        probes=int(((d.decision==PROBE)&call).sum()),stop_votes=int(((d.decision==STOP)&call).sum()),
        first_probe=first(probe),probe_ticks=int(probe.sum()),release=first(release),
        limited_s=probe.sum()*.05,packet_error=packet_error,logit_error=model_error,polls=len(packets),
        revocation=(first(zero) if r.task else None),events=len(events))
    return s,err,0

# Compatibility metrics from frozen score_cobra_grid.score, dispatch check replaced
# with replay above. The primary short verdict is independently sliced below.
def score(batch,i,policy,tables,out):
    r=batch.routes[i]
    key=r.key
    d=batch.log(i)
    raw,extra,z=[batch.get(i,k) for k in ("raw","extra","tiles")]
    assert len(d)*100==len(raw)==len(z)==len(extra) and all(np.isfinite(t).all() for t in [raw,extra,z])
    s,err,bad=replay(batch,i,d,raw,policy,out)
    sent=a.vec(d,"sent")
    positive=d.ref.values>0
    zeros=positive&(sent==0).all(1)
    k=first(zeros)
    j=first(d.request.values>0)
    edge=a.geometry_limit(raw)
    common=a.first_step((raw[:edge,3:7]>=2.30).all(1))
    stop=k is not None and r.method not in FAMILY and r.method!="B1"
    horizon=min(150000,(k+600)*100 if stop else max(60000,common+4000) if common else 150000)
    n=min(horizon,edge) if edge is not None else horizon
    # CoordinationEnv stops reporting its edge bit after the ordinary
    # passage horizon. A false brake followed by a redrive can therefore
    # produce a full k+600 log even though raw wheel positions already
    # reached the scene edge. Keep the failed tail for replay, never score it.
    overrun=len(raw)>n+100
    if overrun:
        ordinary=max(60000,common+4000) if common else 150000
        assert stop and edge is not None and ordinary<edge<horizon and len(raw)==horizon,(key,n,len(raw))
        assert not d.edge.any()
        tables["overruns"].append(dict(id=key,common=common,limit=ordinary,zero=k,
                                       first_edge=edge,total=len(raw),unused=len(raw)-edge))
    else:
        assert n<=len(raw)<=n+100,(key,n,len(raw))
    x,z,yaw,lat=raw[:n],z[:n],extra[:n,0],extra[:n,1:]
    s=s[:n+1]
    ds=np.diff(s[::100])
    nt=len(ds)
    ref=d.ref.values[:nt]
    t=np.arange(nt)*.05
    _,deficit,events=a.evaluate(t,t+.05,ref*.05,ds,t>=4,a.SLOPE["failure"])
    sustained=[e for e in events if e["confirmation_s"] is not None]
    tables["progress"].extend(dict(id=key,**e) for e in events)
    near=[(b,c) for b,c in a.runs((abs(ds/.05)<=.01)&(t>=4)) if c-b>=10]
    w=x[:,3:7]
    threshold=.30+LENGTHS[r.road]/1000
    local=passage(w,threshold,ds,ref)
    far=passage(w,2.30,ds,ref)
    lost=n<horizon
    split=r.road in SPLIT
    crossed=(lat*np.array([1,-1,1,-1])<=0)
    swap=bool(split and crossed.any())
    on=(z>.01)
    mask=np.array([m[-1]!="D" for m in batch.maps[i]])
    low=on[:,:,mask].any(2)
    dry=on[:,:,~mask].any(2)
    mixed=low&dry
    downstream=np.array([m[1]>=threshold-1e-10 for m in batch.maps[i]])
    high=on[:,:,downstream].any(2)&~low
    loaderr=abs(z.sum(-1)-x[:,19:23]).max()
    common_low=low.all(1)
    contact=a.contact(x[:,19:23])
    loading=load_gate(x) and loaderr<=.0001
    ok=all(g["step_confirm"] is not None and g["tail"] and not g["reentry"] for g in (far,local)) and not lost and not swap
    passed=ok and j is None and not zeros.any()
    geom=a.geometry(key,w,149,tables["geometry"])
    heading=float(abs(x[:,10]-batch.init["heading"][i]).max())
    gates=a.dry_gates(dict(logs_complete=True,all_exited=common is not None,failure_count=len(sustained),
                          heading_max_rad=heading,**contact,**geom),a.SLOPE,"V1")
    gates["moving_acceleration_after_rear_entry"]=geom["both_rear_s"] is not None and geom["both_rear_s"]<7.45
    dry_ok=a.gate_pass(gates) and passed and loading
    before=batch.settle[-1,i]
    omega=x[:,11:15]
    ramp=x[:,23:27]
    sat=abs(x[:,27:31]-x[:,31:35])>1e-7
    mismatch=batch.radius*.5*(omega+np.vstack([before[11:15],omega[:-1]]))-np.diff(np.vstack([before[3:7],w]).astype(float),axis=0)/DT
    requested=np.repeat(sent,100,axis=0)[:n]
    for l,name in enumerate(a.WHEELS):
        tables["wheels"].append(dict(id=key,wheel=name,center_entry=at(w[:,l]>=.30),center_exit=at(w[:,l]>=threshold),
             low_first=at(low[:,l]),low_last=at_last(low[:,l]),downstream_only=at(high[:,l]),low_s=low[:,l].sum()*DT,
             mixed_s=mixed[:,l].sum()*DT,wrong_side_s=crossed[:,l].sum()*DT,load_mean=x[:,19+l].mean(),
             loaded_fraction=(x[:,19+l]>.01).mean(),saturation=sat[6000:,l].mean(),
             mean_target=requested[6000:,l].mean(),mean_ramp=ramp[6000:,l].mean(),mean_actual=omega[6000:,l].mean(),
             tracking_mae=abs(omega[6000:,l]-requested[6000:,l]).mean(),
             mismatch_mae=abs(mismatch[6000:,l]).mean(),mismatch_peak=abs(mismatch[6000:,l]).max()))
    row=dict(id=key,group=r.group,road=r.road,method=r.method,batch=batch.p.name,slot=i,
        length_mm=LENGTHS[r.road],n=n,end_s=n*DT,ticks=len(d),lost=lost,swap=swap,passage=passed,exit_recovery=ok,
        tail_after_edge=overrun,
        exit_s=far["exit_s"],reentry=far["reentry"],recovered=far["step_confirm"],
        **{"local_"+k:v for k,v in local.items()},front=geom["first_front_s"],rear=geom["first_rear_s"],
        low_front=at(low[:,:2].any(1)),both_front=at(low[:,:2].all(1)),low_rear=at(low[:,2:].any(1)),
        both_rear=at(low[:,2:].all(1)),both_high=at(high[:,:2].all(1)),one_high=at(high[:,:2].any(1)),
        four_low_s=common_low.sum()*DT,longest_four=a.longest(common_low)*DT,
        mixed_s=mixed.any(1).sum()*DT,left_swap=at(crossed.any(1)),rear_middle_s=on[:,2:,1:-1].any((1,2)).sum()*DT,
        contact=loading,load_error=loaderr,**contact,old_dry=dry_ok if r.road=="D" else None,
        current_y=x[-1,1],peak_y=abs(x[:,1]).max(),peak_heading=heading,peak_yaw_rate=abs(yaw).max(),
        mismatch=abs(mismatch[6000:]).mean(),saturation=sat[6000:].mean(),progress=s[-1]-s[0],
        progress30=s[60000]-s[0] if n>=60000 else None,deficit30=deficit[80:600].sum() if n>=60000 else None,
        mean_speed=(s[-1]-s[6000])/(n*DT-3),first_failure=sustained[0]["confirmation_s"] if sustained else None,
        insufficient_s=sum(e["duration_s"] for e in sustained),near_s=sum(c-b for b,c in near)*.05,
        send=k,request=j,denied=d.denied.sum(),zeros=zeros.sum(),redrives=int((~zeros[k:]).sum()) if k else None,
        margin_mm=a.clearance(x).min(),start_pos=s[0],hu_err=err,mismatch_dispatch=bad,
        steering_ticks=(np.ptp(sent,axis=1)>1e-8).sum(),avg_sent=sent[positive].mean()*batch.radius,
        avg_ramp=ramp[6000:].mean()*batch.radius,avg_vcmd=(a.vec(d,"ratio")[positive]*d.nav.values[positive,None]).mean(),
        trajectory=sha256(raw.tobytes()+sent.tobytes()).hexdigest(),wire_hash=sha256(sent.tobytes()).hexdigest())
    if stop:
        b=k*100
        decel=at((np.arange(n)>=b)&(x[:,7:10].astype(float)@a.TANGENT < x[b-1,7:10].astype(float)@a.TANGENT))
        row.update(decel=decel,upstream=bool(on[b-1,2:,0].all()),post_rear_mixed=bool(on[:,2:,1:].any()))
        for label,want in [("short",max(189,k+120)*100),("long",(k+600)*100)]:
            end=min(n,want)
            stoprow=a.stopping(key,x,yaw,s,k*.05,end,tables["violations"],label)
            if not stoprow:
                continue
            if stoprow["confirm_s"] is None:
                stoprow["hold_breaks"]=None
            timing=(geom["first_front_s"] is not None and geom["first_front_s"]<=(k-1)*.05
                    and decel is not None and (j is None or j==k-1))
            safe=timing and stoprow["dmin_mm"]>0 and row["upstream"] and not on[:end,2:,1:].any()
            passed_stop=bool(end==want and not lost and safe and stoprow["strict_hold"] and zeros[k:end//100].all())
            row[label]=passed_stop
            row[label+"_C"]=passed_stop and load_gate(x[:end]) and loaderr<=.0001
            row[label+"_confirm"]=stoprow["confirm_s"]
            row[label+"_breaks"]=stoprow["hold_breaks"]
            tables["holds"].append(dict(id=key,window=label,end=end*DT,complete=end==want,
                                        timely_support=safe,success=passed_stop,**stoprow))
    return row,d,raw,z,extra



def inspect_folder(folder,out,route_type=Trial):
    batch=ReviewBatch(folder,route_type)
    hu=load(MODEL,None,ROBUST.parent)
    tables=defaultdict(list)
    for i,r in enumerate(batch.routes):
        row,d,x,z,y=score(batch,i,hu,tables,out)
        row.update(batch.records[r.key])
        k=row["send"]
        if k is not None:
            for window,label in [("short","ind"),("long","hold")]:
                h=parking(x,y,z,d,batch.init["origin"][i],k,row["request"],window,r.key,tables["exits"])
                tables["windows"].append(dict(id=r.key,window=window,**h))
                row.update({label+"_"+field:h.get(field) for field in
                           ("ok","C","complete","load","continuous","safe","dmin_mm","confirm_s",
                            "hold_breaks","hold_exit_s","advance_mm","rollback_mm","drift_mm","max_no_contact_s")})
        if r.model:
            row["first_vote"]=first(d.active)
        row["own"]=bool(row.get("ind_C",False) if r.road=="L" else row["passage"] and row["contact"])
        row["behavior"]=bool(row.get("ind_ok",False) if r.road=="L" else row["passage"])
        row["end_reason"]="edge" if row["lost"] else ("stop_window" if k is not None else ("exit" if row["exit_s"] else "censored"))
        row["prefix_hash"]=sha256(x[:10000].tobytes()).hexdigest()
        sent=a.vec(d,"sent")
        for event,tick in [("probe",row["first_probe"]),("go",row["release"]),("stop",k)]:
            if tick is None:
                continue
            b=tick*100
            if b<1 or b>=len(x):
                continue
            p=x[b-1]
            def change(col):
                return at(np.r_[np.zeros(b,bool),(abs(x[b:,col]-p[col])>1.e-8).any(1)])
            tables["effects"].append(dict(id=r.key,event=event,j=tick-1,k=tick,t=tick*.05,
                wire=sent[tick,0],nav=d.nav.iat[tick],ramp=change(slice(23,27)),torque=change(slice(35,39)),
                wheel=change(slice(11,15)),body=change(slice(7,10)),rear_mm=(.30-p[5:7].max())*1000))
        tables["trials"].append(row)
        print(r.key,row["hu_tick"],row["first_probe"],row["release"],row["send"],
              row["behavior"],row["own"],row.get("ind_dmin_mm"),flush=True)
    for name,rows in tables.items():
        if rows:
            table(rows,out/(name+".csv"))
    return dict(n=len(batch.routes),calls=sum(r["calls"] for r in tables["trials"]),
           logit_max=max(r["logit_error"] for r in tables["trials"]),packet_max=max(r["packet_error"] for r in tables["trials"]))


def audit(stage,out):
    return inspect_folder(path(stage.removeprefix("audit_")),out)
