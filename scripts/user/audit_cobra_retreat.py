"""Independent packet replay and endpoint recount. No Isaac Sim, training or archive writes."""
from collections import Counter
from pathlib import Path
from itertools import combinations
import hashlib
import numpy as np
import pandas as pd
import torch
from analyze_cobra_retreat import (stage,finished,read,write,digest,csv,Trace,K,N,Job,WHEELS,a,h)
from verify_cobra_retreat import STAGES,trials
from cobra_flex.protocol import RAD_S_PER_UNIT
from cobra_flex.retreat_net import restore
from run_cobra_retreat import PHYSICS

AX=a.TANGENT


def actions(path,key):
    d=pd.read_csv(path/(key+".csv"),float_precision="round_trip",
                  dtype=dict(imu_ax=np.float32,imu_yaw=np.float32))
    # Independent integer ordering (internal RL precedes RR).
    u=d[["M1","M2","M4","M3"]].to_numpy()
    assert np.isfinite(u).all() and np.isin(u[K:],[0,-128]).all() and (u[K:]==u[K:,:1]).all()
    return d,u


def raw_frames(t,d,u,p):
    when=np.arange(1037)*.05
    cfg=read(t.path/"timings.json")[t.i]
    np.testing.assert_array_equal(p.sequence,np.arange(len(p)))
    assert (p.iq_valid==0).all() and p.iq_a.isna().all()
    expected=(np.arange(len(p))+1)*cfg["slot_s"]+cfg.get("phase_offset_s",0.)
    np.testing.assert_allclose(p.scheduled_poll_s,expected,rtol=0,atol=1e-10)
    np.testing.assert_allclose(p.receive_time_s,expected+cfg["receive_latency_s"],rtol=0,atol=1e-10)
    x=np.zeros((1037,23),np.float32)
    x[:,0]=[q/9.81 for q in d.imu_ax.to_numpy()]
    x[:,1]=d.imu_yaw
    x[:,-1]=1
    for i,w in enumerate(WHEELS):
        v=p[p.wheel==w]
        assert (v.sequence%4==[0,1,3,2][i]).all()
        ids=np.floor(v.scheduled_poll_s.to_numpy()*2000+1e-7).astype(int)-1
        np.testing.assert_allclose(v.sample_time_s,(ids+1)/2000,rtol=0,atol=1e-10)
        speed=t.x[ids,11+i].astype(float)/RAD_S_PER_UNIT
        actual=np.sign(speed)*np.floor(abs(speed)+.5)*RAD_S_PER_UNIT
        np.testing.assert_allclose(actual,v.encoder_speed_rad_s,rtol=0,atol=1e-10)
        rx=v.receive_time_s.to_numpy()
        j=rx.searchsorted(when+1e-10,"right")-1
        valid=j>=0
        sample_age=when-v.sample_time_s.to_numpy()[j]
        valid&=sample_age<=cfg["max_valid_age_s"]
        fresh=(j!=np.r_[-1,j[:-1]])&valid
        observed=np.column_stack((v.encoder_speed_rad_s.to_numpy()[j]/8,sample_age/.2,
                                  (when-rx[j])/.2,valid,fresh))
        x[valid,2+5*i:7+5*i]=observed[valid]
        assert (d[w+"_fresh"]==fresh).all()
    prev=u[697:-1]*RAD_S_PER_UNIT
    return x,np.c_[x[698:],prev/8,np.ones_like(prev)]


def ticks(mask):
    # Independent run-length reconstruction with inclusive endpoints.
    b=np.flatnonzero(np.diff(np.r_[0,mask,0].astype(int)))
    return b.reshape(-1,2)


def physical(t,u,zref,r,epsilon):
    x=t.x[N:]
    z=t.z[N:]
    targets=np.repeat(u[K:,0],100)
    s=x[:,:3]@AX
    base=zref.x[N:,:3]@AX
    w=x[:,3:7]
    travel=(t.x[N-1,:3].astype(float)@AX-s)*1000
    gain=1000*(base-s)
    loaded=(z[:,:,0]>.01).all(1)
    no_other=(z[:,:,1:]<=.01).all((1,2))
    geometric=np.max(w,1)<.30
    clear=geometric&loaded&no_other
    neg=targets<0
    speed=x[:,7:10].astype(float)@AX
    zero=(targets==0)&(abs(t.y[N:])<=.05)&(np.linalg.norm(np.c_[speed,x[:,8]],axis=1)<=.01)
    quiet=zero&(np.max(abs(x[:,11:15]),axis=1)<=.20)
    runs=ticks(clear&quiet)
    accepted=next((i+1000 for i,j in runs if j-i>=1001),None)
    maintained=bool(accepted is not None and accepted<=25999 and (clear&quiet)[accepted:].all())
    joint=(neg&(speed<0)&(x[:,11:15]<0).all(1))
    strong=joint&(x[:,35:39]<0).all(1)&((s-s[0])<(base-base[0])-1e-6)
    old=next((i+1000 for i,j in ticks(quiet&geometric&loaded)
              if j-i>=1001 and strong[:i+1000].any()),None)
    oldhold=bool(old is not None and old<=25999 and (quiet&geometric&loaded)[old:].all())
    stop=bool(oldhold and not (w[:,2:]>=.30).any() and (x[0,3:5]>=.30).any()
              and r["permission"] and not r["edge"] and not r["external"])
    extra=any(b-a>=101 for a,b in ticks((gain>max(5,3*epsilon))&(neg.cumsum()>0)))
    contribution=bool(extra and joint.any() and (x[:,35:39]!=zref.x[N:,35:39]).any())
    def onset(flag):
        ids=np.flatnonzero(flag)
        return (ids[0]+1)/2000 if len(ids) else None
    pk=(.30-float(w[:,2:].max()))*1000
    measured=dict(rear_mm=pk,geom_s=onset(geometric),clear_s=onset(clear),hold=maintained,
        confirm_s=(accepted+1)/2000 if accepted is not None else None,
        interruptions=len(ticks(~(clear&quiet)[accepted:])) if accepted is not None else None,
        active=bool(strong.any()),simultaneous_n=int(strong.sum()),strict=stop,net_mm=travel[-1],
        extra_mm=gain[-1],contribution=contribution,mixed_ms=((z>.01).sum(2)>1).any(1).sum()/2,
        R=int(neg.sum()/100),rear_strip_ms=(z[:,2:,1:]>.01).any((1,2)).sum()/2,
        drift_up_mm=None if accepted is None else travel[-1]-travel[accepted])
    for key,value in measured.items():
        assert pd.isna(r[key]) if value is None else abs(float(value)-float(r[key]))<1e-7,(t.key,key,value,r[key])
    return measured


def diagnose(t,u,r,base,out_tables):
    key=r["batch"]+"/"+r["key"]
    x,z=t.x[N:],t.z[N:]
    b=base.x[N:]
    t0=(np.arange(len(x))+1)*.0005
    masks=dict(geometry=(x[:,3:7]<.30).all(1),support=(z[:,:,0]>.01).all(1),
        exclusive=(z[:,:,1:]<=.01).all((1,2)),zero=(u[K:,0]==0).repeat(100),
        body=np.hypot(x[:,7:10].astype(float)@AX,x[:,8])<=.01,
        yaw=abs(t.y[N:])<=.05,wheels=abs(x[:,11:15]).max(1)<=.20)
    ok=np.logical_and.reduce(list(masks.values()))
    speed_only=masks["body"]&masks["yaw"]&masks["wheels"]&masks["zero"]
    post=(t0>=r["last_H"]+.0005) if r["R"] and pd.notna(r["last_H"]) else np.ones(len(x),bool)
    def span(mask):
        return max([max(0,b-a-1)*.5 for a,b in ticks(mask)]+[0])
    final=np.arange(20000,30000)
    d=dict(id=key,role=r["role"],reason=r["reason"],last_zero=r["last_H"],
           post_speed_only_ms=span(speed_only&post),
           post_geo_speed_ms=span(speed_only&post&masks["geometry"]),
           simultaneous_ms=span(ok&post),
           tail_ms=max(0,(len(ok)-1-np.flatnonzero(~ok)[-1]-1)*.5) if not ok.all() else 14999.5,
           peak_speed_tail=np.hypot(x[final,7:10].astype(float)@AX,x[final,8]).max(),
           peak_wheel_tail=abs(x[final,11:15]).max(),peak_yaw_tail=abs(t.y[N:][final]).max())
    for name,mask in masks.items():
        d["bad5_"+name]=int((~mask[final]).sum())
        d["post_"+name]=int((~mask&post).sum())
        d["sole_"+name]=int((~mask&post&np.logical_and.reduce([v for k,v in masks.items() if k!=name])).sum())
    for w,name in enumerate(("FL","FR","RL","RR")):
        d["bad5_"+name]=int((z[final,w,0]<=.01).sum())
    out_tables["causes"].append(d)
    clear=ok|False
    geom=masks["geometry"]
    alone=geom&masks["support"]&masks["exclusive"]
    for name,mask in (("geometry",geom),("exclusive",alone),("all",ok),("speed_only",speed_only)):
        seq=ticks(mask)
        spans=seq[:,1]-seq[:,0] if len(seq) else []
        out_tables["durations"].append(dict(id=key,mask=name,n=len(seq),endpoints=int(mask.sum()),
           first=None if not len(seq) else t0[seq[0,0]],last=None if not len(seq) else t0[seq[-1,1]-1],
           best_ms=span(mask),total_ms=mask.sum()*.5,reaches_1001=bool(len(seq) and max(spans)>=1001)))
    for j,(left,right) in enumerate(ticks(~ok&post)):
        if left and ok[left-1]:
            out_tables["gaps"].append(dict(id=key,start=t0[left],end=t0[right-1],n=right-left,
                at_start="+".join(k for k,v in masks.items() if not v[left]),
                missing_wheels=" ".join(w for i,w in enumerate(("FL","FR","RL","RR")) if z[left,i,0]<=.01)))
    for period,start,stop in (("immediate",.05,.075),("launch",.05,.25),("reverse",.25,1.5),
                 ("tail",10,15),("first_release",r["first_H"],r["first_H"]+.2 if r["R"] else None)):
        if start is None or pd.isna(start):
            continue
        i=slice(round(start*2000),round(stop*2000))
        for w in range(4):
            out_tables["wheel_phases"].append(dict(id=key,period=period,start=start,end=stop,wheel=WHEELS[w],
                command=u[K:,w].repeat(100)[i].mean()*RAD_S_PER_UNIT,
                omega=x[i,11+w].mean(),passive_omega=b[i,11+w].mean(),ramp=x[i,23+w].mean(),
                integral=x[i,39+w].mean(),request=x[i,27+w].mean(),limited=x[i,31+w].mean(),
                submitted=x[i,35+w].mean(),passive=b[i,35+w].mean(),min_torque=x[i,35+w].min(),
                negative_ms=(x[i,35+w]<0).sum()*.5,ref_speed=(b[i,7:10]@AX).mean(),
                body_speed=(x[i,7:10]@AX).mean(),angle_change=x[i,15+w][-1]-x[i,15+w][0]))


def audit(root,out):
    details={k:[] for k in ('causes','durations','gaps','wheel_phases')}
    allrows=[]
    agreement=[]
    endpoints=[]
    decisions=[]
    compare=[]
    tables={}
    before={}
    hidden={}
    states={}
    simulations=read(root/"state.json")["stages"]
    for report,batch in STAGES.items():
        if batch not in simulations:
            continue
        path=stage(root,batch)
        configs=[Job(**q) for q in read(path/"registered.json")]
        records=trials(root,report)
        polls=pd.read_csv(path/"polls.csv",float_precision="round_trip")
        dispatched=pd.read_csv(path/"dispatch.csv",float_precision="round_trip")
        observed=np.load(path/"network.npz")
        x0=observed["sensors"]
        x1=observed["inputs"]
        state=observed["hidden"]
        net=None
        if (path/"model.json").exists():
            artifact=read(path/"model.json")
            net=restore(Path(artifact["path"]),artifact["sha"])
            if batch in ("main","repeat"):
                assert artifact["sha"]==finished(root,"freeze")["sha"]
        for job,r in zip(configs,records,strict=True):
            key=job.key
            assert key==r["key"]
            tag=batch+"/"+key
            t=Trace(path,key)
            d,u=actions(path,key)
            stream=dispatched[dispatched.key==key]
            p=polls[polls.vehicle==key]
            frame,x=raw_frames(t,d,u,p)
            sx=float(abs(x-x1[t.i]).max())
            np.testing.assert_array_equal(x0[:,t.i],frame)
            np.testing.assert_array_equal(x1[t.i],x)
            point=read(path/"handoff.json")
            np.testing.assert_array_equal(point["raw"][t.i],t.x[N-1])
            cutoff=p.scheduled_poll_s<=36.85+1.e-10
            assert point["seq"][t.i]==int(cutoff.sum())
            if job.role=="Z" and batch=="zero":
                from cobra_flex.retreat_net import FIELDS
                write(out/"input_example.json",dict(k=737,warmup=[698,737],previous=u[736].tolist(),
                    fields=dict(zip(FIELDS,x[39].tolist())),front_left=d.iloc[K][[
                    "imu_ax","imu_yaw","front_left_encoder_rad_s","front_left_sample_time_s",
                    "front_left_receive_time_s","front_left_age_s","front_left_feedback_valid","front_left_fresh"]].to_dict()))
            tables_clock=dict(key=key,batch=batch,slot=t.i,origin=t.origin,seq=point["seq"][t.i],
                in_flight=int((cutoff&(p.receive_time_s>36.85+1e-10)).sum()),
                warmup_sha=h(x[:40]),initial_endpoint=h(t.x[N-1]),
                last_tick=K-1,first_tick=K,first_endpoint_s=(N+1)/2000,end_s=len(t.x)/2000,
                previous_pending=bool(t.d.request.iloc[K-1]),transmitted_zero=not u[K].any(),
                proposal_at_299=bool(stream.proposal.iloc[-1]),
                inputs=300,decisions_with_window_packet=299,archived_6d_pose="heading and xyz only")
            details.setdefault("handoff",[]).append(tables_clock)
            actual=u[K:,0]<0
            pred=stream.proposal.to_numpy()
            pending=np.r_[False,pred[:-1]]
            blocked=stream.override.to_numpy()|~stream.send_ok.to_numpy()
            legal=pending&~blocked
            assert (stream.pending==np.r_[False,stream.queued_next.to_numpy()[:-1]]).all()
            assert (actual==legal).all() and (stream.actual==actual).all()
            rec=dict(id=tag,polls=len(p),observed=len(d),inputs_max=sx,delay_errors=int((actual!=legal).sum()),
                 overrides=int(stream.override.sum()),denied=int((~stream.send_ok).sum()),out_of_window=pred[-1])
            if job.learned:
                with torch.no_grad():
                    logits,hs=net(torch.tensor(x)[None])
                    proba=logits[0,39:].sigmoid().numpy()
                    diff=abs(proba-stream.p.to_numpy())
                    errs=(proba>.5)!=pred
                    # Run two causal zero-mask shadows, never action providers.
                    shadow=[]
                    for cols in ([2,7,12,17],[0,1],[0,1,2,7,12,17]):
                        masked=x.copy()
                        masked[:,cols]=0.
                        shadow.append(net(torch.tensor(masked)[None])[0][0,39:].sigmoid().numpy())
                    hdiff=abs(hs.numpy()[0,0]-state[-1,t.i]).max()
                    assert not errs.any() and diff.max()<1e-10 and hdiff<1e-10
                rec.update(prob_max=diff.max(),hidden_max=hdiff,mismatches=errs.sum(),first=None,
                           margin=abs(proba-.5).min(),sha=artifact["sha"])
                for j,name in enumerate(("wheel","imu","both")):
                    rec[name+"_mask_delta"]=max(abs(shadow[j]-proba))
                    rec[name+"_mask_flips"]=int(((shadow[j]>.5)!=pred).sum())
                decisions.extend(dict(id=tag,j=j,p=proba[j],online=stream.p.iloc[j],choice=pred[j],
                    sent=actual[j],held_by_test=blocked[j],mask_w=shadow[0][j],mask_i=shadow[1][j],
                    mask_wi=shadow[2][j]) for j in range(300))
            agreement.append(rec)
            if job.role in ("Z","Z2") and batch in ("zero","main"):
                states[batch,job.entry,job.role]=t
            zbatch=batch if batch in ("zero","main") else "main" if batch=="repeat" else "zero"
            zr=states[zbatch,job.entry,"Z"]
            if job.role=="Z" and zbatch==batch:
                dup=Trace(path,Job("Z2",job.entry).key)
                before[zbatch,job.entry]=float(abs(zr.pos[N:]-dup.pos[N:]).max()*1000)
            values=physical(t,u,zr,r,before[zbatch,job.entry])
            endpoints.append(dict(id=tag,**values))
            diagnose(t,u,r,zr,details)
            allrows.append(dict(id=tag,**r))
            tables[tag]=(t,x,actual,pred,stream.p.to_numpy())
        print("independent",batch,len(records),flush=True)

    # Check common histories once per distinct pair of physical branches.
    for left,right in combinations(tables,2):
        t1,x1,a1,p1,q1=tables[left]
        t2,x2,a2,p2,q2=tables[right]
        if left.split("-")[-1][:3]!=right.split("-")[-1][:3]:
            continue
        delta=np.flatnonzero(a1!=a2)
        fork=int(delta[0]) if len(delta) else 300
        diff=np.flatnonzero(p1!=p2)
        prefix=(K+fork)*100
        # The full pre-handoff prefix has already been matched to the same archive.
        for attr in ("x","z","y"):
            assert np.array_equal(getattr(t1,attr)[N:prefix],getattr(t2,attr)[N:prefix]),(left,right,attr)
        np.testing.assert_array_equal(x1[:min(339,40+fork)],x2[:min(339,40+fork)])
        compare.append(dict(left=left,right=right,decision=diff[0] if len(diff) else None,
                      send=fork if fork<300 else None,identical_endpoints=prefix,
                      same_pending_at_decision=bool(fork and np.array_equal(a1[:fork],a2[:fork])),
                      before_tick_equal=True))
    for field,data in details.items():
        csv(out,field,data)
    csv(out,"pairs",compare)
    csv(out,"endpoints",endpoints)
    csv(out,"reconstruction",agreement)
    if decisions:
        csv(out,"policy",decisions)
    csv(out,"all_trials",allrows)
    if "main" in simulations:
        analysis=[]
        for left,right in [("P01_L","P01_T"),("P01_L","P01_L5"),("P01_T","P01_T5"),
                           ("P01_L5","P01_count5"),("P01_T5","P01_count5"),
                           ("P01_L","R2_L"),("P01_L","P06_L"),("P06_L","P06_T"),("R2_L","R2_T"),
                           ("P01_L","P01_L_repeat"),("P06_L","P06_L_repeat")]:
            def lookup(s):
                return tables[("repeat" if s.endswith("_repeat") else "main")+"/O070-"+s.removesuffix("_repeat")]
            u,x,act,prop,q=lookup(left)
            v,y,sent,ask,r=lookup(right)
            def diff(a,b):
                w=np.flatnonzero(a!=b)
                return None if not len(w) else w[0]
            common=diff(act,sent)
            common=300 if common is None else common
            error=abs(q[:common+1]-r[:common+1])
            analysis.append(dict(left=left,right=right,first_decision=diff(prop,ask),first_send=diff(act,sent),
                R_difference=int(sent.sum()-act.sum()),new_R=int((~act&sent).sum()),lost_R=int((act&~sent).sum()),
                warm_max=abs(x[:40]-y[:40]).max(),warm_encoder=np.max(abs(x[:40,2:22:5]-y[:40,2:22:5]))*8,
                warm_imu_ax=np.max(abs(x[:40,0]-y[:40,0]))*9.81,
                delta_p=error.max() if np.isfinite(error).all() else None,
                same_physics=np.array_equal(u.x,v.x) and np.array_equal(u.z,v.z) and np.array_equal(u.y,v.y)))
        csv(out,"contrasts",analysis)
        csv(out,"matrix",[r for r in allrows if r["batch"]=="main" and r["role"] in ("T","Z","L")])
    rec=[r for r in allrows if r["batch"] in ("coarse","vary","refine")]
    report=dict(usable=sum(int(r["usable"]) for r in rec),action_branches=len(rec),
          reason=Counter(r["reason"] for r in rec),eligible=finished(root,"labels")["eligible"],
          fit_status="executed" if "fit" in simulations else "not run: no usable demonstration",
          skipped=read(root/"state.json")["skipped"],external_blind=0,physical_entries=len({r["prefix_sha"] for r in allrows}))
    return dict(**report,vehicles=len(tables),unique_physics=len(set(r["trajectory"] for r in allrows)),
                sensor_frames=1037*len(tables),pairs=len(compare),replayed=len(decisions),endpoints=len(tables)*103700,
                max_error=max((r["prob_max"] for r in agreement if "prob_max" in r),default=None),
                disagreements=sum(r.get("mismatches",0) for r in agreement) if decisions else None)
