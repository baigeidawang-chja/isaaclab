"""Read-only independent reconstruction of protection and subsequent physical branches."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_retreat import (stage,finished,read,write,digest,h,Trace,packet_trace,inputs,
    contact_gate,a,csv,Job,N,K,wire,WHEELS)
from cobra_flex.retreat_score import score,rank
from cobra_flex.retreat_plan import timing
from cobra_flex.patrol import Receiver
from cobra_flex.coherent_task import Mission
from cobra_flex.retreat_dispatch import Dispatch
from cobra_flex.robust_actor import load
from cobra_flex.settled_actor import load as legacy

AX=a.TANGENT
STAGES={"align":"zero","preflight":"link","edges":"coarse","rank":"refine","labels":"vary",
        "decision":"dev","revise":"repair","review":"dev2","results":"main","audit":"repeat"}


def check_prefix(t,source,ref,job,records):
    q=source[job.entry]
    def compare(key,x,y,atol=0.,step=.0005):
        v=np.abs(np.asarray(x,float)-np.asarray(y,float))
        bad=np.flatnonzero(v.reshape(len(v),-1).max(1)>atol)
        records.append(dict(key=t.key,entry=job.entry,slot=t.i,field=key,reference=ref.key,
            max_difference=v.max(),first_index=bad[0] if len(bad) else None,
            first_s=(bad[0]+(step<.05))*step if len(bad) else None,atol=atol))
        assert not len(bad),(key,t.key,v.max(),bad[0])
    assert len(t.d)==1037 and len(t.x)==103700 and t.k==137
    for b in ("clock","geometry","actuator","source_USD_equal","full_config_equal","iq_valid","timing"):
        assert t.rt[b]==ref.rt[b]
    def surfaces(w):
        root=w.init["roots"][w.i]+"/"
        return {k[len(root):]:v for k,v in w.rt["materials_min"].items() if k.startswith(root)}
    assert surfaces(t)==surfaces(ref) and len(surfaces(t))==7
    compare("settle",t.settle,ref.settle)
    compare("origin",[t.origin],[ref.origin])
    for name in ("settling_yaw.npy","tiles_settling.npy"):
        compare(name,np.load(t.path/name)[:,t.i],np.load(ref.path/name)[:,ref.i])
    for k,i,j in [("xyz",0,3),("wheels",3,7),("velocity_heading",7,11),("speed",11,15),
                  ("angle",15,19),("normal_z",19,23),("ramp",23,27),("request",27,31),
                  ("limited",31,35),("submitted",35,39),("integral",39,43)]:
        compare(k,t.x[:N,i:j],ref.x[:,i:j])
    compare("tiles",t.z[:N],ref.z)
    compare("yaw",t.y[:N],ref.y)
    u=packet_trace(t)
    compare("wire",u[:K],packet_trace(ref),step=.05)
    assert h(t.x[:N])==q["physics"] and h(u[:K])==q["sent"]
    col=[v for v in ref.d if v.startswith(("front_","rear_","imu_")) or v in (
        "t","decision","queued","request","applied","goal","error","nav","velocity","prob")]
    compare("receiver_policy",t.d[col][:K].fillna(-999),ref.d[col].fillna(-999),1e-10,.05)
    assert read(t.path/"timings.json")[t.i]==timing(t.rt["timing"],job.case)
    assert read(t.path/"reports.json")[t.key]==read(ref.path/"reports.json")[ref.key]
    assert t.d.queued.iloc[K]==0 and t.d.request.iloc[K-1]==1 and t.d.applied.iloc[K]==1
    assert (t.d.applied.iloc[137:K]==1).all() and not t.d.edge[:K].any()
    protect=a.stopping(t.key,t.x[:N],t.y[:N],t.pos[:N+1],6.85,N,[],"long")
    assert protect["strict_hold"] and protect["dmin_mm"]>0 and contact_gate(t.x[:N])
    assert not (t.z[:N,2:,1:]>.01).any()
    return u,protect


def authority(t,job,acks,perm,grants,log,seen):
    v=t.path.parent.name+"/"+t.path.name+"/"+t.key
    assert v not in seen
    seen.add(v)
    m=Mission(v,v+"/original")
    pp=perm[perm.vehicle==v].reset_index(drop=True)
    assert len(pp)==K and (pp.tick==np.arange(K)).all()
    for k,z in enumerate(pp.to_dict("records")):
        assert z["p"]==t.d.prob[k] or abs(z["p"]-t.d.prob[k])<1e-12
        act=m.step(k,z["p"],t.d.ref[k]>0,t.d.nav[k],t.frames[k,-1])
        for name,value in act.items():
            if value is None:
                assert pd.isna(z[name])
            elif isinstance(value,(float,np.floating)):
                assert abs(value-z[name])<1e-9
            else:
                assert value==z[name],(name,k)
    assert m.acks==acks[t.key] and m.acks[0]["revoked_s"]==137*.05
    book=Dispatch(m)
    token=book.issue()
    assert grants[t.i]==token
    assert pp.blocked.sum()==(2 if job.entry=="P06" else 0)
    assert pp.request.sum()==(599 if job.entry=="P06" else 601)
    n=0
    for j,row in enumerate(log.itertuples()):
        assert row.j==j and row.k==K+j and row.vehicle==v and row.permit==token["nonce"]
        assert row.proposal==job.propose(j,row.p,n)
        decision=book.tick(row.k,row.proposal,job.cover(j),job.role=="revoke" and j==1)
        for name,value in decision.items():
            assert getattr(row,name)==value
        packet,values=wire(row.actual,t.radius)
        assert all(getattr(row,f)==val for f,val in packet.items())
        np.testing.assert_array_equal(values,t.u[K+j])
        n+=row.actual
    assert len(log)==300 and not log.actual.iloc[0]
    return dict(requests=int(pp.request.sum()),blocks=int(pp.blocked.sum()),ack=token["ack"],
           task=token["task"],nonce=token["nonce"],authority=bool(log.send_ok.all() and log.enqueue_ok.all()))


def inspect(root,batch,out):
    path=stage(root,batch)
    jobs=[Job(**z) for z in read(path/"registered.json")]
    hist=finished(root,"history")
    refs={e:Trace(Path(v["path"]),v["key"]) for e,v in hist["trace"].items() if e in {j.entry for j in jobs}}
    records=[]
    rows=[]
    tables=defaultdict(list)
    seen=set()
    models={}
    traces={}
    pp=pd.read_csv(path/"permissions.csv",float_precision="round_trip")
    log=pd.read_csv(path/"dispatch.csv",float_precision="round_trip")
    grants=read(path/"grants.json")
    acks=read(path/"ack.json")
    sensors=np.load(path/"network.npz")
    history=np.load(path/"history.npz")["packets"]
    allframes=sensors["sensors"]
    allinputs=sensors["inputs"]
    for job in jobs:
        t=Trace(path,job.key)
        traces[job.key]=t
        t.radius=hist["trace"][job.entry]["radius"]
        t.job=job
        try:
            t.u,t.stop=check_prefix(t,hist["trace"],refs[job.entry],job,records)
        finally:
            csv(out,"prefix",records)
        t.log=log[log.key==t.key].reset_index(drop=True)
        t.frames,cache=inputs(t)
        np.testing.assert_array_equal(cache,history[:,t.i])
        np.testing.assert_array_equal(t.frames[:,-1],allframes[:,t.i])
        t.X=np.concatenate([t.frames[:,-1],cache[:,-1,:,0]/8,cache[:,-1,:,1]],1)[698:]
        np.testing.assert_array_equal(t.X,allinputs[t.i])
        if job.network not in models:
            models[job.network]=(legacy(job.network,Path(hist["hu"])) if job.entry=="P06"
                                 else load(job.network,None,Path(hist["robust"])))
        predicted=models[job.network].prob(t.frames[:K],cache[:K])
        err=abs(predicted-t.d.prob[:K].to_numpy())
        assert err.max()<1e-10 and ((predicted>.5)==t.d.decision[:K]).all()
        t.auth=authority(t,job,acks,pp,grants,t.log,seen)
        tables["permission"].append(dict(key=t.key,**t.auth,denied=int((~t.log.send_ok).sum()),
               handoff=True,pending_out=t.log.queued_next.iloc[-1],prefix_error=err.max()))
        assert t.u.shape==(1037,4) and np.allclose(t.d.t,np.arange(1037)*.05,atol=1e-10,rtol=0)
        assert np.max(abs(t.x[99::100,23:27]-t.u))<1.e-5
        print("aligned",t.key,flush=True)
    for job in jobs:
        t=traces[job.key]
        if batch in ("main","zero"):
            base,dup=[traces[Job(r,job.entry).key] for r in ("Z","Z2")]
        else:
            zpath=stage(root,"main" if batch=="repeat" else "zero")
            base,dup=[Trace(zpath,Job(r,job.entry).key) for r in ("Z","Z2")]
        eps=float(abs(base.pos[N:]-dup.pos[N:]).max()*1000)
        cmd=t.u[K:].repeat(100,axis=0)
        p=t.log
        row,old,breaks=score(t.x[N:],t.z[N:],t.y[N:],cmd,t.x[N-1],base.x[N:],AX,eps,t.radius,
            permission=t.auth["authority"],protected=t.stop["strict_hold"],
            external=bool((~p.send_ok).any() or p.override.any()),cover=p.override.sum())
        row.update(batch=batch,key=t.key,entry=job.entry,role=job.role,slot=t.i,**a.contact(t.x[N:,19:23]),
           contact=contact_gate(t.x[N:]),prefix_contact=contact_gate(t.x[:N]),three_way=hist["trace"][job.entry]["paired"],
           confirmation_old=t.stop["confirm_s"],rear_old_mm=t.stop["dmin_mm"],drift_old_mm=t.stop["drift_mm"],
           blocks=t.auth["blocks"],prefix_sha=h(t.x[:N]),command_sha=h(t.u[:K]),
           trajectory=h(t.x),sent_sha=h(t.u),warm_sha=h(t.X[:40]),
           proposed_s=a.onset(p.proposal.to_numpy()),learned=job.learned,
           autonomous=bool(job.learned and not job.override and row["usable"]))
        row["usable"]=bool(row["usable"] and not job.override)
        tables["legacy"].append(dict(key=t.key,**old))
        tables["interruptions"].extend([dict(key=t.key,**b) for b in breaks])
        for i,w in enumerate(WHEELS):
            x=t.x[N:]
            b=base.x[N:]
            tables["protocol"].append(dict(key=t.key,wheel=w,units=t.d[a.IDS[i]].min(),
                ramp_s=a.onset(x[:,23+i]<0,1,a.DT),omega_s=a.onset(x[:,11+i]<0,1,a.DT),
                omega_delta_s=a.onset(x[:,11+i]!=b[:,11+i],1,a.DT),
                torque_delta_s=a.onset(x[:,35+i]!=b[:,35+i],1,a.DT),
                min_omega=x[:,11+i].min(),min_submitted=x[:,35+i].min(),max_submitted=x[:,35+i].max(),
                integral_before=t.x[N-1,39+i],integral_end=x[-1,39+i],submitted_before=t.x[N-1,35+i],
                submitted_end=x[-1,35+i],up_fraction=(t.z[N:,i,0]>.01).mean(),
                strip_fraction=(t.z[N:,i,1]>.01).mean()))
        rows.append(row)
    for name,items in tables.items():
        csv(out,name,items)
    csv(out,"trials",rows)
    return rows,traces

def negatives(out,t):
    """Replay genuine accepted event, then invalidate bindings in isolation."""
    from dataclasses import replace
    from cobra_flex.settled_review import Ledger
    m=Mission("offline-replay","offline-replay/old")
    for k in range(K):
        m.step(k,t.d.prob[k],t.d.ref[k]>0,t.d.nav[k],t.frames[k,-1])
    results=[]
    def verify(case,blocked):
        results.append(dict(case=case,rejected=bool(blocked),source="offline real message replay"))
        assert blocked,case
    ack=m.acks[0]
    test=Dispatch(m)
    verify("no authority",not test.valid(36.85))
    verify("missing receipt",not test.withdraw(None))
    verify("imitation receipt",not test.withdraw(ack.copy()))
    test.issue()
    token=test.p
    verify("repeat event",not test.withdraw(ack))
    for case,vals in dict(wrong_vehicle=dict(vehicle="not me"),wrong_ack=dict(ack="bogus"),
            old_route=dict(task=m.task),other_route=dict(revoked="x"),foreign=dict(source="unknown"),
            direction=dict(direction="forward"),future=dict(start_s=38.),expired=dict(end_s=36.85)).items():
        b=Dispatch(m)
        assert b.withdraw(ack)
        verify(case,not b.book.accept(replace(token,**vals),36.85))
    test.book.active=None
    verify("nonce",not test.book.accept(replace(token,task="other"),36.85))
    b=Dispatch(m)
    b.issue()
    assert b.tick(737,True)["queued_next"]
    denied=b.tick(738,True,revoke=True)
    packet,values=wire(denied["actual"],t.radius)
    verify("cancel in flight",denied["pending"] and not denied["enqueue_ok"] and (values==0).all())
    verify("clock rewind",not b.valid(36.84))
    csv(out,"negative",results)
    return len(results)


def trials(root,s):
    return pd.read_csv(stage(root,s)/"trials.csv").to_dict("records")


def edges(rows):
    clear=[r["R"] for r in rows if r["exclusive"]]
    ok=[r["R"] for r in rows if r["usable"]]
    used={r["R"] for r in rows}
    extra=[]
    if not clear:
        if rows[-1]["net_mm"]>rows[-2]["net_mm"] and rows[-1]["peak_mm"]<2000:
            extra=[112,128,160]
        centers=[96]
    else:
        centers=[min(clear),min(ok) if ok else min(clear)]
    candidates=sorted(set(range(max(1,min(centers)-16),max(centers)+17))-used,
                      key=lambda i:(min(abs(i-v) for v in centers),i))
    batch=[Job("N%03d"%i,n=i) for i in extra+candidates[:16-len(extra)]]
    if clear and not ok:
        batch=batch[:12]+[pattern("S"+str(i),centers[0]+i,centers[0]-4,2) for i in range(4)]
    return [j.row() for j in batch]


def pattern(name,n,after,gap):
    s="R"*after+"H"*gap+"R"*(n-after)
    return Job(name,n=n,sequence=s.ljust(300,"H"),forced=("0"*after+"1"*gap).ljust(300,"0"))


def variations(n):
    # Do not increase reverse duration if continuous schedules have already cleared.
    # Each common stem has only one stop-now comparator, even across two gap lengths.
    batch=[]
    for tag,after,gaps in [("delay",0,[2,6]),("early",n//3,[2,4]),("later",(2*n-1)//3,[2,4]),
                           ("restart",n-6,[2,4]),("restartB",n-12,[2,4])]:
        if after>0:
            batch.append(pattern(tag+"_stop",after,after,0))
        for gap in gaps:
            for k,v in enumerate([n-3,n]):
                batch.append(pattern(f"{tag}{gap}_{k}",v,after,gap))
    assert len({b.sequence for b in batch})==len(batch)==24
    return [b.row() for b in batch]


def analyze(root,s,out):
    if s in STAGES and STAGES[s] in read(root/"state.json")["stages"]:
        rows,traces=inspect(root,STAGES[s],out)
        if s=="align":
            assert not any(r["R"] for r in rows)
            return dict(eps_mm=rows[0]["eps_mm"],negative=negatives(out,next(iter(traces.values()))))
        if s=="preflight":
            assert rows[0]["R"]==8 and rows[0]["first_R"]==.05 and rows[0]["first_H"]==.45
            assert rows[1]["R"]==0 and not rows[1]["permission"]
            d=pd.read_csv(out/"protocol.csv").iloc[:4]
            assert d.omega_delta_s.notna().all() and d.torque_delta_s.notna().all()
            assert (d.ramp_s==.0505).all()
            return dict(negative_check=True)
        if s=="edges":
            return dict(batch=edges(rows))
        if s=="rank":
            order=sorted([r for r in rows+trials(root,"edges") if r["role"].startswith("N")],key=rank)
            csv(out,"ranking",order)
            m=int(order[0]["R"])
            return dict(nstar=m,usable=order[0]["usable"],batch=variations(m))
    from train_cobra_retreat import next_stage
    return next_stage(root,s,out,locals().get("rows"),locals().get("traces"))
