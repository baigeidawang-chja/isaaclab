"""Independent stage gates; historical scores are retained, not used as training flags."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

from run_cobra_renew import BAG, stage, finished, read, write, digest
from analyze_cobra_retreat import h,Trace,inputs,contact_gate,a,csv,Job,N,K,WHEELS
from verify_cobra_retreat import AX, check_prefix, authority, load, legacy, score, negatives, pattern
from cobra_flex.renew_score import layers, candidates, counterfactual


class CounterAudit:
    """Independently check count via actual M1 packet integers including this tick."""
    def __init__(self,job,log):
        self.job=job
        self.role=job.role
        self.entry=job.entry
        self.total=np.cumsum(log.M1.to_numpy()<0)
        assert self.total[-1]==job.n

    def propose(self,j,p,n):
        return self.total[j]<self.job.n

    def cover(self,j):
        return self.job.cover(j)

def inspect(root,batch,out):
    old=Path(read(root/"preregistration.json")["old"])
    owner=old if batch in ("zero","coarse","vary","refine","link") else root
    events=[]
    path=stage(owner,batch)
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
        t.auth=authority(t,CounterAudit(job,t.log) if job.role=="count5" else job,acks,pp,grants,t.log,seen)
        tables["permission"].append(dict(key=t.key,**t.auth,denied=int((~t.log.send_ok).sum()),
               handoff=True,pending_out=t.log.queued_next.iloc[-1],prefix_error=err.max()))
        assert t.u.shape==(1037,4) and np.allclose(t.d.t,np.arange(1037)*.05,atol=1e-10,rtol=0)
        assert np.max(abs(t.x[99::100,23:27]-t.u))<1.e-5
        print("aligned",t.key,flush=True)
    for job in jobs:
        t=traces[job.key]
        if batch in ("main","zero","dev","dev2"):
            base,dup=[traces[Job(r,job.entry).key] for r in ("Z","Z2")]
        else:
            zpath=stage(root,"main") if batch in ("repeat","interrupt") else stage(old,"zero")
            base,dup=[Trace(zpath,Job(r,job.entry).key) for r in ("Z","Z2")]
        eps=float(abs(base.pos[N:]-dup.pos[N:]).max()*1000)
        cmd=t.u[K:].repeat(100,axis=0)
        p=t.log
        row,old_metrics,breaks=score(t.x[N:],t.z[N:],t.y[N:],cmd,t.x[N-1],base.x[N:],AX,eps,t.radius,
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
        tables["legacy"].append(dict(key=t.key,**old_metrics))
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
        layers(t,row,base.x[N:],AX,old_metrics,contact_gate,events)
        row["id"]=batch+"/"+t.key
        row["path"]=str(path)
        rows.append(row)
    csv(out,"intervals",events)
    for name,items in tables.items():
        csv(out,name,items)
    csv(out,"trials",rows)
    return rows,traces


def sequence(job):
    return job.sequence or ("R"*job.n).ljust(300,"H")


def supplement(rows,n):
    known=set()
    for path in {r["path"] for r in rows}:
        known.update(sequence(Job(**j)) for j in read(Path(path)/"registered.json"))
    batch=[]
    def add(j):
        if sequence(j) not in known and len(batch)<12:
            known.add(sequence(j))
            batch.append(j.row())
    for d in (-1,1,-2,2):
        add(Job(f"S{n+d:03}",n=n+d))
    for k in (n//3,2*n//3):
        add(Job(f"stop{k}",n=k))
    for d in (0,-1,1):
        for k in (n//3,2*n//3):
            for length in (2,4):
                add(pattern(f"I{k}x{length}to{n+d}",n+d,k,length))
    return batch


def inventory(root,out):
    rows=[]
    for b in ("zero","link","coarse","refine","vary","contact"):
        sub=out/b
        sub.mkdir()
        rr,tt=inspect(root,b,sub)
        if b=="zero":
            negatives(out,next(iter(tt.values())))
        del tt
        if b!="contact":
            rows.extend(rr)
    previous=pd.read_csv(BAG/"audit/all_trials.csv").set_index("id")
    causes=pd.read_csv(BAG/"audit/causes.csv").set_index("id")
    evt=pd.read_csv(BAG.parent/"diagnostics/events.csv")
    comparison=[]
    for r in rows:
        prev=previous.loc[r["id"]]
        c=causes.loc[r["id"]]
        for f in ("usable","contact","contribution","strict","hold","R","trajectory","active","sent_sha","exclusive"):
            assert r[f]==prev[f],(f,r["id"])
        for f in ("over_mm","confirm_s","break_s","clearance_mm"):
            assert pd.isna(prev[f]) if r[f] is None else abs(prev[f]-r[f])<1e-8
        v=evt[evt.id==r["id"]]
        assert (r["interruptions"] or 0)==len(v)
        tail=not any(c["bad5_"+k] for k in ("geometry","exclusive","zero","body","yaw","wheels"))
        comparison.append(dict(id=r["id"],sync_negative_ms=r["simultaneous_ms"],
           support_motion_span_ms=c.simultaneous_ms,load_only=bool(r["contact"] and
           (r["confirm_s"] or 16)<=13 and len(v) and v.up_loss.all()),six=tail,
           six_contact=bool(tail and r["contact"] and not r["reentry"])))
    csv(out,"historical",comparison)
    csv(out,"trials",rows)
    write(out/"rows.json",rows)
    rr=rows[4:]
    rank=candidates(rr)
    csv(out,"ranking",rank)
    counts={key:sum(int(r[key]) for r in rr) for key in ("contribution","exclusive","strict","usable","motion","contact","teacher")}
    return dict(batch=supplement(rr,rank[0]["R"]),preliminary=rank[0]["id"],counts=counts,
          confirmed=sum(r["confirm_s"] is not None for r in rr),
          posthoc={k:sum(t[k] for t in comparison[4:]) for k in ("load_only","six","six_contact")})


def analyze(root,s,out):
    if s=="inventory":
        return inventory(root,out)
    if s=="labels":
        from label_cobra_renew import initial
        return initial(root,out)
    from audit_cobra_renew import review
    return review(root,s,out)
