"""Independent stage gates; historical scores are retained, not used as training flags."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

from run_cobra_span import BAG, stage, finished, read, write, digest
from analyze_cobra_retreat import h,Trace,inputs,contact_gate,a,csv,N,K,WHEELS
from verify_cobra_retreat import AX, check_prefix, authority, load, legacy, score, negatives, pattern
from cobra_flex.renew_score import layers, candidates, counterfactual


from cobra_flex.span_plan import Job
from cobra_flex.protocol import RAD_S_PER_UNIT
from audit_cobra_retreat import actions,raw_frames
from audit_cobra_renew import independent
import hashlib


class Review:
    """Reconstruct cumulative executed R from wire integers, never use queued count."""
    def __init__(self,job,log):
        self.job=job
        self.role=job.role
        self.entry=job.entry
        self.cover=job.cover
        self.total=np.cumsum(log.M1.to_numpy()<0)
        self.odo=log.odo.to_numpy()
        if job.kind=="C":
            assert self.total[-1]==job.n

    def propose(self,j,p,n):
        return self.job.propose(j,p,self.total[j],self.odo[j])


def prefix_chain(t):
    """Digests just before each potential send, including received sensor, excluding test override."""
    state=hashlib.sha256()
    chain=[]
    for j in range(300):
        state.update(t.X[39+j].tobytes())
        chain.append(state.hexdigest())
        segment=slice(N+j*100,N+j*100+100)
        for b in (t.x,t.z,t.y):
            state.update(b[segment].tobytes())
    return chain


def detail(t,row):
    job=t.job
    s,d=job.s,job.d
    p=t.log
    x=t.x[N:]
    sent=p.actual.to_numpy()
    j=np.flatnonzero(sent)
    z=s+d
    rest=j[j>=z]
    first=int(rest[0]) if len(rest) else None
    b=row["motion_break"]
    extra={}
    if b:
        v=x[round(b*2000)-1,11:15]
        extra.update(break_wheel=WHEELS[int(abs(v).argmax())],break_rad_s=max(abs(v)),break_excess=max(0.,max(abs(v))-.2))
    assert np.array_equal(p.window,[job.cover(i) for i in range(300)])
    risky=not row["permission"] or not row["safe"] or row["hazard"] or not p.send_ok.all()
    row.update(kind=job.kind,seed=job.seed,tag=job.tag,s=s,d=d,planned=job.n,threshold=job.threshold,
          sha=job.sha,hits=int(p.override.sum()),full_hit=bool(d and p.override.sum()==d),
          resume_j=first if d else None,consecutive_R=int(np.logical_and.accumulate(sent[first:]).sum()) if d and len(rest) else 0,
          first_aware_send=s+2 if d else None,first_release_aware=z+2 if d else None,
          zero_j=int(j[-1]+1) if len(j) and j[-1]<299 else None,
          closest_mm=1000*(.30-x[:,3:7].max(1).min()),excluded=bool(risky),
          MC=bool(row["motion"] and row["contact"] and not risky),
          autonomous_motion=bool(job.learned and row["motion"] and not d and not risky),
          gap_ticks=np.flatnonzero((x[:,19:23]<=.01).any(1).reshape(300,-1).any(1)).tolist(),**extra)


def inspect(root,batch,out,*,reference_root=None,job_type=Job):
    reference_root=reference_root or root
    old=Path(read(reference_root/"preregistration.json")["old"])
    owner=root
    events=[]
    path=stage(owner,batch)
    jobs=[job_type(**z) for z in read(path/"registered.json")]
    hist=finished(reference_root,"history")
    refs={e:Trace(Path(v["path"]),v["key"]) for e,v in hist["trace"].items() if e in {j.entry for j in jobs}}
    records=[]
    rows=[]
    tables=defaultdict(list)
    seen=set()
    models={}
    zeros={}
    chains={}
    polls=pd.read_csv(path/'polls.csv',float_precision='round_trip')
    pp=pd.read_csv(path/"permissions.csv",float_precision="round_trip")
    log=pd.read_csv(path/"dispatch.csv",float_precision="round_trip")
    grants=read(path/"grants.json")
    acks=read(path/"ack.json")
    sensors=np.load(path/"network.npz")
    history=np.load(path/"history.npz")["packets"]
    allframes=sensors["sensors"]
    allinputs=sensors['inputs']
    hidden=sensors['hidden']
    for job in jobs:
        t=Trace(path,job.key)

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
        t.auth=authority(t,Review(job,t.log),acks,pp,grants,t.log,seen)
        tables["permission"].append(dict(key=t.key,**t.auth,denied=int((~t.log.send_ok).sum()),
               handoff=True,pending_out=t.log.queued_next.iloc[-1],prefix_error=err.max()))
        assert t.u.shape==(1037,4) and np.allclose(t.d.t,np.arange(1037)*.05,atol=1e-10,rtol=0)
        assert np.max(abs(t.x[99::100,23:27]-t.u))<1.e-5
        print("aligned",t.key,flush=True)
        if job.entry not in zeros:
            zeros[job.entry]=[Trace(stage(old,"main"),"O070-"+job.entry+"_"+r) for r in ("Z","Z2")]
        base,dup=zeros[job.entry]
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
        detail(t,row)
        d,u=actions(path,t.key)
        f,check=raw_frames(t,d,u,polls[polls.vehicle==t.key])
        np.testing.assert_array_equal(check,t.X)
        np.testing.assert_array_equal(f,allframes[:,t.i])
        eq=independent(t,u,base,row)
        assert eq["motion"]==row["motion"]
        chains[t.key]=prefix_chain(t)
        if job.learned or job.kind=="Odo":
            from train_cobra_span import replay
            full=np.c_[f,np.vstack([np.zeros((1,4)),u[:-1]])*RAD_S_PER_UNIT/8,
                       np.vstack([np.zeros((1,4)),np.ones((len(f)-1,4))])]
            tables["replay"].append(replay(t,full,hidden[:,t.i]))
        rows.append(row)
    csv(out,"intervals",events)
    for name,items in tables.items():
        csv(out,name,items)
    csv(out,"trials",rows)
    write(out/'prefix_hash.json',chains)
    return rows
