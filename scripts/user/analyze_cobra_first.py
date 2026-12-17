"""Independent raw trace analysis for 4F-1R. No model sees the physical part of a Trace."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from run_cobra_first import PACKAGE, stage, finished, read, digest, write
from cobra_flex.first_brake import MEDIA, RELEASE, LAGS, routes
import analyze_cobra_risk as a
from analyze_cobra_night import features


def csv(data, name):
    pd.DataFrame(data).to_csv(out/(name+".csv"),index=False,na_rep="NA")


class Trace:
    def __init__(self, path, key):
        self.path,self.key=path,key
        done=read(path/"done.json")
        self.i=i=done["names"].index(key)
        self.d=d=pd.read_csv(path/(key+".csv"))
        assert done["ticks"][i]==len(d)
        self.f=a.reconstruct(d)
        self.settle=np.load(path/"settling.npy",mmap_mode="r")[:,i]
        self.rt=read(path/"runtime.json")
        self.init=read(path/"initial.json")
        self.origin=self.init["origin"][i]
        self.x,self.z,self.y=[a.arrays(path,p,i,100*len(d)) for p in ("raw","tiles","yaw")]
        self.pos=np.r_[self.origin,self.x[:,:3].astype(float)@a.TANGENT]
        self.front=a.onset((self.x[:,3:5]>=.30).any(1),1,a.DT)
        self.rear=a.onset((self.x[:,5:7]>=.30).any(1),1,a.DT)
        self.k=next(iter(np.flatnonzero(d.applied)),None)

    def prefix(self,ref,k):
        n=k*100
        for block in ("settle","origin"):
            np.testing.assert_array_equal(getattr(self,block),getattr(ref,block))
        for block in ("x","y","z"):
            np.testing.assert_array_equal(getattr(self,block)[:n],getattr(ref,block)[:n])
        np.testing.assert_array_equal(self.f[:k],ref.f[:k])
        np.testing.assert_array_equal(a.vec(self.d,"sent")[:k],a.vec(ref.d,"sent")[:k])
        np.testing.assert_array_equal(self.d.applied[:k],ref.d.applied[:k])
        if k<min(len(self.f),len(ref.f)):
            np.testing.assert_array_equal(self.f[k],ref.f[k])

    def diff(self,ref):
        n=min(len(self.x),len(ref.x))
        return {key:a.onset(np.any(self.x[:n,idx]!=ref.x[:n,idx],axis=1),1,a.DT)
                for key,idx in dict(physical=slice(0,43),ramp=slice(23,27),torque=slice(35,39),
                                    response=slice(7,10),omega=slice(11,15)).items()}

    def value(self,ref):
        k=self.k
        self.prefix(ref,k)
        assert (self.d.applied[k:]==1).all()
        n=a.deadline(k)*100
        assert n<=len(self.x) and not self.d.edge[:n//100].any()
        x=self.x[:n]
        stop=a.stopping(self.key,x,self.y,self.pos,k*.05,n,[],"short")
        dif=self.diff(ref)
        rear_support=a.onset((self.z[:n,2:,1]>.01).any(1),1,a.DT)
        supported=(self.z[:n,2:,0]>.01)
        good=bool(stop["dmin_mm"]>0 and rear_support is None and dif["torque"] and dif["response"]
                  and dif["response"]<ref.rear and supported[k*100].all())
        g=(-1 if not good else 1 if stop["strict_hold"] else .25 if stop["confirm_s"] else 0)
        return dict(id=self.key,tick=k-1,cutoff_s=(k-1)/20,queued=k-1,send=k,send_s=k/20,
                    upstream_fraction=supported.all(1).mean(),rear_strip_s=rear_support,G=g,flat=1 if good else -1,
                    contact=a.contact(x[:,19:23]),end_s=n*a.DT,**dif,**stop)


def prior():
    idx=read(PACKAGE/"case_data/raw_index.json")
    assert digest(prev/"state.json")==idx["state"]
    for s,h in idx["hashes"].items():
        assert digest(stage(prev,s)/"hashes.json")==h,s
    assert digest(old/"raw_hashes.json")==read(prev/"preregistration.json")["old_index"]
    paths={str(old.parent/k):v for k,v in read(old/"raw_hashes.json").items() if "/grid/" in k}
    for name in ("start","rules","play_HP","train_HP","stress"):
        p=stage(prev,name)
        for f,h in read(p/"hashes.json").items():
            if name!="train_HP" or f.startswith(("steps_","agent_72")):
                paths[str(p/f)]=h
    for p,h in paths.items():
        if p.endswith("agent_72.pt") and not Path(p).exists():
            continue
        assert digest(Path(p))==h,p
    write(out/"inputs.json",paths)
    hp=stage(prev,"train_HP")
    h=digest(hp/"agent_72.pt") if (hp/"agent_72.pt").exists() else None
    assert h in (None,"231383061e6fd4c96cea946b76ea30c8aa27b4669194a043b6f5591047c84c54")
    base=Trace(start,"O070-B1")
    assert base.front==5.6615 and np.isclose(base.rear,7.2195)
    assert len(base.d)==1500 and not (base.x[:,3:7]>=2.3).all(1).any()
    grid={k:Trace(old/"grid",f"O070-G{k}").value(base) for k in range(116,145)}
    tab=pd.DataFrame(grid.values())
    csv(tab,"grid")
    assert (tab.dmin_mm>0).sum()==27 and tab[tab.strict_hold].send.tolist()==[129,133,137,138]
    long=[]
    for k in (128,129,130,133,137,138):
        tr=Trace(start,f"O070-L{k}")
        tr.prefix(Trace(old/"grid",f"O070-G{k}"),k+120)
        long.append(dict(send=k,**a.stopping(tr.key,tr.x,tr.y,tr.pos,k/20,len(tr.x),[],"long")))
    csv(long,"reference_long")
    assert [v["send"] for v in long if v["strict_hold"]]==[137]
    d=pd.concat([pd.read_csv(p) for p in sorted(hp.glob("steps_*.csv"))],ignore_index=True)
    for col in ["p","p_behavior","logp","decision"]:
        d[col+"_at_decision"]=d[col].shift(32)
    z=d[(d.material=="O070")&d.valid.eq(1)].copy()
    f=z[z.first_zero.eq(1)].copy()
    f["kind"]=np.select([f.eligible,f.window & f.previous_window & f.rear,f.rear],
        ["eligible","cross","rear"],default="early")
    csv(f,"HP_first")
    stats=f.kind.value_counts().to_dict()
    ev=pd.read_csv(stage(prev,"audit")/"train_HP_attempts.csv")
    counts=[len(f),int((ev.eligible_ticks==1).sum()),int(z.confirmation.sum()),int(z.holding.sum()),
            int(z.hold_break.sum()),int(z.loc[z.queued_version>=48,"applied"].sum())]
    hpplay=Trace(stage(prev,"play_HP"),"O070-H+")
    hpplay.prefix(base,1500)
    m=Trace(stage(prev,"rules"),"O070-M10")
    m.prefix(base,m.k)
    zm=a.stopping(m.key,m.x,m.y,m.pos,m.k/20,len(m.x),[],"short")
    seq=[features(pd.read_csv(start/(mat+"-B1.csv"))).m10.to_numpy() for mat in MEDIA]
    high=max(np.nanmax(v[60:]) for v in seq[:2])
    hits={}
    for i,v in enumerate(seq[-1][:144]):
        if i>=60 and v>high+1e-9:
            hits[i+1]=grid[i+1]["hold_breaks"]
            high=v
    summary=dict(ok=True,sha256=h,raw_files=len(paths),front=base.front,rear=base.rear,
        rear_mm=a.clearance(base.x).min(),counts=counts,classification=stats,missing=[k+1 for k in range(1500)
        if base.front<=k/20 and (k+1)/20<base.rear and k+1 not in grid],
        hp_peak=hpplay.d.prob[(hpplay.d.t>=base.front)&(hpplay.d.t<base.rear)].max(),
        hp_requests=int(hpplay.d.request.sum()),M10_send=m.k/20,M10_mm=zm["dmin_mm"],
        M10_breaks=zm["hold_breaks"],M10_hits=hits)
    print(summary)
    assert summary["missing"]==[115] and stats==dict(eligible=37,rear=73,cross=1,early=92)
    write(out/"done.json",summary)


def training_set():
    base=Trace(start,"O070-B1")
    tr=Trace(stage(root,"fill"),"O070-Ref115")
    branch=tr.value(base)
    rows=pd.concat((pd.DataFrame([branch]),pd.read_csv(stage(root,"prior")/"grid.csv")),ignore_index=True)
    assert rows.tick.tolist()==list(range(114,144))
    csv(rows,"consequences")
    records={}
    for m in MEDIA:
        b=base if m=="O070" else Trace(start,m+"-B1")
        limit=int(np.ceil(base.rear*20)) if m=="O070" else len(b.d)
        # Last possible decision in mixed contact may already be too late at actual send.
        frames=b.f[:limit]
        g=np.full(limit,-1.)
        flat=g.copy()
        if m=="O070":
            g[rows.tick]=rows.G
            flat[rows.tick]=rows.flat
        assert np.isfinite(g).all()
        y=(np.arange(limit)/20>=base.front)&(m=="O070")
        records[m]=(frames,g,flat,y.astype(float))
    return records,rows


def train_fit(samples,model,kind,branches,pairs=None):
    import torch
    from cobra_flex.first_policy import features,windows,Net,load_model,first_event,continuation
    risk=model.startswith("Risk")
    torch.manual_seed(42)
    if pairs is None:
        net=Net(kind,risk)
    else:
        net=load_model(stage(root,"fitB"),model[:-1]).train()
        px=features(np.stack([p[0] for p in pairs]),kind)
        delta=torch.tensor([p[1] for p in pairs],dtype=torch.double)
    opt=torch.optim.AdamW(net.parameters(),lr=.003 if pairs is None else .001,weight_decay=.001)
    nsteps=300 if pairs is None else 200
    xs=[]; gs=[]; ys=[]; sizes=[]
    for m,(frames,g,flat,y) in samples.items():
        start_at=0 if risk else 60
        xs.append(features(windows(frames)[start_at:],kind))
        gs.append(torch.tensor((flat if model=="CF-Flat" else g)[start_at:]))
        ys.append(torch.tensor(y[start_at:]))
        sizes.append(len(xs[-1]))
    X=torch.cat(xs)
    logs=[]; dist=[]
    for epoch in range(nsteps+1):
        logits=net(X)
        objective=[]
        for m,l,g,y in zip(MEDIA,logits.split(sizes),gs,ys):
            if risk:
                cost=torch.nn.functional.binary_cross_entropy_with_logits(l,y,reduction="none")
                # Total positive weight 1/2. Negative mass shared equally across the three routes.
                objective.append(-.5*cost[y==0].mean()-(1.5*cost[y>0].mean() if y.any() else 0))
                continue
            empty=-1. if m=="O070" else 1.
            value,survival,mass=first_event(l,g,empty)
            objective.append(value)
            if epoch in (0,nsteps):
                p=l.detach().sigmoid().numpy()
                wait=continuation(p,g.numpy(),empty)
                grad=torch.autograd.grad(value,l,retain_graph=True)[0].detach().numpy()
                theory=survival[:-1].detach().numpy()*p*(1-p)*(g.numpy()-wait)
                np.testing.assert_allclose(grad,theory,atol=2.e-12)
                for j in range(len(p)):
                    dist.append(dict(model=model,epoch=epoch,medium=m,tick=j+60,decision_s=(j+60)/20,
                       send_s=(j+61)/20,p=p[j],survival=float(survival[j].detach()),mass=float(mass[j].detach()),
                       direct=float(g[j]),wait=wait[j],advantage=float(g[j])-wait[j],dU_dlogit=grad[j],
                       no_request_mass=float(survival[-1].detach()),terminal=empty,source="physical"
                       if m=="O070" and j+60 in set(branches.tick) else "logical"))
        preference=(net(px).sigmoid()*delta).mean() if pairs else X.new_zeros(())
        loss=-torch.stack(objective).mean()-.5*preference
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=sum(p.grad.square().sum() for p in net.parameters()).sqrt()
        assert torch.isfinite(grad)
        logs.append(dict(epoch=epoch,loss=loss.item(),grad_norm=grad.item(),preference=preference.item(),
                         **{m:z.item() for m,z in zip(MEDIA,objective)}))
        if epoch<nsteps:
            opt.step()
    torch.save(dict(kind=kind,actor=net.state_dict(),epoch=nsteps,optimizer=opt.state_dict()),out/(model+".pt"))
    csv(logs,model+"_learning")
    if dist:
        csv(dist,model+"_distribution")
    print(model,logs[-1])
    return net.eval()


def diagnostics(samples,models,branches):
    from cobra_flex.first_policy import features as feat,windows
    import torch
    rows=[]; metrics=[]; conflicts=[]
    for m in MEDIA:
        b=Trace(start,m+"-B1")
        hist=windows(b.f)
        t=np.arange(len(b.f))/20
        vals,names=feat(hist,"H","names")
        f=features(b.d)
        table=pd.DataFrame(vals.numpy(),columns=names)
        table["m10"]=f.m10
        table["medium"]=m
        table["time_s"]=t
        for model,net in models.items():
            for mod in (["","mask","shuffle","axle","imu"] if net.kind=="H" else [""]):
                with torch.no_grad():
                    p=net(feat(hist,net.kind,mod)).sigmoid().numpy()
                table[model+("_"+mod if mod else "")]=p
                valid=(t>=3)
                mixed=valid&(t>=b.front)&(t<b.rear)
                hits=valid&(p>.5)
                j=next(iter(np.flatnonzero(hits)),None)
                h=next(iter(np.flatnonzero(mixed&hits)),None)
                span=next((v-u for u,v in a.runs(mixed&hits)),0)
                match=branches[branches.tick==j] if m=="O070" else []
                metrics.append(dict(model=model,ablation=mod or "full",medium=m,peak=p[valid].max(),
                    peak_s=t[np.argmax(np.where(valid,p,-1))],gap=p[valid].max()-.5,
                    front_s=b.front,rear_s=b.rear,pre_peak=p[valid&(t<b.front)].max(),
                    wait_peak=p[~valid].max(),startup_fp=int(hits[(t>=3)&(t<4)].sum()),
                    mixed_peak=p[mixed].max(),first_s=t[j] if j is not None else None,
                    first_mixed_s=t[h] if h is not None else None,
                    first_mixed_lead_s=b.rear-t[h] if h is not None else None,evidence_ticks=span,
                    first_send_s=(j+1)/20 if j is not None else None,
                    first_reference_G=match.iloc[0].G if len(match) else None))
        rows.append(table)
    summary=pd.DataFrame(metrics)
    for _,z in summary.groupby(["model","ablation"]):
        oil=z[z.medium=="O070"].iloc[0]
        summary.loc[z.index,"diagnostic_separation"]=oil.mixed_peak-max(oil.pre_peak,z[z.medium!="O070"].peak.max())
    for kind in ("S","H","raw","quality"):
        neg={}; pos=[]
        for m,(fr,_,_,y) in samples.items():
            for i,v in enumerate(feat(windows(fr),kind).numpy()):
                if y[i]:
                    pos.append((v.tobytes(),i))
                else:
                    neg.setdefault(v.tobytes(),[]).append((m,i))
        for key,i in pos:
            for m,j in neg.get(key,[]):
                conflicts.append(dict(kind=kind,positive=i,negative=j,medium=m))
    csv(pd.DataFrame(conflicts,columns=["kind","positive","negative","medium"]),"conflicts")
    csv(pd.concat(rows,ignore_index=True),"replay")
    csv(summary,"diagnostics")
    print(summary[summary.ablation=="full"][["model","medium","first_s","mixed_peak","pre_peak"]].to_string(index=False))


def fitB():
    samples,rows=training_set()
    models={name:train_fit(samples,name,kind,rows) for name,kind in [
        ("Risk-S","S"),("Risk-raw","raw"),("Risk-H","H"),("Risk-quality","quality"),
        ("CF-H","H"),("CF-S","S"),("CF-Flat","H")]}
    diagnostics(samples,models,rows)
    write(out/"done.json",dict(ok=True,branches=len(rows),models=list(models)))


def suffix_value(tr,send,j):
    x=tr.x
    stop=a.stopping(tr.key,x,tr.y,tr.pos,send/20,len(x),[],"short")
    ok=a.tolerance(x[j:],tr.y[j:],a.TANGENT)
    longest=max([b-a0-1 for a0,b in a.runs(ok)] or [0])*a.DT
    frac=longest/((len(ok)-1)*a.DT)
    strip=a.onset((tr.z[:,2:,1]>.01).any(1),1,a.DT)
    post=tr.pos[j:]
    back=(np.maximum.accumulate(post)-post).max()
    u=-1 if strip is not None or stop["dmin_mm"]<=0 else (
        .35*(stop["confirm_s"] is not None)+.45*frac+.2*(1-min(1.,back/.03)))
    return dict(U=u,margin=stop["dmin_mm"],support=strip,confirm=stop["confirm_s"],
                seconds=longest,frac=frac,rollback=back,breaks=stop["hold_breaks"])


def fitC():
    import torch
    from cobra_flex.first_policy import windows,features as feat
    samples,rows=training_set()
    values=[]; pairs=[]; saved=[]; confirmed=False
    for send in RELEASE:
        z=Trace(old/"grid",f"O070-G{send}")
        for delay in LAGS:
            k=send+delay
            r=Trace(stage(root,"release"),f"O070-Release{send}_{delay}")
            assert len(r.x)==len(z.x)==(send+120)*100 and not r.d.edge.any()
            assert r.k==send and np.array_equal(np.flatnonzero(r.d.applied),np.arange(send,k+1))
            r.prefix(z,k+1)
            j=(k+1)*100
            v=suffix_value(z,send,j)
            w=suffix_value(r,send,j)
            confirmed|=v["confirm"] is not None and v["confirm"]<=k/20
            valid=z.x[:j,5:7].max()<.30 and not (z.z[:j,2:,1]>.01).any()
            delta=v["U"]-w["U"]
            obs=windows(z.f)[k]
            if valid:
                pairs.append((obs,delta))
            saved.append(obs)
            values.append(dict(send=send/20,offset=delay/20,decision_s=k/20,effect_s=(k+1)/20,
               valid=valid,delta=delta,prefix_rows=j,**{"keep_"+a:b for a,b in v.items()},
               **{"release_"+a:b for a,b in w.items()}))
    csv(values,"preferences")
    np.save(out/"pair_windows.npy",saved)
    assert confirmed and pairs
    models={name:train_fit(samples,name,kind,rows,pairs) for name,kind in (("CF-HC","H"),("CF-SC","S"))}
    diagnostics(samples,models,rows)
    for model,net in models.items():
        for row,p in zip(values,net.prob(np.stack(saved))):
            row[model]=p
    csv(values,"pair_response")
    write(out/"done.json",dict(ok=True,pairs=len(pairs),post_confirmation=confirmed,
                               n_positive=sum(d>0 for _,d in pairs),n_negative=sum(d<0 for _,d in pairs)))


def base_for(r):
    return Trace(stage(prev,"stress") if r.material=="O075" else start,
                 r.material+("-B0" if r.direct else "-B1"))


def replay(s,r):
    import verify_cobra_night as verify
    from cobra_flex.first_policy import windows,load_model
    from cobra_flex.night import median_alert
    p=stage(root,s)
    tr=Trace(p,r.key)
    d=tr.d
    base=base_for(r)
    tr.prefix(base,tr.k if tr.k is not None else min(len(base.d),len(d)))
    assert tr.rt["full_config_equal"] and tr.rt["source"]["usd_sha256"]==cfg["usd_sha256"]
    for key in ("timing","clock","geometry","joint_ids","body_ids","actuator","iq_valid"):
        assert tr.rt[key]==base.rt[key]
    def mats(t):
        top=t.init["roots"][t.i]+"/"
        return {k[len(top):]:v for k,v in t.rt["materials_min"].items() if k.startswith(top)}
    assert len(mats(tr))==7 and mats(tr)==mats(base)
    assert np.isfinite(tr.settle).all() and tr.settle.shape==(2000,43)
    np.testing.assert_array_equal(d.queued,d.applied)
    assert d.forced.sum()==int(r.force>=0)
    assert not d.applied.iloc[:61].any()
    err=None
    if r.network:
        src=("trainP" if r.network=="CF-P" else "fitC" if r.network.endswith("C") else "fitB")
        net=load_model(stage(root,src),r.network)
        probs=net.prob(windows(tr.f))
        err=max(abs(d.prob-probs))
        assert err<2e-5
        assert np.array_equal(d.decision,[r.decision(i,v) for i,v in enumerate(probs)])
    else:
        assert np.array_equal(d.decision,[r.decision(i,None) for i in range(len(d))])
    # Reconstruct old descriptive fields strictly offline for the common audited evaluator.
    q=d.copy()
    f=features(d)
    threshold=finished(prev,"history")["threshold"]
    q["score"]=f.axle
    q["r1"],q["rh"]=f.R1,f.RH
    q["m10"]=f.m10
    q["m10_alarm"]=[median_alert(z,threshold) for z in f.to_dict("records")]
    extra={k:[] for k in ("windows","breaks","samples","support","geometry","gaps","progress","near")}
    if r.force>=0 or r.begin>=0:
        # These rows are not threshold decisions. Audit the actual wire and previous request directly.
        a.check(q,tr.x,tr.settle,tr.origin,r.method,tr.rt)
        assert np.isfinite(tr.x).all() and np.isfinite(tr.z).all() and np.isfinite(tr.y).all()
        return tr,base,dict(id=r.key,n=len(tr.x),prob_error=err,manual=True),extra
    summary,x,frames=verify.evaluate_one(r.key,r.method,r.material,tr.x,tr.z,tr.y,q,tr.settle,tr.init,
                                         tr.i,tr.rt,extra,r,threshold)
    assert np.array_equal(frames,tr.f)
    reports=read(p/"reports.json")[r.key]
    rising=np.flatnonzero(np.diff(np.r_[0,d.request])==1)
    assert len(reports)==len(rising)
    for ev,j in zip(reports,rising):
        assert ev["replan_requested"] and ev["stop_requested"] and abs(ev["monotonic_s"]-j/20)<1.e-9
        np.testing.assert_allclose(ev["age_s"],tr.f[j,3:-1:5]*.2)
    summary.update(prob_error=err,manual=False,events=len(reports))
    return tr,base,summary,extra


def timing(tr,base):
    k=tr.k
    diff=tr.diff(base)
    n=min(len(tr.x),len(base.x))
    slower=a.onset((base.x[:n,7:10].astype(float)-tr.x[:n,7:10])@a.TANGENT>1e-7,1,a.DT)
    timely=bool(k and tr.front is not None and tr.front<=(k-1)/20 and base.rear is not None and
                all(t is not None and t<base.rear and (tr.rear is None or t<tr.rear)
                    for t in (k/20,diff["ramp"],diff["torque"],slower)))
    return dict(timely=timely,slower_s=slower,**diff)


def gate():
    rows=[]
    eligible=False
    for s,name in (("playB","CF-H"),("playC","CF-HC")):
        group=[]
        for r in routes(s):
            if r.method!=name:
                continue
            tr,b,row,_=replay(s,r)
            row.update(timing(tr,b))
            group.append(row)
        rows.extend(group)
        eligible|=group[2]["timely"] and all(not r["requests"] for r in group[:2])
    csv(rows,"admission")
    write(out/"done.json",dict(ok=True,eligible=eligible))


def contact_gate(x):
    stats=a.contact(x[:,19:23])
    return bool(stats["contact_min_fraction"]>=.95 and stats["max_no_contact_s"]<=.002
                and stats["both_axles_supported_fraction"]==1.)


def span_details(tr,summary,extra):
    d=tr.d
    k=tr.k
    x=tr.x[:summary["n"]]
    summary.update(margin_rl_mm=a.clearance(x)[0],margin_rr_mm=a.clearance(x)[1])
    if k is None:
        return
    send=k/20
    gaps=np.flatnonzero(~d.applied.values[k:].astype(bool))
    resume=k+int(gaps[0]) if len(gaps) else None
    t=a.onset((d.t.values>send+1.e-8)&(d.velocity.values>0))
    first_release=a.onset((d.t.values>=(k/20-1e-8))&(d.request.values==0))
    check=round(t/a.DT) if t is not None else None
    summary.update(release_decision_s=first_release,zero_end_s=resume/20 if resume else None,
                  positive_s=t,unbroken_packets=resume is None,following_zero=int(d.applied.sum())-1)
    if check and check<len(x):
        for key,j in [("ramp",23),("torque",35)]:
            summary["resumed_"+key+"_s"]=a.onset(
                (abs(x[check:,j:j+4]-x[check-1,j:j+4])>1e-7).any(1),check+1,a.DT)
    if summary["manual"]:
        for label,limit in [("short",min(len(x),a.deadline(k)*100)),("long",len(x))]:
            if label=="long" and limit<=a.deadline(k)*100:
                continue
            v=a.stopping(tr.key,x,tr.y,tr.pos,send,limit,extra["breaks"],label)
            extra["windows"].append(dict(id=tr.key,window=label,end_s=limit*a.DT,**v))
    if summary["medium"]!="O070":
        # A packet does not shorten the normal/stress horizon. Keep the full observation
        # separate from the dangerous-route short and long protection verdicts.
        for value in extra["windows"]+extra["breaks"]:
            value["window"]="observed"
        return
    for win in extra["windows"]:
        limit=round(win["end_s"]/a.DT)
        need=a.deadline(k,win["window"]=="long")*100
        held=resume is None or resume*100>=limit
        strip=(tr.z[:limit,2:,1]>.01).any()
        win["complete"]=limit==need
        win["rear_strip_support"]=strip
        win["continuous_zero"]=held
        win["physical_pass"]=bool(held and win["complete"] and win["strict_hold"] and win["dmin_mm"]>0 and not strip)
        win["autonomous_pass"]=bool(win["physical_pass"] and summary["timely"] and summary["autonomous"])
        if win["confirm_s"] is None:
            win["hold_breaks"]=None
        summary.update({win["window"]+"_"+key:win[key] for key in
             ("complete","hold_status","physical_pass","autonomous_pass","hold_breaks","dmin_mm","confirm_s")})


def hard_negatives():
    from cobra_flex.first_policy import features as feat,load_model,windows
    import torch
    net=load_model(stage(root,"fitC"),"CF-HC")
    neg=[]; labels=[]
    for m in ("D","O080"):
        d=Trace(start,m+"-B1")
        neg.append(windows(d.f))
        labels.extend((m,j) for j in range(len(d.f)))
    nf=np.concatenate(neg)
    negatives=feat(nf)
    ref=net.prob(nf)
    rows=[]; examples=[]
    for k in (128,129,130,133,137,138):
        tr=Trace(start,f"O070-L{k}")
        hist=windows(tr.f)
        p=net.prob(hist)
        for lo,hi in ((0,40),(40,120),(120,600)):
            X=feat(hist[k+lo:k+hi])
            dist=torch.cdist(X,negatives)/X.shape[1]**.5
            for phase,subset in [("wait",np.arange(len(labels))%600<60),
                                 ("startup",np.isin(np.arange(len(labels))%600,np.arange(60,80))),
                                 ("slow",np.isin(np.arange(len(labels))%600,np.arange(80,149)))]:
                masked=dist.numpy().copy()
                masked[:,~subset]=np.inf
                i,j=np.unravel_index(masked.argmin(),masked.shape)
                t=k+i+lo
                rows.append(dict(reference=k,delay_min=lo/20,phase=phase,t=t,m=labels[j][0],tick=labels[j][1],
                                 rmse=masked[i,j],equal=np.array_equal(hist[t],nf[j]),p_stop=p[t],p_normal=ref[j],
                                 p_min=p[k+lo:k+hi].min(),p_mean=p[k+lo:k+hi].mean()))
                examples.append(np.stack((hist[t],nf[j])))
    np.save(out/"closest.npy",examples)
    csv(rows,"closest")


def ppo_stats():
    import torch
    from reset_cobra_night import scan
    from cobra_flex.night_ppo import coverage
    from cobra_flex.first_policy import load_model
    src=stage(root,"trainP")
    raw=pd.concat([pd.read_csv(p) for p in sorted(src.glob("steps_*.csv"))],ignore_index=True)
    assert len(raw)==24*4096 and (raw.offset==0).all() and not raw.explore.any()
    assert np.allclose(raw.p_behavior,raw.p)
    raw["update"]=raw.step//128+1
    raw["queued_p"]=raw.p.shift(32)
    assert (raw.valid==((raw.tick>60)&(raw.ref>0))).all()
    assert (raw[raw.applied.eq(1)].sent==0).all()
    assert not raw.loc[raw.tick<=60,"applied"].any()
    csv(scan(src,raw),"ppo_resets")
    peaks=[]
    carry=np.zeros(32,int)
    for j in range(1,25):
        phys=np.load(src/f"physics_{j:02}.npy",mmap_mode="r")
        data=np.load(src/f"frames_{j:02}.npy",mmap_mode="r")
        assert phys.shape==(12800,32,44) and data.shape==(128,32,23)
        assert np.isfinite(phys).all() and np.isfinite(data).all()
        batch=raw.loc[raw["update"]==j]
        good=a.tolerance(phys[:,:,:43],phys[:,:,43],a.TANGENT).reshape(128,100,32)
        ids=np.arange(1,101)[:,None]
        reset=(batch.first_zero.eq(1)|batch.tick.lt(0)).to_numpy().reshape(128,32)
        for h,mask in zip(good,reset):
            carry[mask]=0
            lengths=ids-np.maximum.accumulate(np.where(h,-carry,ids),axis=0)
            carry=lengths[-1].copy()
            peaks.extend(lengths.max(0))
        rear=phys[:,:,5:7].reshape(128,100,32,2).astype(float).max((1,3)).ravel()
        np.testing.assert_allclose(rear,.30-batch.margin,atol=1.e-7)
        np.testing.assert_allclose(np.exp(batch.logp),np.where(batch.decision,batch.p,1-batch.p),atol=1e-7)
    raw["dwell_peak"]=peaks
    csv(coverage(raw),"ppo_episodes")
    # The serialized policy used in the new process must equal the final optimizer checkpoint.
    net=load_model(src,"CF-P")
    ck=torch.load(src/"agent_24.pt",map_location="cpu",weights_only=False)
    assert ck["parent"]==digest(stage(root,"fitC")/"CF-HC.pt")
    for name,vv in net.state_dict().items():
        assert torch.equal(vv,ck["actor"]["net."+name])
    v=raw[raw.valid==1].copy()
    assert (v.queued_version==(v.step-1)//128).all()
    np.testing.assert_array_equal(v.queued_logp,raw.logp.shift(32)[v.index])
    assert np.array_equal(raw.decision.shift(32)[v.index],v.applied)
    lp=np.log(np.where(v.applied,v.queued_p,1-v.queued_p))
    np.testing.assert_allclose(lp,v.queued_logp,atol=2e-7)
    adv=v.groupby("update").adv
    v["logit_term"]=(v.adv-adv.transform("mean"))/(adv.transform("std")+1e-8)*(v.applied-v.queued_p)
    v["phase"]=np.select([v.first_zero.eq(1),v.applied.eq(1)],["first","repeat"],default="continue")
    csv(v.groupby(["material","update","phase"]).agg(n=("step","size"),mean_adv=("adv","mean"),
        mean_logit=("logit_term","mean"),sum_logit=("logit_term","sum"),entropy=("entropy","mean"),
        confirm=("confirmation","sum"),hold=("holding","sum"),reward=("reward","mean")).reset_index(),"ppo_credit")
    csv(pd.read_csv(src/"updates.csv"),"ppo_updates")


def failures(x):
    z=x[:,19:23]>.01
    fail=[]
    both=z[:,:2].any(1)&z[:,2:].any(1)
    if not both.all():
        fail.append((np.flatnonzero(~both)[0],"axle","unsupported"))
    for j,w in enumerate(a.WHEELS):
        if z[:,j].mean()<.95:
            # Earliest point at which the total window's missing-sample budget was exceeded.
            fail.append((np.flatnonzero(~z[:,j])[len(z)//20],w,"fraction"))
        for u,v in a.runs(~z[:,j]):
            if v-u>4:
                fail.append((u+4,w,"gap"))
                break
    if not fail:
        return {}
    i,w,cause=min(fail)
    return dict(first_contact_failure_s=(i+1)*a.DT,fail_wheel=w,fail_cause=cause)


def invariance(tr,net):
    from cobra_flex.first_policy import windows
    d=tr.d.copy()
    assert len(d)>100
    j=min(len(d)-2,tr.k-1 if tr.k else 117)
    x=windows(tr.f)
    p=net.prob(x[j:j+1])[0]
    for key in ("t",*[c for c in d if c.endswith(("_sample_time_s","_receive_time_s"))]):
        d[key]=d[key]+120
    for key in ("nav","ref","drive","goal","pos","dx","velocity","applied","decision","prob","request"):
        d[key]=np.nan
    d.loc[j+1:,"imu_ax"]=17.
    f=a.reconstruct(d)
    flat=windows(f)
    np.testing.assert_array_equal(flat[j],x[j])
    actual=net.prob(flat[j:j+1])[0]
    multi=net.prob(np.stack([x[-1],x[0],x[j],x[60]]))[2]
    assert max(abs(p-multi),abs(actual-p))<1.e-10
    assert not flat[0,:39].any() and not tr.d.queued.iloc[60]
    return dict(id=tr.key,tick=j,original=p,edited=actual,batch=multi,initial_pad_zero=True,wait_queue_empty=True)


def audit():
    state=read(root/"state.json")
    raw_manifest={}
    for name,v in state["stages"].items():
        folder=stage(root,name)
        assert digest(folder/"hashes.json")==v["seal"]
        for rel,h in read(folder/"hashes.json").items():
            assert digest(folder/rel)==h
            raw_manifest[str(folder/rel)]=h
    write(out/"raw_index.json",raw_manifest)
    oldrows=pd.read_csv(PACKAGE/"case_data/conditions.csv").set_index("id")
    rows=[]; all_extra={}; reports=[]; tests=[]
    for s in ("fill","playB","release","playC","playP","transfer"):
        if s not in state["stages"]:
            continue
        for r in routes(s):
            tr,b,row,extra=replay(s,r)
            if r.network:
                from cobra_flex.first_policy import load_model
                source="trainP" if r.network=="CF-P" else "fitC" if r.network.endswith("C") else "fitB"
                tests.append(invariance(tr,load_model(stage(root,source),r.network)))
            d=tr.d
            key=r.key
            ref=oldrows.loc[b.key]
            row.update(timing(tr,b))
            row.update(stage=s,method=r.method,medium=r.material,base=b.key,latch=r.latch,
                autonomous=not r.latch and not row["manual"],base_qualified=bool(ref.qualified),
                base_contact=bool(ref.contact_ok),end_s=row["n"]*a.DT,raw_prefix=True,
                prefix_ticks=tr.k if tr.k is not None else min(len(d),len(b.d)),
                first_request_s=a.onset(d.request>0),send_s=tr.k/20 if tr.k else None,
                first_center_s=tr.front,rear_center_s=tr.rear,wait_peak=d.prob.iloc[:60].max(),
                peak=d.prob.iloc[60:].max(),first_height_m=tr.settle[0,2],
                initial_z_m=tr.settle[-1,2],initial_pi_max=abs(tr.settle[-1,39:43]).max(),
                forced_packets=d.forced.sum(),first_packet_code=d.M1.iloc[tr.k] if tr.k else None)
            n=row["n"]
            if row["manual"]:
                edge=a.geometry_limit(tr.x)
                if edge:
                    row["n"]=n=min(edge,n)
                row.update(route_lost=bool(d.edge.any()),end_s=n*a.DT,requests=d.request.sum(),
                        contact_ok=contact_gate(tr.x[:n]),full_dmin_mm=a.clearance(tr.x[:n]).min(),
                        zero_ticks=int(d.applied.sum()),**a.contact_stats(key,tr.x[:n],extra["gaps"]))
            else:
                for key0 in ("exit_s","deficit30_m","sustained_s","max_y"):
                    if pd.notna(row[key0]) and pd.notna(ref[key0]):
                        row["delta_"+key0]=row[key0]-ref[key0]
                if r.material in ("D","O080"):
                    row["normal_pass"]=bool(row["all_exited"] and not row["route_lost"] and not row["requests"]
                        and not row["zero_ticks"] and row["near_count"]<=ref.near_count)
            row.update(failures(tr.x[:n]))
            assert row["contact_ok"]==contact_gate(tr.x[:n])==("fail_wheel" not in row)
            if r.latch:
                same=Trace(stage(root,s),key[:-2])
                assert tr.k==same.k
                tr.prefix(same,tr.k+1 if tr.k else len(d))
                if tr.k:
                    assert d.applied.iloc[tr.k:].all()
            events=read(tr.path/"reports.json")[key]
            row["events"]=len(events)
            for event in events:
                reports.append(dict(id=key,**event))
            span_details(tr,row,extra)
            for kind,data in extra.items():
                all_extra.setdefault(kind,[]).extend(data)
            if tr.k:
                row["prior_rear_lead_s"]=b.rear-tr.k/20 if b.rear else None
                row["sensor_cutoff_s"]=(tr.k-1)/20
                row["last_sample_s"]=a.vec(d,"sample_time_s")[tr.k-1].max()
                row["last_rx_s"]=a.vec(d,"receive_time_s")[tr.k-1].max()
                row["rear_mixed_s"]=a.onset(((tr.z[:n,2:,1]>.01)&(tr.z[:n,2:,0]>.01)).any(1),1,a.DT)
                # The timed G series has B1 history. B0 is checked against O070-B0 by replay().
                if r.material=="O070" and not r.direct:
                    refpath=stage(root,"fill") if tr.k==115 else old/"grid"
                    if 115<=tr.k<=144:
                        name="O070-Ref115" if tr.k==115 else f"O070-G{tr.k}"
                        same=Trace(refpath,name)
                        end=min(len(same.d),len(d),round(row["zero_end_s"]*20) if row["zero_end_s"] else 9999)
                        tr.prefix(same,end)
                        row["reference_same_until_s"]=end/20
                j=tr.k*100
                row["positive_before_brake"]=int((d.velocity.iloc[:tr.k]>0).sum())
                row["front_after_send_mm"]=1000*(tr.pos[j:n+1].max()-tr.pos[j])
                row["rear_upstream_first"]=bool((tr.z[j,2:,0]>.01).all())
                for label,when in (("decide",(tr.k-1)/20),("send",tr.k/20),("effect",row["slower_s"])):
                    if when is not None:
                        ix=round(when/a.DT)-1
                        row[label+"_margin_mm"]=1000*(.30-float(tr.x[ix,5:7].max()))
                        for wi,w in enumerate(("RL","RR")):
                            row[label+"_"+w+"_up_N"]=tr.z[ix,wi+2,0]
                if tr.rear is not None:
                    row["own_rear_lead_s"]=tr.rear-tr.k/20
            rows.append(row)
            print(key,row.get("send_s"),row.get("short_hold_status"),row["contact_ok"])
    for k,values in all_extra.items():
        if values:
            csv(values,k)
    csv(reports,"reports")
    csv(tests,"invariance")
    df=pd.DataFrame(rows).set_index("id",drop=False)
    df["qualified"]=[bool(r.contact_ok and not r.route_lost and "D-"+r.method in df.index
        and df.loc["D-"+r.method,"dry_ok"]==True) for r in df.itertuples()]
    df["pair_ok"]=df.qualified & df.base_qualified
    csv(df,"conditions")
    oldrows=oldrows.loc[oldrows.method.isin(["B0","B1","M10","H+","H+-Z"])].reset_index()
    fields=["id","stage","method","medium","first_request_s","send_s","full_dmin_mm","exit_s",
        "requests","zero_ticks","first_center_s","rear_center_s","contact_ok","qualified","pair_ok","route_lost",
        "confirm_s","hold_breaks","short_hold_status","long_hold_status","short_autonomous_pass","long_autonomous_pass",
        "normal_pass","timely","delta_exit_s","delta_deficit30_m","events","autonomous","latch"]
    oldrows["short_hold_status"]=oldrows.hold_status
    oldrows["events"]=oldrows.request_events
    oldrows["autonomous"]=oldrows.method.eq("H+")
    csv(pd.concat([df.assign(source="new"),oldrows.assign(source="previous")],ignore_index=True)[fields+["source"]],"comparison")
    hard_negatives()
    if "trainP" in state["stages"]:
        ppo_stats()
    # Only the designated primary is eligible for optional axle diagnostics.
    primary=df.loc["O070-CF-HC"]
    z=df.loc["O070-CF-HC-Z"]
    c4=bool(primary.timely and primary.unbroken_packets and primary.long_hold_status=="broken"
            and z.long_hold_status=="broken" and df.loc[["D-CF-HC","O080-CF-HC"],"normal_pass"].all())
    write(out/"done.json",dict(ok=True,rows=len(df),max_probability_error=df.prob_error.max(),
        prefix_verified=int(df.raw_prefix.sum()),C4_conditions=c4,qualifying=int(df.pair_ok.sum())))


def figures():
    from plot_cobra_first import plot
    plot(root,out,Trace)


if __name__=="__main__":
    root,step,out=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    cfg=read(root/"preregistration.json")
    prev,old=Path(cfg["old"]),Path(cfg["prior_path"])
    start=stage(prev,"start")
    globals()[step]()
