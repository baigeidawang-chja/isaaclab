"""B1-only early predictions and validation-only alarm selection. No policy decision by a label."""
import numpy as np
import torch
from scoring import *
from fit_cobra_4hfast_r1 import KINDS, HEADS, fit, probabilities, restore
from cobra_flex.risk_stop import hold_runs

FIT=ROOT/"fit"


def censor(y,truth,progress,refs):
    bad=(progress<refs*.5) & (np.arange(len(y))>=80)
    y[bad,0]=-1
    y[:80,0]=-1
    if truth["onsets"]:
        y[truth["onsets"][0]:,0]=-1
    if truth["violations"]:
        y[truth["violations"][0]:,:]=-1
    return y


def examples(splits):
    entries=[]
    for p,i,c in slots(splits,["B1"]):
        o,d=load_slot(p,i)
        y,truth=outcome(o,d,AXIS)
        progress=(d["raw"][99::100,:3].astype(float)@AXIS-np.array([q["p"][0] for q in o]))/.05
        refs=np.array([q["original"] for q in o])
        censor(y,truth,progress,refs)
        ids=np.fromiter((q["k"] for q in o),int)
        assert np.all(ids==np.arange(len(o))) and len(o)>=100
        # A current instantaneous shortage cannot be used as an early hit.
        meta=dict(**c,**truth,observed=len(o),valid=(y>=0).sum(0).tolist(),
                  pos=(y==1).sum(0).tolist(),masked=(y<0).sum(0).tolist(),
                  feedback_complete=bool((d["rx"][60:,2:].reshape(-1,4,5)[:,:,3]>0).all()))
        entries.append((meta,torch.from_numpy(points(o,d)),y))
    return entries


def dataset(cars,mean,scale):
    slices=[]
    labels=[]
    weights=[]
    for c,x,y in cars:
        slices.append(((x-mean)/scale).unfold(0,40,1).transpose(1,2))
        y=y[39:]
        labels.append(y)
        w=np.zeros_like(y,dtype=np.float64)
        for j in range(2):
            neg=y[:,j]==0
            if neg.any():
                w[neg,j]=1/neg.sum()
            events=list(hold_runs(y[:,j]==1))
            for lo,hi,_ in events:
                w[lo:hi,j]=1./(hi-lo)/len(events)
        weights.append(w)
    ys=np.concatenate(labels)
    w=np.concatenate(weights)
    for j in range(2):
        for label in [0,1]:
            mask=ys[:,j]==label
            assert mask.any(),"missing class"
            w[mask,j]*=len(ys)/2/w[mask,j].sum()
    active=w.sum(1)>0
    return (torch.cat(slices)[active],torch.FloatTensor(ys[active].clip(0)),
            torch.FloatTensor(w[active]*active.mean()))


def alarm(p,y,j,th):
    # First rising assertion, never relabel a light already on at startup. Censored
    # windows can neither generate a successful detection nor a labelled false alert.
    ix=np.arange(len(y))
    duty=(ix>=60)&(p[:,j]>=th)
    raw=index(duty)
    eligible=(ix>=(80 if j==0 else 60))&(y[:,j]>=0)
    rising=duty & ~np.r_[False,duty[:-1]]
    first=index(rising & eligible)
    positive=bool((y[:,j]==1).any())
    hit=bool(first is not None and y[first,j]==1 and raw==first)
    early=bool(raw is not None and (y[raw,j]==0 or (j==0 and raw<80 and eligible.any())))
    return dict(positive=positive,raw=raw,eligible=first,hit=hit,early=early,
                censored=bool(raw is not None and not early and y[raw,j]<0),
                miss=positive and not hit,fp=not positive and early)


def choose(pred,cars,j):
    # One vote per car. No test tuning. Penalize early alarms on positives as well.
    trials=[]
    for t in np.r_[np.arange(.005,1,.005),1.]:
        a=[alarm(p,y,j,t) for p,(_,_,y) in zip(pred,cars)]
        pos=sum(q["positive"] for q in a)
        neg=len(a)-pos
        assert min(pos,neg)>0
        tp=sum(q["hit"] for q in a)
        fp=sum(q["fp"] for q in a)
        early=sum(q["early"] and q["positive"] for q in a)
        value=tp/pos-fp/neg-.25*early/pos
        trials.append(dict(threshold=float(t),positive=pos,negative=neg,tp=tp,fp=fp,early=early,value=value))
    return max(trials,key=lambda z:(z["value"],-z["fp"],z["tp"],z["threshold"])),trials


def predict(model,params,cars):
    return [probabilities(model,params["mean"],params["scale"],x) for _,x,_ in cars]


def learn():
    torch.set_num_threads(2)
    train=examples(["train","reserve"])
    val=examples(["val"])
    assert set(c["um"] for c,_,_ in val)==set(read(REG)["split"]["val"])
    assert not any(c["clock"]=="T" for c,_,_ in train+val)
    x=torch.cat([v for _,v,_ in train])
    mu,sd=x.mean(0),x.std(0).clamp_min(1e-4)
    tr=dataset(train,mu,sd)
    dev=dataset(val,mu,sd)
    FIT.mkdir()
    write_table(FIT/"index.csv",[c for c,_,_ in train+val])
    traces,scans=[],[]
    for kind in KINDS:
        model,epoch,trace=fit(kind,tr,dev)
        settings=dict(kind=kind,mean=mu,scale=sd,epoch=epoch,weights=model.state_dict())
        v=predict(model,settings,val)
        limits=[]
        for j,head in enumerate(HEADS):
            best,trials=choose(v,val,j)
            print(kind,head,best,flush=True)
            limits.append(best["threshold"])
            scans.extend(dict(kind=kind,head=head,**row) for row in trials)
        settings["threshold"]=limits
        torch.save(settings,FIT/f"{kind}.pt")
        traces.extend(trace)
    write_table(FIT/"loss.csv",traces)
    write_table(FIT/"thresholds.csv",scans)
    store(FIT/"normalization.json",dict(mean=mu.tolist(),scale=sd.tolist(),n_train=len(train),n_val=len(val),
          weights={k:sha(FIT/f"{k}.pt") for k in KINDS},at=stamp()))


def shadow(tag):
    from pairing import groups
    assert tag in ("train","val","test","reserve")
    if tag=="test":
        assert (ROOT/"freeze.json").exists()
    torch.set_num_threads(1)
    epochs=read(FIT/"normalization.json")
    cars=examples([tag])
    pairs=groups(scores())
    rows=[]
    for kind in KINDS:
        assert sha(FIT/f"{kind}.pt")==epochs["weights"][kind]
        model,params=restore(FIT/f"{kind}.pt")
        for (c,x,y),p in zip(cars,predict(model,params,cars)):
            key=c["name"].rsplit("_",1)[0]
            g=pairs[key]
            base=g.get("Y0",{})
            for j,head in enumerate(HEADS):
                threshold=params["threshold"][j]
                a=alarm(p,y,j,threshold)
                times=c[("onsets","violation_start")[j]]
                confirmations=c[("confirm","violations")[j]]
                first=a["raw"]
                start=times[0] if times else None
                confirm=confirmations[0] if confirmations else None
                rows.append(dict(key=key,um=c["um"],group=tag,scene=c["scene"],clock=c["clock"],
                    kind=kind,epoch=params["epoch"],head=head,threshold=threshold,**a,
                    first_score=float(p[first,j]) if first is not None else None,
                    peak=float(np.nanmax(p[60:,j])),onset=start,confirm=confirm,
                    cause=c["causes"] if j else [],last_controllable=None,
                    send_lead_to_confirm=confirm-first-1 if first is not None and confirm is not None else None,
                    n_valid=c["valid"][j],n_pos=c["pos"][j],n_masked=c["masked"][j],
                    y_stop=base.get("stop"),y_move=base.get("chance"),y_zero=base.get("zero"),
                    contact=g["B1"]["contact"],passage=g["B1"]["passage"]))
    write_table(FIT/f"shadow_{tag}.csv",rows)
    write_table(FIT/f"events_{tag}.csv",[c for c,_,_ in cars])
    stats=[]
    for kind in KINDS:
        for head in HEADS:
            for domain in ("seen","transfer"):
                z=[v for v in rows if v["kind"]==kind and v["head"]==head
                   and (v["clock"]=="T")== (domain=="transfer") and v["n_valid"]]
                if z:
                    stats.append(dict(tag=tag,kind=kind,head=head,domain=domain,
                        cars=len(z),origins=len(set(v["um"] for v in z)),
                        **{k:sum(v[k] for v in z) for k in ("positive","hit","miss","fp","early","censored")},
                        startup=sum(v["raw"]==60 for v in z)))
    store(FIT/f"shadow_{tag}.json",stats)
    print(stats)


def execute(stage,tag):
    if stage=="fit":
        return learn()
    if stage=="selector":
        from policy import train_selector
        return train_selector()
    return shadow(tag)
