"""Shadow eligibility only, or a single fixed CPU comparison if both classes exist."""
import csv
import numpy as np
from run_cobra_4hfast import DATA,ROOT,MODELS,sha,read,store,disk

def dataset():
    r=DATA/"cobra_flex_4g1r7/20261221_143955_4G1R7"
    config=read(r/"preregistration.json")
    groups=config["groups"]
    allowed=set(groups["T"]+groups["open"])
    assert not allowed & set(groups["V"]+groups["H"]+groups["D"]+[11300])
    found=set()
    # One nominal real trajectory per open start and road. Earliest A exposure, no D7.
    for batch in range(1,9):
        p=r/f"A{batch:02d}"
        for s in read(p/"vehicles.json"):
            u,task=s["um"],s["road"]
            if s.get("delay",0.) or s.get("phase",0.) or (u,task) in found:
                continue
            assert u in allowed and not s["controlled"]
            found.add((u,task))
            path=p/s["record"]["path"]
            assert sha(path)==s["record"]["sha"]
            with np.load(path,allow_pickle=False) as z:
                x,ref,dx,rx,wire,submitted=[z[f+"_0"] for f in ("x","ref","dx","rx","wire","issued")]
            # No post-intervention examples, no counterfactual failure labels. Start-up omitted.
            valid=rx[:,2:].reshape(-1,4,5)
            now=np.arange(len(x))[:,None]*.05
            received=(valid[:,:,3]>0)&(valid[:,:,1]<=valid[:,:,2])&(valid[:,:,2]<=now+1.e-9)&(now-valid[:,:,1]<=.2)
            clean=np.logical_and.accumulate(submitted<0)
            ok=clean & (wire>0).all(1) & (ref>0) & received.all(1) & (now[:,0]>=4)
            windows=np.lib.stride_tricks.sliding_window_view
            ids=np.flatnonzero(windows(ok,20).all(1)) if len(x)>=20 else np.array([],dtype=int)
            # Label k includes intervals [k,k+20); x[k] was available before dispatch.
            labels=windows(dx<.025*ref,20).all(1)[ids] if len(ids) else np.array([],bool)
            yield dict(start_um=u,road=task,tag=p.name,slot=s["slot"],valid=len(ids),positive=int(labels.sum()),
                       right_censored=int((~clean).sum()),group="validation" if u in groups["T"] else "train"),x,ref,ids,labels
    assert len(found)==5*len(allowed)


def compare(data,dest):
    import torch
    from cobra_flex.axis_gru import load_policy
    torch.set_num_threads(1)
    torch.manual_seed(42)
    net=load_policy(MODELS["Y"],"A")
    features=[]
    for a,x,r,ids,labels in data:
        if not len(ids):
            continue
        with torch.no_grad():
            latent,_=net.estimator(torch.from_numpy(x[:,:42])[None].double())
        features.append((a,np.c_[x[ids,:24],r[ids]],np.c_[latent[0,ids].numpy(),r[ids]],ids,labels))
    for feature,name in [(1,"frame"),(2,"history")]:
        train=[v for v in features if v[0]["group"]=="train"]
        x=torch.as_tensor(np.concatenate([v[feature] for v in train]),dtype=torch.float64)
        y=torch.as_tensor(np.concatenate([v[-1] for v in train]),dtype=torch.float64)
        center=x.mean(0)
        scale=x.std(0).clamp_min(1.e-6)
        model=torch.nn.Linear(x.shape[1],1).double()
        opt=torch.optim.Adam(model.parameters(),lr=.01)
        for _ in range(200):
            z=model((x-center)/scale).flatten()
            loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y,pos_weight=(1-y).sum()/y.sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.save(dict(weights=model.state_dict(),center=center,scale=scale),dest/(name+".pt"))
        for v in features:
            a,_,_,ids,label=v
            x=torch.from_numpy(v[feature]).double()
            with torch.no_grad():
                alert=(model((x-center)/scale).flatten().numpy()>0)
            hits=np.flatnonzero(label&alert)
            a[name+"_miss"]=int((~alert&label).sum())
            a[name+"_fp"]=int((alert&~label).sum())
            a[name+"_lead_s"]=None if not hits.size else .05*(ids[np.argmax(label)]+20-ids[hits[0]])
            a[name+"_dispatch"]=bool(hits.size and a[name+"_lead_s"]>.05)


if __name__=="__main__":
    disk(16<<20)
    dest=ROOT/"shadow"
    dest.mkdir()
    data=list(dataset())
    counts={}
    for split in ("train","validation"):
        rows=[a for a,*_ in data if a["group"]==split]
        counts[split]=dict(cars=len(rows),frames=sum(a["valid"] for a in rows),
                           positives=sum(a["positive"] for a in rows),positive_cars=sum(a["positive"]>0 for a in rows))
    eligible=all(0<r["positives"]<r["frames"] for r in counts.values())
    if eligible:
        compare(data,dest)
    with (dest/"support.csv").open("x") as f:
        keys=list(dict.fromkeys(k for a,*_ in data for k in a))
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(a for a,*_ in data)
    store(dest/"result.json",dict(counts=counts,trained=eligible,direction="not observed",time="k to k+20, preintervention"))
    print(counts,eligible)
