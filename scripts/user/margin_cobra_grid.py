"""One bounded R2 sensitivity study. No held treatments enter supervision."""
from collections import defaultdict
import datetime as dt
from pathlib import Path
import time

import numpy as np
import pandas as pd

from run_cobra_grid import SPAN, ROOT, read, write, digest, M3, REPO
from run_cobra_night import stage, finished
from cobra_flex.span_plan import A,V,H
from cobra_flex.grid_margin import MarginJob
from train_cobra_span import fit_one, tensors, visible


def check_time():
    start=dt.datetime.fromisoformat(read(ROOT/"extension.json")["margin_start"]).timestamp()
    assert time.time()<start+5400


def neighborhood(viable, k):
    return sum(all(k+j in viable for j in range(-d,d+1)) for d in [1,2])


def candidates(choices):
    # Hidden dispatch alternatives must all have actual evidence for a common decision.
    common=set.intersection(*[{k>0 for k,z in arr.items() if z} for arr in choices.values()])
    if len(common)!=2:
        return next(iter(common)) if common else None
    robust={}
    for a in common:
        robust[a]=min(max(neighborhood({k for k,v in g.items() if v},j)
                          for j,safe in g.items() if safe and (j>0)==a) for g in choices.values())
    return max(robust,key=robust.get) if robust[0]!=robust[1] else None


def prepare_data(idx,out):
    src=stage(SPAN,f"labels_{idx}")
    for name in ["train.npz","masks.csv","provenance.csv","consequences.csv"]:
        assert digest(src/name)==read(src/"hashes.json")[name]
    assert all(int(b.split("_")[1])<=idx for b in finished(SPAN,"labels_"+str(idx))["sources"] if b.startswith("correction_"))
    data=dict(np.load(src/"train.npz"))
    masks=pd.read_csv(src/"masks.csv")
    prov=pd.read_csv(src/"provenance.csv").set_index("id")
    assert set(prov.entry)<={"P01","P06"} and all([int(v) for v in w.split("x")] in A for w in prov.W)
    x,c=tensors(data,"M3")
    groups=defaultdict(list)
    for n,(a,b) in enumerate(zip(x.numpy(),c.numpy())):
        for j,h in enumerate(visible(a,b)):
            if 29<=j<=60:
                groups[h].append((n,j))
    weights=data["weight"].copy()
    allowed=masks[masks.why.isin(["included","alternative_or_tie"])]
    valid=set(zip(allowed.id,allowed.j))
    lines=[]
    by_context=defaultdict(list)
    for ident,z in prov.iterrows():
        by_context[z.entry,z.W].append((ident,z.sent,z.admit))
    for h,g in groups.items():
        if not any(weights[t] for t in g):
            continue
        choices=defaultdict(dict)
        for n,j in g:
            rec=prov.loc[data["id"][n]]
            for ident,bits,ok in by_context[rec.entry,rec.W]:
                if bits[:j]!=rec.sent[:j]:
                    continue
                tail=bits[j+1:]
                if "HR" in tail:
                    continue
                count=tail.count("R")
                hidden=bits[j]
                choices[hidden][count]=choices[hidden].get(count,False) or bool(ok)
        if not choices or not all({v>0 for v in z}=={False,True} for z in choices.values()):
            continue
        a=candidates(choices)
        if a is None:
            continue
        usable=[t for t in g if data["target"][t]==a and (data["id"][t[0]],t[1]) in valid]
        if not usable:
            continue
        original={int(data["target"][t]) for t in g if weights[t]}
        if original=={int(a)}:
            continue
        for t in g:
            weights[t]=0.
        weights[usable[0]]=2. if len(choices)>1 else .5
        lines.append(dict(round=idx,j=j,history=h.hex(),id=data["id"][usable[0][0]],old=str(sorted(original)),
                          common_action=int(a),evidence=str(dict(choices))))
    pd.DataFrame(lines).to_csv(out/"changes.csv",index=False)
    np.savez_compressed(out/"train.npz",**dict(data,weight=weights))
    return len(lines)


def prepare_margin(out):
    p=REPO/"agent/results/cobra_flex"/SPAN.name/"case_data"
    conflicts=pd.read_csv(p/"audit/conflicts.csv")
    conflicts[(conflicts.kind=="M3")&(conflicts.j==51)].to_csv(out/"conflicts.csv",index=False)
    c=pd.read_csv(p/"labels_5/consequences.csv")
    c[(c.entry=="P06")&(c.window=="(35, 3)")&c.i.between(50,54)].to_csv(out/"hidden.csv",index=False)
    assert all(32!=s for s,d in A+V+H)
    counts=[]
    for i in range(6):
        sub=out/str(i)
        sub.mkdir()
        counts.append(prepare_data(i,sub))
    print("changes",counts,flush=True)
    assert sum(counts)>0
    init=dict.fromkeys([42,43,44])
    for i in range(6):
        for seed in init:
            check_time()
            init[seed]=fit_one(out/str(i),"M3",seed,init[seed],i)
    return dict(changed=counts,models=list(init.values()))


def jobs():
    from analyze_cobra_grid import result
    models=read(result("margin_fit")/"done.json")["models"]
    tests=[("P01",0,0),("P06",0,0),("R2",0,0),("P01",21,5),("P06",35,3)]
    tests.extend((e,32,3) for e in ("P01","P06","R2"))
    jobs=[]
    for entry,s,d in tests:
        for model in models:
            jobs.append(MarginJob(entry,"M3",s,d,model=model["model"],sha=model["sha"],seed=model["seed"],tag="margin"))
        jobs.extend([MarginJob(entry,"M3",s,d,model=str(M3),sha=digest(M3)),
                     MarginJob(entry,"C",s,d,n=50),MarginJob(entry,"T",s,d,n=53),
                     MarginJob(entry,"Odo",s,d,threshold=.11579163057292605,tag="75")])
    assert len({j.key for j in jobs})==len(jobs)
    return jobs


def original_seeds():
    rows=[]
    for m in finished(SPAN,"seeds")["models"]:
        assert digest(Path(m["model"]))==m["sha"] and m["seed"] in (43,44)
        for entry,s in (("P06",35),("P01",32),("P06",32),("R2",32)):
            rows.append(MarginJob(entry,"M3",s,3,seed=m["seed"],model=m["model"],sha=m["sha"]))
    assert len(rows)==8
    return rows


def recovery_summary(out,extra):
    from analyze_cobra_grid import result
    old=stage(SPAN,"score_final_g")
    assert digest(old/"trials.csv")==read(old/"hashes.json")["trials.csv"]
    original=pd.read_csv(old/"trials.csv")
    original=original[(original.kind=="M3")&original.seed.isin((43,44))]
    assert len(original)==8
    all_rows=pd.concat([pd.read_csv(result("margin_check")/"trials.csv"),pd.DataFrame(extra),original])
    all_rows["method"]=all_rows.key.str.split("_").str[1]
    all_rows["source"]=np.where(all_rows.batch=="final_g","R2","4G0")
    all_rows["valid_over_mm"]=all_rows.over_mm.where(all_rows.clear_end&~all_rows.reentry)
    all_rows.to_csv(out/"regression.csv",index=False,na_rep="NA")
    assert (all_rows.groupby("method").size()==8).all()
    pairs=[]
    for seed in [42,43,44]:
        for (entry,s,d),g in all_rows[(all_rows.kind=="M3")&(all_rows.seed==seed)].groupby(["entry","s","d"]):
            assert len(g)==2 and g.prefix_sha.nunique()==1 and g.warm_sha.nunique()==1
            orig=g[g.tag!="margin"].iloc[0]
            changed=g[g.tag=="margin"].iloc[0]
            pairs.append(dict(seed=seed,entry=entry,s=s,d=d,original=orig.key,original_batch=orig.batch,
                              new=changed.key,before=orig.MC,after=changed.MC,
                              R_before=orig.R,R_after=changed.R,same=orig.trajectory==changed.trajectory))
    assert len(pairs)==24
    pd.DataFrame(pairs).to_csv(out/"paired_seeds.csv",index=False)
    source=stage(SPAN,"labels_5")
    trials=pd.read_csv(source/"provenance.csv")
    known=trials[(trials.entry=="P06")&(trials.W=="35x3")]
    prefix=known[known.id=="correction_2/O070-P06_Sampler2p8_W35x3"].sent.item()[:51]
    measured=[]
    for r in known[known.sent.str[:51]==prefix].itertuples():
        part,key=r.id.split("/")
        origin=stage(SPAN,"score_"+part)
        assert digest(origin/"trials.csv")==read(origin/"hashes.json")["trials.csv"]
        info=pd.read_csv(origin/"trials.csv").set_index("key").loc[key]
        assert info.MC==r.MC
        tail=r.sent[52:]
        measured.append(dict(id=r.id,pending=r.sent[51],choice=r.sent[52],single_switch="HR" not in tail,
            extra_R=tail.count("R"),MC=r.MC,eligible=r.admit,clear=info.clear_end,reentry=info.reentry,
            margin_mm=info.clearance_mm,over_mm=info.over_mm if info.clear_end and not info.reentry else None,
            confirm=info.motion_confirm,break_s=info.motion_break,peak_w=info.break_rad_s if "break_rad_s" in info else None,
            motion_reason=info.motion_reason))
    pd.DataFrame(measured).to_csv(out/"hidden_outcomes.csv",index=False,na_rep="NA")


def process_margin(s,out):
    check_time()
    if s=="margin_fit":
        return prepare_margin(out)
    if s in ("margin_check","margin_compare"):
        from verify_cobra_span import inspect
        rows=inspect(ROOT,"margin4G" if s=="margin_check" else "marginSeeds",out,reference_root=SPAN,job_type=MarginJob)
        if s=="margin_compare":
            recovery_summary(out,rows)
        return dict(n=len(rows),ok=sum(r["MC"] for r in rows))
    raise ValueError(s)
