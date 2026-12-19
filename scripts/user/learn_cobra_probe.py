"""Development-only trinary imitation. No holdout frames or long-hold supervision."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

from run_cobra_probe_study import ROOT, ID, read, write, path, stages, digest, now
from dataset_cobra_probe import extract, materialize, counts, legacy
from select_cobra_probe import whole_paths, auxiliary_samples
from learn_cobra_triad import aggregate
from cobra_flex.grid_net import Model, restore
from cobra_flex.adaptive_probe import admissible
from score_cobra_grid import table


def prepare(cfg,out):
    seen=cfg["seen"]
    obs=pd.concat([pd.read_csv(ROOT/("evidence_"+k+".csv")) for k in cfg["signals"]])
    obs=obs[obs.method=="Probe"].drop_duplicates("group").set_index("group").to_dict("index")
    assert all("audit_challenge"+s[1:] in stages() for s in seen if s!="A0")
    for g in obs:
        admissible(g,seen)
    pool=[legacy(cfg["cap"])]
    index=[]
    aux=[]
    from bridge_cobra_probe import pulse_info
    paths=[v for s in cfg["sources"] if s.startswith(("pulse","fix2prev","complete","pilot","trace")) for v in pulse_info(s)]
    if paths:
        table(paths,out/"bridge_arrivals.csv")
    pulse={(v["group"],v["prefix_key"]):v["feedback"] for v in paths}
    for src in cfg["sources"]:
        demos,ledger,extra=extract(src,seen,cfg["cap"],obs,pulse)
        pool.extend(demos)
        index.extend(ledger)
        aux.extend(extra)
    meta=pd.concat(pool,ignore_index=True)
    table(index,out/"ledger.csv")
    table(aux,out/"auxiliary_candidates.csv")
    # Matched release supervision only. The negative must be a real failed
    # non-braking continuation, with the same cap, pending action and onset.
    aids=pd.DataFrame(aux,columns=["group","source","id","road","legacy","cut","parent","cap","stratum","j","k","head","target","prefix_key","arrival"])
    if len(aids):
        paired=aids.groupby(["group","head","j","prefix_key"])["target"].transform("nunique").eq(2)
        aids=aids[paired|aids["head"].eq("brake")].reset_index(drop=True)
    table(aids,out/"auxiliary.csv")
    meta.to_csv(out/"qualified.csv",index=False,na_rep="NA")
    x=materialize(meta,seen,"history")
    chosen,ledger=whole_paths(meta,x,matched_switches=cfg.get("matched_switches",False))
    if cfg.get("paired_short"):
        # Keep a complete one-sided stop as a possible conservative witness,
        # but not an unpaired shortcut to passage. R2's two lone GO paths
        # both generalized to a rear crossing. Retain all excluded evidence.
        has_brake=set(chosen.loc[chosen.road.eq("L"),"group"])
        orphan=ledger.road.eq("S09")&~ledger.group.isin(has_brake)&ledger.selected
        ledger["unpaired_excluded"]=orphan
        ledger.loc[orphan,"selected"]=False
        chosen=chosen[~chosen.road.eq("S09")|chosen.group.isin(has_brake)].reset_index(drop=True)
    table(ledger,out/"paths.csv")
    assert set(chosen.action)=={0,1,2}
    table(chosen,out/"demonstrations.csv")
    by=pd.DataFrame(index).groupby("group").agg(slots=("id","size"),own=("own","sum"),
               fit_eligible=("reason",lambda s:(s=="qualified").sum()))
    by["selected"]=ledger.groupby("group").selected.sum()
    by["aux"]=aids.groupby("group").size()
    by.fillna(0).to_csv(out/"contribution.csv")
    return dict(**counts(chosen),qualified=len(meta),auxiliary=len(aids),cap=cfg["cap"])


def sample_weights(meta,idx,tags):
    # Equal role mass, then equal wait stratum, then equal approach-history
    # mass. No extra vote for thousands of post-stop duplicates.
    t=meta.iloc[idx.numpy()].copy().reset_index(drop=True)
    t["tag"]=tags
    bins=t.groupby("tag").stratum.transform("nunique")
    drives=t.groupby(["tag","stratum"]).group.transform("nunique")
    size=t.groupby(["tag","stratum","group"]).action.transform("size")
    q=1./(bins*drives*size*t.tag.nunique())
    assert abs(q.sum()-1)<1e-8
    return torch.as_tensor(q.values,dtype=torch.float64)


def fit(out,name,recipe,meta,x,aux,xa):
    seed=recipe["seed"]
    kind=recipe["kind"]
    cap=recipe["cap"]
    torch.manual_seed(seed)
    model=Model(x.shape[1],3)
    index,mask,roles,raw=aggregate(x,meta,True)
    model.offset.copy_(x[index].mean(0))
    model.scale.copy_(x[index].std(0,unbiased=False).clamp_min(.02))
    z=((x-model.offset)/model.scale).clamp(-5,5)
    index,mask,roles,ledger=aggregate(z,meta,True)
    train=x[index]
    weights=sample_weights(meta,index,roles)
    ledger["weight"]=0.
    ledger.loc[index.numpy(),"weight"]=weights.numpy()
    ledger["raw_status"]=raw.status
    ledger["unscaled_hash"]=raw.input_hash
    ledger=pd.concat([meta,ledger],axis=1)
    labels=out/(name+"_labels.csv")
    table(ledger,labels)
    phases=[torch.as_tensor(np.where(roles==s)[0]) for s in sorted(set(roles))]
    auxiliary=nn.Linear(64,2,dtype=torch.double)
    heads={}
    if recipe["aux"] and len(aux):
        heads,marks=auxiliary_samples(aux,xa,model)
        heads={i:v for i,v in heads.items() if i in recipe["aux"]}
        marks["enabled"]=marks["head"].map({"release":0,"brake":1}).isin(heads)
        table(marks,out/(name+"_aux.csv"))
    params=list(model.parameters())+(list(auxiliary.parameters()) if heads else [])
    optimizer=torch.optim.AdamW(params,lr=.001,weight_decay=.001)
    start=nn.utils.parameters_to_vector(model.parameters()).detach().clone()
    before=hashlib.sha256(start.numpy().tobytes()).hexdigest()
    curves=[]
    steps=int(recipe["updates"])
    assert 200<=steps<=450
    for t in range(1,steps+1):
        optimizer.zero_grad(set_to_none=True)
        y=model(train)
        ce=y.logsumexp(1)-y.masked_fill(~mask,-torch.inf).logsumexp(1)
        mean=(ce*weights).sum()
        worst=torch.stack([ce[p].max() for p in phases]).mean()
        if recipe.get("tail"):
            # Retain worst-case pressure while reducing the switching of
            # the highest-loss sample from one encounter to another.
            hard=torch.stack([ce[p].topk(min(len(p),recipe["tail"])).values.mean()
                              for p in phases]).mean()
            worst=.25*worst+.75*hard
        loss=.5*(mean+worst)
        rec=dict(step=t,mean=mean.item(),worst=worst.item())
        if recipe.get("hidden_dropout"):
            # Regularize the recent-history variant only. The intact
            # policy always sees all frames and retains its original loss.
            # No input fabrication, noise on packets, or stochastic control.
            probability=recipe["hidden_dropout"]*min(1.,(steps-t)/100.)
            hidden=model.layers[:2](z[index])
            thinned=model.layers[2:4](nn.functional.dropout(hidden,probability))
            other=model.layers[4](nn.functional.dropout(thinned,probability))
            cost=other.logsumexp(1)-other.masked_fill(~mask,-torch.inf).logsumexp(1)
            reg=(cost*weights).sum()
            loss=loss+.4*reg
            rec.update(regularizer=reg.item(),dropout=probability)
        for h,(xh,yh,wh) in heads.items():
            latent=model.layers[:4](((xh-model.offset)/model.scale).clamp(-5,5))
            logits=auxiliary(latent)[:,h]
            cost=nn.functional.binary_cross_entropy_with_logits(logits,yh,weight=wh,reduction="sum")
            rec["aux"+str(h)]=cost.item()
            loss=loss+.2*cost
        loss.backward()
        grad=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        curves.append(dict(**rec,loss=loss.item(),grad=grad.item(),miss=int((~mask.gather(1,y.argmax(1,keepdim=True))).sum())))
    table(curves,out/(name+"_curve.csv"))
    # Export just the three-way policy and fitted normalization.
    dest=out/(name+".pt")
    torch.save(dict(study=ID,kind=kind,seed=seed,width=x.shape[1],outputs=3,cap=cap,
                    step=steps,network=model.state_dict(),label_hash=digest(labels)),dest)
    torch.save(dict(optimizer=optimizer.state_dict(),aux=auxiliary.state_dict()),out/(name+"_state.pt"))
    sha=digest(dest)
    with torch.no_grad():
        loaded=restore(dest,sha)
        scores=loaded(train)
        torch.testing.assert_close(scores,model(train),rtol=0,atol=0)
        miss=~mask.gather(1,scores.argmax(1,keepdim=True)).flatten()
        ledger.loc[index.numpy(),"choice"]=scores.argmax(1).numpy()
        ledger.loc[index.numpy(),"error"]=miss.numpy()
        table(ledger.iloc[index.numpy()],out/(name+"_pred.csv"))
        change=(nn.utils.parameters_to_vector(model.parameters())-start).norm().item()
        assert change>0 and torch.isfinite(scores).all()
    switch=np.isin(roles,["brake","release"])
    row=dict(name=name,kind=kind,seed=seed,cap=cap,initial=before,sha=sha,updates=steps,
             loss=loss.item(),change=change,errors=int(miss.sum()),switches=int(switch.sum()),
             switch_errors=int(miss.numpy()[switch].sum()),rows=len(train),
             conflicts=int(ledger.status.eq("conflict").sum()),aux=str(sorted(heads)))
    print(row,flush=True)
    return row


def execute(stage,out):
    if (ROOT/"candidates.json").exists() or (ROOT/"freeze.json").exists():
        raise PermissionError("Training closed")
    cfg=read(ROOT/(stage+".json"))
    write(out/"recipe.json",cfg)
    if stage.startswith("data"):
        return prepare(cfg,out)
    assert stage.startswith("fit")
    data=path(cfg["source"])
    assert digest(data/"hashes.json")==stages()[cfg["source"]]["seal"]
    for filename in ("demonstrations.csv","recipe.json","auxiliary.csv"):
        assert digest(data/filename)==read(data/"hashes.json")[filename]
    recipe=read(data/"recipe.json")
    meta=pd.read_csv(data/"demonstrations.csv")
    aux=pd.read_csv(data/"auxiliary.csv")
    rows=[]
    for kind in sorted({r["kind"] for r in cfg["models"].values()}):
        x=materialize(meta,recipe["seen"],kind)
        xa=materialize(aux,recipe["seen"],kind) if len(aux) else None
        for name,spec in cfg["models"].items():
            if spec["kind"]==kind:
                assert spec["cap"]==recipe["cap"]
                rows.append(fit(out,name,spec,meta,x,aux,xa))
    table(rows,out/"training.csv")
    return dict(models=rows,samples=len(meta))
