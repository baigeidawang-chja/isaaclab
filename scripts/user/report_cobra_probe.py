"""Build review tables from closed per-batch scores; never use held results to fit."""
from pathlib import Path
from functools import lru_cache
import shutil
import sys
import numpy as np
import pandas as pd

from run_cobra_probe_study import ROOT, PACK, ID, read, path, digest, write, stages, GROUPS, DEV, now
from round_cobra_probe import read_stages, groups, ROADS
from rank_cobra_probe import pair_rows


def save(df,out,name):
    out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/(name+".csv"),index=False,na_rep="NA",float_format="%.12g")


def autonomous(names):
    d=read_stages(*names)
    return d.loc[(d.teacher==0)&~d.task]


def summarize(df,label,expected):
    pairs=pair_rows(df)
    rows=[]
    for method,x in pairs.groupby("method"):
        assert set(x.group).issubset(expected)
        r=dict(method=method,cohort=label,expected=len(expected),measured=len(x),
               missing=" ".join(q for q in expected if q not in x.group),weight=x.weight.iloc[0])
        for k in ("J","active","j_behavior","four","long","short","L_stop","crossing","rear_loss",
                  "redrive","L_behavior","stop_D","stop_S05","stop_S09","limit_D","limit_S05","limit_S09"):
            r[k]=int(x[k].sum()) if x[k].notna().any() else None
            r[k+"_n"]=int(x[k].notna().sum())
        for road in ("D","S05","S09"):
            r["time_"+road+"_mean"]=x["time_"+road].mean()
        r.update(min_mm=x.margin.min(),J_ids=" ".join(x.loc[x.J,"group"]),
                 breached=" ".join(x.loc[x.crossing,"group"]))
        rows.append(r)
    pairs.insert(0,"cohort",label)
    return pd.DataFrame(rows),pairs


def changes(a,b):
    if a and b:
        return "retained"
    if a:
        return "regressed"
    return "repaired" if b else "unresolved"


def rolling(n,out):
    cfg={1:[("test1a","R1M1","R1M2"),("repairtest","Repair","RepairAux")],
         2:[("test2a","R2M1","R2M2"),("fix2test","FixM1","FixM2")],
         3:[("test3a","R3M1","R3M2"),("fix3test","Tail1","Tail2")]}
    rows=[]
    scores=[]
    for i in range(1,n+1):
        stage=f"challenge{i}"
        entrant="F0" if i==1 else read(ROOT/f"entry{i}.json")["entrant"]
        history=cfg.get(i,[(f"test{i}a",f"R{i}M1",f"R{i}M2")])
        targets=groups(f"R{i}")
        def get(name,policy):
            raw=autonomous([name])
            s=raw[raw.method.eq(policy)&raw.group.isin(targets)]
            df=pair_rows(s).set_index("group")
            assert set(df.index)==set(targets)
            return df
        unseen=get(stage,entrant)
        for branch in (1,2):
            previous=unseen
            source=stage
            before=entrant
            for version,last in enumerate(history):
                current=get(last[0],last[branch])
                for g,r in current.iterrows():
                    p=previous.loc[g]
                    rows.append(dict(round=i,version=version+1,recipe=f"M{branch}",
                        group=g,offset_mm=GROUPS[g]["offset"]*1000,source=source,old=before,
                        stage=last[0],new=r.method,old_sha=p.weight,new_sha=r.weight,
                        first=bool(unseen.loc[g,"J"]),previous=p.J,J=r.J,active=r.active,
                        change=changes(p.J,r.J),from_unseen=changes(unseen.loc[g,"J"],r.J),
                        old_pass=p.short,new_pass=r.short,old_short_stop=p.long,new_short_stop=r.long,
                        old_redrive=p.redrive,new_redrive=r.redrive,old_cross=p.crossing,new_cross=r.crossing,
                        margin=r.margin,old_margin=p.margin))
                previous=current
                source,before=last[0],last[branch]
        for pos,methods in enumerate([(stage,entrant),*history]):
            for m in methods[1:]:
                df=get(methods[0],m)
                scores.append(dict(round=i,stage=methods[0],version=pos,method=m,n=len(targets),
                            J=int(df.J.sum()),J_active=int(df.active.sum()),L_over=int(df.crossing.sum()),
                            L_stop_C=int(df.long.sum()),L_redrive=int(df.redrive.sum()),S09=int(df.short.sum())))
    save(pd.DataFrame(rows),out,"changes")
    save(pd.DataFrame(scores),out,"rounds")
    return pd.DataFrame(scores)


def approved(stem):
    x=read(ROOT/(stem+".json"))
    return [g for g in x.get("seen",[]) if g.startswith("R")]


def train_index(out):
    fits=[]
    selected=[]
    auxiliary=[]
    ledgers=[]
    entries=stages()
    for name in entries:
        if not name.startswith("fit") or name=="fitanchor":
            continue
        folder=path(name)
        d=read(folder/"recipe.json")["source"]
        log=pd.read_csv(folder/"training.csv")
        log.insert(0,"run",name)
        log["dataset"]=d
        log["weights"]=[str(folder/(n+".pt")) for n in log.name]
        assert all(digest(Path(r.weights))==r.sha for r in log.itertuples())
        fits.append(log)
        for model in log.name:
            p=folder/(model+"_aux.csv")
            if not p.exists():
                continue
            y=pd.read_csv(p)
            unit=y.groupby(["head","target","status"]).agg(rows=("id","size"),contexts=("group","nunique"))
            auxiliary.append(unit.reset_index().assign(run=name,model=model))
    for name in entries:
        if not name.startswith("data"):
            continue
        d=path(name)
        p=pd.read_csv(d/"paths.csv")
        p["dataset"]=name
        selected.append(p)
        raw=pd.read_csv(d/"ledger.csv")
        m=raw.groupby("group").agg(collected=("id","size"),own=("own","sum"),
            admitted=("reason",lambda v:(v=="qualified").sum()))
        selected_paths=p[p.selected]
        for g in dict.fromkeys(p.group.tolist()+m.index.tolist()):
            roads=selected_paths.loc[selected_paths.group.eq(g),"road"].tolist()
            ledgers.append(dict(dataset=name,group=g,split=GROUPS[g]["split"],
                   offset=GROUPS[g]["offset"],delay=GROUPS[g]["delay"],phase=GROUPS[g]["phase"],
                   collected=m.loc[g,"collected"] if g in m.index else None,
                   own=m.loc[g,"own"] if g in m.index else None,qualified=m.loc[g,"admitted"] if g in m.index else None,
                   trajectories=len(roads),roads=" ".join(roads),matched={"L","S09"}.issubset(roads)))
    save(pd.concat(fits,ignore_index=True),out,"models")
    save(pd.concat(selected,ignore_index=True),out,"paths")
    save(pd.DataFrame(ledgers),out,"groups")
    if auxiliary:
        save(pd.concat(auxiliary,ignore_index=True),out,"auxiliary")


def final_trials():
    cfg=read(ROOT/"freeze.json")
    assert all("audit_"+s in stages() for s in cfg["batches"])
    # Re-test of V in the independent process belongs in its own receipt.
    samples=read_stages("test5a","regress5b","finalA","test1a","validation",*cfg["batches"])
    keep=~samples.stage.isin(["test5a","test1a","regress5b"])|samples.group.isin(["A","Am","Ap","Ad"])
    keep&=(samples.stage!="test1a")|(samples.method=="B1")
    keep&=(samples.stage!="reload")|samples.task
    df=samples[keep].copy()
    df["raw_name"]=df.method
    df["method"]=df.method.replace({"R5M1":"M1","R5M2":"M2"})
    df["split"]=df.group.map(lambda g:GROUPS[g]["split"])
    df["offset_mm"]=df.group.map(lambda g:1000*GROUPS[g]["offset"])
    df["delay_ms"]=df.group.map(lambda g:1000*GROUPS[g]["delay"])
    assert not df.teacher.any() and not df.duplicated(["group","road","method"]).any()
    for name,x in df.groupby("method"):
        if x.weight.notna().any():
            assert x.weight.eq(digest(Path(cfg["arms"][name]["model"]))).all()
    return df


def compare(df,out):
    results=[]
    detail=[]
    q=df[df.road.isin(ROADS)]
    for split,x in q.groupby("split"):
        cases=[g for g,v in GROUPS.items() if v["split"]==split]
        scores,pairs=summarize(x,split,cases)
        results.append(scores)
        detail.append(pairs)
    scores=pd.concat(results,ignore_index=True)
    detail=pd.concat(detail,ignore_index=True)
    save(scores,out,"totals")
    save(detail,out,"pairs")
    save(df,out,"vehicles")
    save(df[df.road.isin(["S07","P"])],out,"extra_roads")
    stopped=df[df.road.eq("L")]
    index=["stage","slot","id","method","split","group","weight","task","send"]
    save(stopped[index+["own","behavior","front","low_rear","margin_mm"]+
                 [c for c in df.columns if c.startswith("ind_")]],out,"short")
    hold=stopped[index+["redrives","denied"]+[c for c in df.columns if c.startswith("hold_")]].copy()
    hold["tested"]=hold.send.notna()&hold.hold_complete.eq(True)
    save(hold,out,"long")
    winner=read(ROOT/"freeze.json")["winner"]
    diff=[]
    for g,part in detail.groupby("group"):
        lookup=part.set_index("method")
        if winner not in lookup.index:
            continue
        b=lookup.loc[winner]
        for method,a in lookup.iterrows():
            if method==winner or a.task:
                continue
            diff.append(dict(group=g,split=b.cohort,method=method,winner=winner,
                  other_J=a.J,new_J=b.J,change=changes(a.J,b.J),lost_short=a.short and not b.short,
                  gained_short=not a.short and b.short,lost_long=a.long and not b.long,
                  gained_long=not a.long and b.long,extra_cross=b.crossing and not a.crossing,
                  extra_brake=b.stop_S09 and not a.stop_S09))
    save(pd.DataFrame(diff),out,"against_winner")
    refs=df[df.method.eq("B1")].set_index(["group","road"])
    costs=[]
    for r in df[~df.road.eq("L")].itertuples():
        key=(r.group,r.road)
        if key not in refs.index:
            continue
        b=refs.loc[key]
        comparable=bool(r.passage and b.passage)
        costs.append(dict(id=r.id,stage=r.stage,method=r.method,group=r.group,road=r.road,
                 B1_passage=b.passage,passage=r.passage,B1_exit=b.exit_s,exit_s=r.exit_s,
                 delta_s=r.exit_s-b.exit_s if comparable else None,HU=r.hu_tick,calls=r.calls,
                 requested=pd.notna(r.request),limited_s=r.limited_s,own=r.own))
    save(pd.DataFrame(costs),out,"traffic")
    return scores


def explain_final(df,out):
    import torch
    from evidence_cobra_probe import twins
    from inspect_cobra_probe import explain
    torch.set_num_threads(1)
    pairs=[]
    frames=[]
    winner=read(ROOT/"freeze.json")["winner"]
    for (stage,g,method),s in df.groupby(["stage","group","raw_name"]):
        if not {"S09","L"}.issubset(s.road):
            continue
        rec=twins(stage,g,method)
        rec.update(split=s.split.iloc[0],label=s.method.iloc[0],task=bool(s.task.iloc[0]))
        if rec["label"] in (winner,"F0","M1","M2","Recent"):
            frames.extend(explain(stage,g,method))
        pairs.append(rec)
    save(pd.DataFrame(pairs),out,"visible")
    save(pd.DataFrame(frames),out,"swap_last_imu")
    return len(pairs)


def audit_overview(out):
    frames=[]
    logs=[]
    for s,entry in stages().items():
        if not s.startswith("audit_"):
            continue
        stage=s[6:]
        folder=path(s)
        info=read(folder/"done.json")
        assert digest(folder/"hashes.json")==entry["seal"]
        logs.append(dict(batch=stage,**info))
        f=pd.read_csv(folder/"trials.csv")
        assert len(f)==info["n"] and not f.id.duplicated().any()
        f.insert(0,"stage",stage)
        frames.append(f)
    save(pd.DataFrame(logs),out,"receipts")
    data=pd.concat(frames,ignore_index=True)
    save(data,out,"all_vehicles")
    for name in ("clocks","sequences"):
        dfs=[]
        for s in stages():
            p=path(s)/(name+".csv")
            if s.startswith("summary") and p.exists():
                dfs.append(pd.read_csv(p))
        record=pd.concat(dfs,ignore_index=True)
        keys=["stage","slot","id"]
        assert not record.duplicated(keys).any()
        assert len(data)==len(record)==len(record.merge(data[keys],on=keys,validate="one_to_one"))
        save(record,out,name)
    # Group by split, not by road; the same actual initial condition can
    # appear under more than one communication setting within a split.
    record["partition"]=record.split.replace({k:"dev" for k in record.split.unique()
                                              if k.startswith("R") or k=="A0"})
    record["partition"]=record.partition.replace({"Hdelay":"Hnew"})
    collision=[]
    for field in ("prefix","observed_hu","trajectory"):
        multi=record.groupby(field).partition.transform("nunique").gt(1)
        collision.extend(dict(field=field,value=getattr(row,field),partition=row.partition,
                             group=row.group,stage=row.stage,id=row.id) for row in record[multi].itertuples())
    save(pd.DataFrame(collision,columns=["field","value","partition","group","stage","id"]),out,"duplicates")
    coverage=record.groupby("split").agg(count=("slot","size"),unique_mm=("mm","nunique"),
                histories=("prefix","nunique"),HU_ticks=("hu","nunique"),valid_inputs=("observed_hu","nunique"),
                lead_wire=("lead_packets","nunique"),all_wire=("evaluated_packets","nunique"))
    save(coverage.reset_index(),out,"independence")
    return len(data),len(collision)
