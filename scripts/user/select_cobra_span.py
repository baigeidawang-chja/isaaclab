"""A-only correction proposals, validation ranking and irreversible holdout list."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from design_cobra_span import (read,write,stage,finished,digest,REPO,SCRIPTS,MODULE,grid,
   DEV,A,V,H,ARCH,TIMES,COUNTS,actual,prior,physical_pool,csv,Job,OLD,learned,method,fit,reload_all,source)
from cobra_flex.span_net import seq

def odometry(root,out):
    r=finished(root,"labels_0")
    data=np.load(stage(root,"labels_0")/"train.npz")
    radius=finished(root,"history")["trace"]["P01"]["radius"]
    rows=[]
    for i,key in enumerate(data["id"]):
        u=data["target"][i]
        j=int(np.flatnonzero(u)[-1])+1
        proxy=-seq(data["full"][i],int(data["anchor"][i]),"M3")[2][j].mean()*radius
        rows.append(dict(id=key,entry=data["entry"][i],last_R=j,proxy_m=proxy))
    csv(out,"odometry",rows)
    return dict(methods=[dict(kind="Odo",tag=str(q),threshold=float(np.percentile([r["proxy_m"] for r in rows],q))) for q in (25,50,75)])


def devbatch(t):
    return "train_eval_0" if not t else f"regression_{t}"


def family(t):
    return (t["entry"],t["s"],t["d"])


def commands(rows):
    tables={}
    for r in rows:
        p=Path(r["path"])
        if p not in tables:
            tables[p]={key:g for key,g in pd.read_csv(p/"dispatch.csv").groupby("key")}
        log=tables[p][r["key"]]
        r["bits"]="".join("R" if a else "H" for a in log.actual)
        r["proposals"]="".join("R" if a else "H" for a in log.proposal)


def paired_outcome(root,t,out):
    """Identify counterfactuals with the same realized prefix. Never relabel a failed rollout."""
    from label_cobra_span import dataset,admissible
    history=["first","anchors","adjacent"]+["correction_"+str(i) for i in range(1,t)]
    bank=dataset(root,history)
    dev=actual(root,devbatch(t-1))
    commands(bank+dev)
    index=defaultdict(list)
    for r in bank:
        index[family(r)].append(r)
    used={(r["entry"],r["bits"]) for r in bank+dev}
    queue=[]
    diagnosis=[]
    for r in dev:
        if r["excluded"]:
            continue
        e,s,d=family(r)
        good=[v for v in index[family(r)] if admissible(v)]
        if not good:
            diagnosis.append(dict(id=r["id"],problem="no_valid_alternative"))
            continue
        best=min(good,key=lambda v:v["over_mm"])
        if r["MC"] and r["over_mm"]<=best["over_mm"]+3 and r["switches"]<=2+2*bool(d):
            continue
        bits=r["bits"]
        i=next((a for a in range(1,300) if bits[a]!=best["bits"][a]),None)
        if i is None:
            continue
        assert not s<=i<s+d
        diagnosis.append(dict(id=r["id"],entry=e,s=s,d=d,R=r["R"],MC=r["MC"],j=i-1,
            first_different_send=i,problem="efficiency" if r["MC"] else r["motion_reason"] or "not_clear_or_reentry",
            best=best["id"],best_R=best["R"],delta=r["clearance_mm"]-best["clearance_mm"]))
        # At the first controllable divergence compare terminal stops nearby; when the preferred
        # stop already exists, pair the next real decision after the policy's premature H.
        for cut in sorted({i-1,i}):
            if cut>=298 or s<=cut+1<s+d:
                continue
            for delta in (0,-1,1,-2,2,3):
                want=best["R"]+delta
                left=want-bits[:cut+1].count("R")
                if left<0 or want>56:
                    continue
                proposed=list(r["proposals"][:cut])
                for k in range(cut+1,300):
                    proposed.append("R" if left else "H")
                    if left and not s<=k<s+d:
                        left-=1
                if left:
                    continue
                after="H"+"".join("H" if s<=k<s+d else c for k,c in enumerate(proposed,1))
                assert after[:cut+1]==bits[:cut+1]
                if (e,after) in used or after==bits:
                    continue
                fork=next(z for z in range(1,300) if after[z]!=bits[z])
                assert fork>cut and not s<=fork<s+d
                # Replay exactly the parent's proposals up to send fork-1, including cancelled packets.
                proposed[:fork-1]=r["proposals"][:fork-1]
                priority=(r["MC"],s not in (0,21),abs(delta),cut-i,r["kind"])
                queue.append((priority,e,s,d,after,"".join(proposed),fork-1,r["id"]))
    jobs=[]
    anchors=[]
    for limit in (1,2,4):
        for _,e,s,d,after,seq0,cut,src in sorted(queue):
            if (e,after) in used or sum((j.entry,j.s,j.d)==(e,s,d) for j in jobs)>=limit:
                continue
            if len(jobs)>=24:
                break
            job=Job(e,"Sample",s,d,sequence=seq0,anchor=cut,tag=f"r{t}p{len(jobs)}")
            jobs.append(job)
            anchors.append(dict(key=job.key,actual=after,through_send=cut,branch_decision=cut,parent=src))
            used.add((e,after))
        if len(jobs)>=16:
            break
    csv(out,"issues",diagnosis)
    csv(out,"branches",anchors)
    return dict(branches=[j.row() for j in jobs],issues=len(diagnosis),parent=devbatch(t-1))


def key(r):
    return r["kind"]+(str(r["planned"]) if r["kind"] in ("T","C") else r["tag"]) if r["seed"]==42 else r["kind"]+str(r["seed"])


def ranking(rows,out,label,nominal=None,params=None):
    groups=defaultdict(dict)
    for r in rows:
        k=key(r)
        assert family(r) not in groups[k]
        groups[k][family(r)]=r
    shared=set.intersection(*[{q for q,t in g.items() if t["MC"]} for g in groups.values()])
    def value(v,what):
        return float(what(list(v))) if shared else None
    table=[]
    for k,g in groups.items():
        sub=list(g.values())
        nom=[q for q in (nominal if nominal is not None else sub) if key(q)==k and q["s"]==0]
        assert len(nom)==2
        ok=[sum(r["entry"]==e and r["MC"] for r in sub) for e in DEV]
        table.append(dict(method=k,n=len(sub),excluded=sum(r["excluded"] for r in sub+nom),
           nominal=sum(r["MC"] for r in nom),P01=ok[0],P06=ok[1],worst=min(ok),total=sum(ok),
           severity=sum((3 if not r["geom_s"] else 2 if r["reentry"] else 1) for r in sub if not r["MC"]),
           common=len(shared),worst_over=value((g[q]["over_mm"] for q in shared),max),
           median_over=value((g[q]["over_mm"] for q in shared),np.median),
           drift=value((abs(g[q]["motion_drift_mm"]) for q in shared),max),
           confirm=value((g[q]["motion_confirm"] for q in shared),max),parameters=(params or {}).get(k,0)))
    table.sort(key=lambda r:(r["excluded"]>0,-r["nominal"],-r["worst"],-r["total"],
                r["severity"],r["worst_over"],r["median_over"],r["drift"],r["confirm"],r["parameters"],r["method"]))
    csv(out,label,table)
    return [r["method"] for r in table if not r["excluded"]]


def controls(root):
    return [r for r in physical_pool(root,["first","anchors","adjacent","tradition_a","tradition_b"])
            if (r["kind"]=="C" and r["planned"] in COUNTS) or (r["kind"]=="T" and r["batch"].startswith("tradition_"))
            or r["kind"] in ("Odo","L_old")]


def shortlist(root,out,t):
    A0=controls(root)
    shortlist=learned(root,t)
    for kind in ("C","T","Odo"):
        rows=[r for r in A0 if r["kind"]==kind]
        assert set(pd.Series([key(r) for r in rows]).value_counts())=={18}
        order=ranking(rows,out,"A_"+kind)
        if kind=="Odo":
            shortlist.extend(finished(root,"odometry")["methods"])
        else:
            shortlist.extend(dict(kind=kind,n=int(k[1:])) for k in order[:2])
    return dict(round=t,methods=shortlist,batches=dict(validation=[j.row() for j in grid(shortlist,DEV,V)]))


def select(root,out):
    v=actual(root,"validation")
    t=finished(root,"shortlist")["round"]
    A0=controls(root)+actual(root,devbatch(t))
    params={m["kind"]:m["parameters"] for m in source(root,t)["models"]}
    winners={}
    for name,ks in [("learn",["M1","M2","M3"]),("T",["T"]),("C",["C"]),("Odo",["Odo"])]:
        rows=[r for r in v if r["kind"] in ks]
        winners[name]=ranking(rows,out,"V_"+name,A0,params)[0]
    csv(out,"V_all",v)
    return dict(winners=winners,round=t,methods=finished(root,"shortlist")["methods"])


def later(root,s,out):
    if s=="precision":
        from diagnose_cobra_span import precision
        return precision(root,out)
    if s=="odometry":
        return odometry(root,out)
    if s.startswith("decide_"):
        return paired_outcome(root,int(s.split("_")[1]),out)
    if s=="shortlist":
        last=max([0]+[int(k.split("_")[1]) for k in read(root/"state.json")["stages"] if k.startswith("score_regression_") for k in [k[6:]]])
        return shortlist(root,out,last)
    if s=="selection":
        return select(root,out)
    if s=="seeds":
        meta=finished(root,"selection")
        info=dict(kind=meta["winners"]["learn"])
        for i in range(meta["round"]+1):
            target=out/f"r{i}"
            target.mkdir()
            rec=fit(root,target,i,info)
            info.update(rec)
            write(target/"replay.json",reload_all(root,target,rec))
        return info
    if s=="seed_check":
        result=finished(root,"seeds")
        return reload_all(root,out,result)
    if s=="lock":
        assert finished(root,"seed_check")["verified"]
        return freeze(root,out)
    from archive_cobra_span import deliver
    return deliver(root,s,out)

def freeze(root,out):
    selected=finished(root,"selection")
    winners=selected["winners"]
    seeds=finished(root,"seeds")
    methods=learned(root,selected["round"])
    primary=next(m for m in methods if m["kind"]==winners["learn"])
    methods.append(dict(kind="L_old",model=str(prior(root)/"fit_01/last.pt"),sha=OLD))
    for family_name in ["T","C"]:
        methods.extend(dict(kind=family_name,n=n) for n in sorted({43,46,int(winners[family_name][1:])}))
    methods.extend(m for m in selected["methods"] if m["kind"]=="Odo" and m["kind"]+m["tag"]==winners["Odo"])
    methods.extend(map(method,seeds["models"]))
    assert len(methods)==len({(m["kind"],m.get("seed"),m.get("n")) for m in methods})
    names=lambda m:m["kind"]+(str(m["n"]) if "n" in m else str(m.get("tag","")))
    priority=[winners["learn"],"M0","M1","L_old",winners["T"],winners["C"],winners["Odo"]]
    front=[m for m in methods if names(m) in priority and m.get("seed",42)==42]
    other=[m for m in methods if m not in front]
    g=grid(methods,DEV+["R2"],[[0,0]])+grid(methods,["P01"],[[21,5]])
    batches=dict(final_g=g,final_h1=grid(front,DEV+["R2"],H),
                 final_h2=grid(other,DEV+["R2"],H),repeat=grid([primary],DEV,[[0,0]]))
    # Keep batches within verified precision scale, including H.
    for k,items in list(batches.items()):
        if len(items)>90:
            batches[k]=items[:84]
            batches[k+"b"]=items[84:]
    sealed={}
    for step,rec in read(root/"state.json")["stages"].items():
        if step.startswith(("fit","labels","seeds","reload","selection","shortlist","odometry")):
            p=root/rec["dir"]
            for q in p.rglob("*"):
                if q.is_file() and q.suffix in (".json",".pt",".npz",".csv"):
                    sealed[str(q)]=digest(q)
    for p in [*MODULE.glob("span*.py"),*MODULE.glob("*retreat*.py"),MODULE/"renew_score.py",
              *[SCRIPTS/(s+".py") for s in ("cobra_span","verify_cobra_span","train_cobra_span",
                    "pipeline_cobra_span","select_cobra_span","design_cobra_span","audit_cobra_renew","audit_cobra_retreat")]]:
        sealed[str(p)]=digest(p)
    for m in methods:
        if "sha" in m:
            assert digest(Path(m["model"]))==m["sha"]
            sealed[m["model"]]=m["sha"]
    return dict(winners=winners,methods=methods,seeds=[42,43,44],round=selected["round"],
                sealed=sealed,batches={k:[j.row() for j in v] for k,v in batches.items()})
