"""Finite challenge -> measured branches -> fit -> paired regression."""
from pathlib import Path
import sys
from collections import defaultdict
import pandas as pd
from design_cobra_probe import trial, groups, challenge, plan, ROADS, ROOT, write, read, path, digest, stages
from run_cobra_probe_study import GROUPS
from fork_cobra_probe import chunks


def configure(name,cfg):
    if (ROOT/"candidates.json").exists() or (ROOT/"freeze.json").exists():
        raise PermissionError("Training is closed")
    p=ROOT/(name+".json")
    if p.exists():
        assert cfg==read(p)
    else:
        write(p,cfg)
    print(name,digest(p))


def spec(kind="history",seed=42,aux=(),steps=400,cap=.05):
    return dict(kind=kind,seed=seed,aux=list(aux),updates=steps,cap=cap)


def data(number,physics,signals,tag="",cap=.05):
    configure("data"+str(number)+tag,dict(seen=["A0"]+["R"+str(k) for k in range(1,number+1)],
                                         sources=physics,signals=signals,cap=cap))


def fit(stage,source,models):
    configure(stage,dict(source=source,models=models))


def round_plan(n,extra=(),signals=()):
    prefix=str(n)
    earlier=read(ROOT/f"data{n-1}.json") if n>1 else {"sources":[],"signals":[]}
    names=["challenge"+prefix]+[p.stem[5:] for p in sorted(ROOT.glob("plan_fork"+prefix+"[a-z].json"))]
    assert len(names)>1
    data(n,earlier["sources"]+names+list(extra),earlier["signals"]+[prefix]+list(signals))
    steps=450 if n==1 else 400
    fit("fit"+prefix,"data"+prefix,{"M1":spec(steps=steps),"M2":spec(aux=(0,1),steps=steps)})


def model(stage,name):
    spec=read(path(stage)/"recipe.json")["models"][name]
    file=path(stage)/(name+".pt")
    assert digest(file)==read(path(stage)/"hashes.json")[file.name]
    return dict(model=file,variant=spec["kind"],cap=spec["cap"])


def runset(scenario,models,roads=ROADS):
    return [trial(g,r,name,**policy) for g in scenario for r in roads for name,policy in models.items()]


def policies(n):
    return {"R"+str(n)+name:model(f"fit{n}",name) for name in ("M1","M2")}


def accepted_recipes(n):
    models=policies(n)
    if n==2:
        for k in ("FixM1","FixM2"):
            models[k]=model("fit2repair",k)
    if n==3:
        for k in ("Tail1","Tail2"):
            models[k]=model("fit3repair",k)
    return models


def repair_second():
    main={k:v for k,v in accepted_recipes(2).items() if k.startswith("Fix")}
    compare=runset(["A","Am","Ap","Ad"]+groups("R2"),main)
    compare+=runset(groups("R2")+groups("R2",True),
                    {"FixRecent":model("fit2repair","FixRecent")},["S09","L"])
    plan("fix2test",compare)


def repair_third():
    kinds={k:v for k,v in accepted_recipes(3).items() if k.startswith("Tail")}
    plan("fix3test",runset(groups("R3")+["A","Am","Ap","Ad"],kinds))
    recent={"TailRecent":model("fit3repair","TailRecent")}
    prior=groups("R1")+groups("R2")
    main=runset(prior+groups("R3",True),kinds,["S09","L"])
    main+=runset(prior+groups("R3"),recent,["S09","L"])
    plan("fix3prev",main)


def regression(n):
    choices=policies(n)
    new=groups("R"+str(n))
    base=["A","Am","Ap","Ad"]
    rows=runset(new+base,choices)
    if n==1:
        rows+=runset(base,{"B1":dict(mode="B1")})
    chunks("test"+str(n),rows)
    if n>1:
        # All previous S09/L comparisons, irrespective of success or failure.
        earlier=sum([groups("R"+str(k)) for k in range(1,n)],[])
        prev=runset(earlier,choices,["S09","L"])
        variants=groups("R"+str(n),True)
        if "Recent" in read(path("fit"+str(n))/"recipe.json")["models"]:
            recent={"R"+str(n)+"Recent":model(f"fit{n}","Recent")}
            if n==2:
                prev+=runset(new+base,recent)
                prev+=runset(earlier,recent,["S09","L"])
                prev+=runset(variants,choices|recent,["S09","L"])
                prev+=runset(variants,choices,["D","S05"])
            else:
                prev+=runset(new,recent,["S09","L"])
                prev+=runset(variants,choices|recent,["S09","L"])
                if n==3:
                    prev+=runset(base,recent,["S09","L"])
                    prev+=runset(variants,choices|recent,["D","S05"])
                if n in (4,5):
                    prev+=runset(new,{"F0":{}},["S09","L"])
                if n==5:
                    prev+=runset(base,{"Recent":recent["R5Recent"]})
        else:
            prev+=runset(variants,choices,["S09","L"])
        chunks("regress"+str(n),prev)


def challenge_plan(n,method):
    incoming=accepted_recipes(n-1)[method]
    split=f"R{n}"
    plan("challenge"+str(n),challenge(split,{method:incoming}))
    variants=groups(split,True)
    if variants:
        plan(f"comm{n}",challenge(split,{method:incoming},True))


def next_round(n):
    """Freeze the entrant on the prior development cohort before opening n."""
    from rank_cobra_probe import rank
    earlier=n-1
    assert n in (2,3,4,5) and f"challenge{n}" not in stages()
    choices=accepted_recipes(earlier)
    blocks=["test"+str(earlier)+"a"]
    if earlier==2:
        blocks.append("fix2test")
    if earlier==3:
        blocks.append("fix3test")
    df=read_stages(*blocks)
    check=df[df.method.isin(choices)]
    targets=groups("R"+str(earlier))
    anchor=check[check.group.isin(["A","Am","Ap","Ad"])].groupby("method").own.sum()
    ranks=rank(check[check.group.isin(targets)],list(choices),targets,anchor)
    winner=ranks.iloc[0].method
    record=ROOT/f"entry{n}.json"
    result=dict(entrant=winner,prior=earlier,sha=digest(choices[winner]["model"]),
                ranking=ranks.to_dict("records"),unseen=groups("R"+str(n)))
    if not record.exists():
        write(record,result)
    assert read(record)==result
    print(ranks.to_string(index=False))
    challenge_plan(n,winner)


def read_stages(*names):
    df=[]
    for stage in names:
        t=pd.read_csv(path("audit_"+stage)/"trials.csv")
        t.insert(0,"stage",stage)
        df.append(t)
    return pd.concat(df,ignore_index=True)


def observed_arms(df):
    pairs=[]
    for (name,g),x in df.groupby(["method","group"]):
        x=x.set_index("road")
        if not {"S09","L"}.issubset(x.index):
            continue
        assert not x.index.duplicated().any()
        s,l=x.loc["S09"],x.loc["L"]
        ok=s.own and l.own
        positive=l.get("ind_dmin_mm") if pd.notna(l.send) else l.margin_mm
        pairs.append(dict(method=name,group=g,short=s.own,long=l.own,J=ok,
                          both=bool(s.behavior and l.behavior),min_mm=positive,
                          four=bool(x.loc[list(ROADS)].own.all()) if set(ROADS).issubset(x.index) else None,
                          false_stop=pd.notna(s.send),redrive=l.redrives,
                          rear_failed=not (l.get("ind_safe")==True)))
    return pd.DataFrame(pairs)


if __name__=="__main__":
    n=int(sys.argv[2])
    if sys.argv[1]=="next":
        next_round(n)
    elif sys.argv[1]=="fit":
        round_plan(n)
    elif sys.argv[1]=="test":
        regression(n)
