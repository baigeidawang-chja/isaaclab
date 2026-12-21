"""Plan interventions on measured development histories; never called by a policy."""
from cobra_r6_config import *
bind()
from data_cobra_r6 import load_cases,series


def build(name,source,spec):
    cfg=read(ROOT/source/"launch.json")["cfg"]
    rows=load_cases(ROOT,source,read(STATE)["opened"])
    assert cfg["kind"]!="fork"
    cases=[]
    for u,road,clock,points in spec:
        r,=[t for t in rows if (t["um"],t["road"],cell(t))==(u,road,clock)]
        d=series(ROOT,r)
        def append(tag,actions):
            cases.append(dict(**{k:r[k] for k in ("um","road","delay","phase") if k in r},
                              origin=name,tag=tag,actions=actions))
        append("original",[])
        for j,tags in points:
            assert r["hu"]==r["alert"] and r["hu"]<=j and (r["proposal"] is None or j<=r["proposal"])
            assert road!="L" or r["loss_s"] is None or (j+1)*.05<r["loss_s"]
            a=float(d["proposal"][j,5])
            assert d["issued"][j+1]==j and a==d["applied"][j+1]
            options=dict(s=[0],m=[.12],go=[1.],ms=[.12,0],mms=[.12,.12,0],
                         taper=[.4,.12,0],coast=[.4,.12],up=[.5,1.],gentle=[.5])
            for tag in tags.split():
                seq=options[tag]
                assert seq[0]!=a or len(seq)>1
                append(tag,[[j+i,j+i+1,b] for i,b in enumerate(seq)])
    assert len({(key(x),str(x["actions"])) for x in cases})==len(cases)
    return dict(script="sim_cobra_r6",kind="fork",twins=True,cases=cases,grid=10,full=True,
                model=cfg["model"],sha=cfg["sha"],planned_from=source)


def automatic(stage):
    cases=load_cases(ROOT,stage,read(STATE)["opened"])
    spec=[]
    for r in cases:
        if r["behavior"] or r["road"]=="D" or r["hu"] is None:
            continue
        p=r["proposal"]
        loss=r.get("loss_s")
        if r["road"]=="L":
            if r["safe"]:
                points=[(p-2,"m taper ms"),(p-1,"s m ms")]
            else:
                if not loss:
                    continue
                j=int(loss/.05)-5
                if p is not None:
                    j=min(p,j)
                points=[(j-2,"s m taper"),(j,"s m ms")]
        elif p is not None:
            points=[(p-1,"m go up"),(p,"m go gentle")]
        else:
            continue
        d=series(ROOT,r)
        valid=[]
        for j,tags in points:
            if j<r["hu"] or j+1>=len(d["wire"]):
                continue
            if r["road"]=="L" and loss and (j+1)*.05>=loss:
                continue
            skip={0.:"s",.12:"m",1.:"go",.5:"gentle"}.get(d["applied"][j+1])
            valid.append([j," ".join(t for t in tags.split() if t!=skip)])
        if valid:
            spec.append([r["um"],r["road"],cell(r),valid])
    return spec
