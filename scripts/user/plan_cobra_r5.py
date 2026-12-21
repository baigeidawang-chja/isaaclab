"""Development-only sibling cases. No clock schedule is accepted by the learned policy."""
from cobra_r5_config import *
bind()
from data_cobra_r5 import load_cases, series


def build(name, source, spec):
    cfg=read(ROOT/source/"launch.json")["cfg"]
    v=load_cases(ROOT,source,read(STATE)["opened"])
    assert cfg["kind"]!="fork"
    cases=[]
    for u,road,points in spec:
        parent,=[r for r in v if (r["um"],r["road"])==(u,road)]
        d=series(ROOT,parent)
        def append(tag,actions):
            cases.append(dict(um=u,road=road,origin=name,tag=tag,actions=actions))
        append("original",[])
        for j,tags in points:
            assert parent["hu"]<=j and (parent["proposal"] is None or parent["proposal"]>=j)
            assert road!="L" or parent["loss_s"] is None or (j+1)*.05<parent["loss_s"]
            a=float(d["proposal"][j,5])
            assert d["issued"][j+1]==j and a==d["applied"][j+1]
            options=dict(now=[[j,1500,0]],s=[[j,j+1,0]],m=[[j,j+1,.12]],go=[[j,j+1,1.]],
                         p1=[[j,j+1,.12],[j+1,1500,0]],p3=[[j,j+3,.12],[j+3,1500,0]])
            if a>0:
                options["native"]=[[j,j+1,a],[j+1,1500,0]]
            for tag in tags.split():
                append(tag,options[tag])
    assert len({(x["um"],x["road"],x["tag"],str(x["actions"]))for x in cases})==len(cases)
    return dict(script="sim_cobra_r5",kind="fork",twins=True,cases=cases,grid=10,full=True,
                model=cfg["model"],sha=cfg["sha"],layout=cfg.get("layout","primary"),planned_from=source)
