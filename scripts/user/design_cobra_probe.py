"""Only immutable, preregistered groups may be scheduled. No feature reads here."""
import sys
from pathlib import Path
from run_cobra_probe_study import ROOT, F0, GROUPS, Drive, DEV, read, write, path, digest, stages, now
from cobra_flex.adaptive_probe import ROADS, GO, PROBE, STOP


def groups(split, variant=False):
    return [g for g,c in GROUPS.items() if c["split"]==split and bool(c["delay"] or c["phase"])==variant]


def trial(group,road,method,mode="Policy",model="",variant="history",**kw):
    c=GROUPS[group]
    if method=="F0":
        model=F0
    return Drive(group,road,method,mode,offset=c["offset"],delay=c["delay"],phase=c["phase"],
                 model=str(model),sha=digest(Path(model)) if model else "",variant=variant,**kw)


def plan(stage,rows):
    assert not read(ROOT/"state.json")["closed"]
    dst=ROOT/f"plan_{stage}.json"
    assert len(set(r.key for r in rows))==len(rows)>0 and len(rows)<=96
    payload=[r.row() for r in rows]
    if dst.exists():
        assert read(dst)==payload
    else:
        write(dst,payload)
    print(stage,len(payload),digest(dst))


def anchor():
    model=path("fitanchor")/"history42.pt"
    rows=[trial("A",road,"Anchor",model=model) for road in ("S09","L")]
    for road in ("S09","L"):
        for k in (146,147,148):
            rows.append(trial("A",road,"Chain"+str(k),model=model,replace_k=146,
                              wait=k-146,duration=1500,alternative=STOP if road=="L" else GO,
                              parent="anchor/A-"+road+"-Anchor"))
    return rows


def challenge(split,entrants,variant=False):
    rows=[]
    for g in groups(split,variant):
        for road in ROADS:
            for name,params in entrants.items():
                rows.append(trial(g,road,name,**params))
            rows.append(trial(g,road,"B1","B1"))
            if road in ("S09","L"):
                rows.extend([trial(g,road,"Probe","Probe"),trial(g,road,"Direct","HU")])
    return rows


if __name__=="__main__":
    if sys.argv[1]=="start":
        plan("anchor",anchor())
        plan("challenge1",challenge("R1",{"F0":{}}))
