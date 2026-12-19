"""Pack independent development counterfactuals with the next communications block.

Inputs are sealed trajectories, not policy previews. Manifest records distinguish
the unopened group from counterfactuals at an already measured approach.
"""
import sys
from collections import Counter

import pandas as pd

from fork_cobra_probe import sample, chunks, force, find, routes, PROBE, GO, STOP, Drive
from round_cobra_probe import ROOT, read, write, plan, groups, data, fit, spec, configure, stages


def evidence(n, variant):
    stage = ("mixed" if variant else "challenge") + str(n)
    entrant = read(ROOT/f"entry{n}.json")["entrant"]
    names = groups("R"+str(n),variant)
    assert names and set(r.group for r in routes(stage) if not r.parent)==set(names)
    rows = []
    notes = []
    for group in names:
        branches,pure_probe,agent = sample(stage,group,entrant)
        notes.extend((pure_probe,agent))
        # One-tick correction must actually change the proposal if the
        # incoming policy already chose the measured suffix at that j.
        for arm in branches:
            if arm.duration == 1:
                key = arm.parent.split("/")[1]
                _,parent = find(stage,key)
                from evidence_cobra_probe import log
                j = arm.replace_k-1
                if log(stage,key,j+1).chosen.iat[j] == arm.alternative:
                    arm = force(stage,parent,j,PROBE,single=True,tag="Bridge")
            rows.append((pure_probe,arm))
        print(group,pure_probe["bin"],pure_probe["hu"],pure_probe["feedback"],
              agent["first_short_exit"],agent["first_long_exit"],len(branches))
    filename=ROOT/f"evidence_{'C' if variant else ''}{n}.csv"
    frame = pd.DataFrame(notes)
    if not filename.exists():
        frame.to_csv(filename,index=False,na_rep="NA")
    else:
        assert frame.to_csv(index=False,na_rep="NA")==filename.read_text()
    strata=Counter(row["bin"] for row in notes if row["method"]=="Probe")
    rows.sort(key=lambda x:(strata[x[0]["bin"]],-abs((x[0]["wait"] or 10)-10)))
    return [r for _,r in rows]


def first(n):
    packet = [Drive(**r) for r in read(ROOT/f"plan_comm{n}.json")]
    branches = evidence(n,False)
    # The 96-vehicle cap applies to all batches. Prefer to keep common
    # parents together so that prefix reconstruction uses bounded memory.
    count = 96-len(packet)
    group = branches[count].group if len(branches)>count else None
    cut = next((i for i,r in enumerate(branches) if r.group==group),len(branches))
    plan(f"mixed{n}",packet+branches[:cut])
    configure(f"pending{n}",dict(rows=[r.row() for r in branches[cut:]]))


def secondary(n):
    """Reproduce actual second errors, including packets already sent after HU."""
    from evidence_cobra_probe import log
    import numpy as np
    stage=f"challenge{n}"
    entrant=read(ROOT/f"entry{n}.json")["entrant"]
    extra=[]
    for r in routes(stage):
        if r.method!=entrant:
            continue
        d=log(stage,r.key)
        stops=np.flatnonzero(d.pending==STOP)
        if len(stops)==0:
            continue
        k=int(stops[0])
        # The previous brake is already in flight. Do not retroactively
        # erase it, even if a veto at k would have prevented a redrive.
        if r.road=="L":
            redrive=np.flatnonzero((d.index>=k)&(d.index<k+119)&(d.chosen!=STOP))
            if len(redrive):
                for single in (True,False):
                    extra.append(force(stage,r,int(redrive[0]),STOP,single=single,tag="Reopen"))
        elif r.road in ("D","S05"):
            for single in (True,False):
                extra.append(force(stage,r,k-1,GO,single=single,tag="Keep"))
    if n==2:
        # R2m5 chose P G P... before its first STOP, hence the ordinary
        # all-probe clock cannot be borrowed. Collect that pair separately.
        for road in ("S09","L"):
            _,r=find(stage,f"R2m5-{road}-{entrant}")
            d=log(stage,r.key)
            assert list(d.chosen.iloc[136:144])==[PROBE,GO]+[PROBE]*5+[STOP]
            extra.append(force(stage,r,143,PROBE,tag="PG"))
            for wait in range(7):
                extra.append(force(stage,r,143,GO if road=="S09" else STOP,wait,tag="PG"))
            extra.append(force(stage,r,143,PROBE,single=True,tag="PG"))
    if n==3:
        # A late S09 error was observed despite a qualified release at
        # k=146. Prefix admission is deliberately NOT assumed at j=342.
        _,r=find("fix2test","R2m65-S09-FixM2")
        d=log("fix2test",r.key)
        assert d.chosen.iat[342]==STOP and not d.request.iloc[:342].any()
        for single in (True,False):
            extra.append(force("fix2test",r,342,GO,single=single,tag="LateS"))
    return extra


def second(n):
    base=[Drive(**r) for r in read(ROOT/f"pending{n}.json")["rows"]]
    rows=base+evidence(n,True)+secondary(n)
    if n==3:
        from bridge_cobra_probe import samples
        entrant=read(ROOT/"entry3.json")["entrant"]
        # Keep all matched pairs together in the second block.
        assert 96<=len(rows)<=128
        for g,h,q,leads in [("R3p85",123,157,(1,4,8,10)),("R3p55",134,145,(1,3)),
                           ("R3m85",136,149,(2,)),("R3m105",137,148,(2,4))]:
            if len(rows)+8*len(leads)<=192:
                rows+=samples("challenge3",g,entrant,h,q,leads)
        if len(rows)+2<=192:
            for road in ("S09","L"):
                _,r=find("challenge3",f"R3p85-{road}-{entrant}")
                rows.append(force("challenge3",r,131,PROBE,single=True,tag="AfterG"))
    if n>=4:
        from reserve_cobra_probe import extend
        rows=extend(n,rows)
    batches=chunks("complete"+str(n),rows)
    configure(f"roll{n}",dict(physics=[f"challenge{n}",f"mixed{n}",*batches]))


def prepare(n,additional=(),extra_models=None):
    previous=read(ROOT/f"data{n-1}.json")
    slots=read(ROOT/f"roll{n}.json")["physics"]+list(additional)
    sources=previous["sources"]+slots
    assert len(set(sources))==len(sources)
    data(n,sources,previous["signals"]+[str(n),"C"+str(n)])
    models={"M1":spec(),"M2":spec(aux=(0,1))}
    fit("fit"+str(n),"data"+str(n),models|(extra_models or {}))


if __name__=="__main__":
    step=sys.argv[1]
    n=int(sys.argv[2])
    if step=="fit":
        prepare(n,sys.argv[3:])
    else:
        {"first":first,"second":second}[step](n)
