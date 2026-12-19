"""Bounded, independent second-cap evidence; never mix upper limits."""
import sys
import pandas as pd
from run_cobra_probe_study import ROOT, GROUPS, read, write, DEV
from round_cobra_probe import plan,trial,runset,groups,read_stages,configure
from fork_cobra_probe import force,find,GO,STOP,PROBE,twins
from bridge_cobra_probe import samples

PILOT=("Ap","R2m125","R3m85","R3p85","R3p35","R3p85d")
ROADS=("S09","L")


def register():
    configure("Q04_scope",dict(
        groups=list(PILOT),cap=.04,
        reason="Measured adjacent 0.05 failures after legal information: contact, late re-entry or intermittent hold. Not a change to the main policy.",
        comparison="Own HU and actual continuous probe prefix. Query GO j=T..T+2 and brake T-1..T+4, T=first legal IMU or received fresh encoder pair difference after support recovers. Also GO on L at T.",
        promotion="At least two distinct previously uncovered physical approaches gain S09 and L certified compatible continuations at/after measured feedback. Extra delays do not count twice. No promotion by merely positive clearance. No .04 sample enters .05."))
    rows=runset(PILOT,{"ProbeQ":dict(mode="Probe",cap=.04)},ROADS)
    rows+=runset(groups("R2")+groups("R3"),{"F0":{}},ROADS)
    # At .05, independent shorter and longer approach alternatives for
    # failure cases, with all waits measured on their own prefix.
    rows+=samples("challenge3","R3p35","FixM1",136,143,(1,2,3))
    rows+=samples("test1a","Ap","R1M2",136,143,(1,2))
    rows+=samples("challenge2","R2m125","R1M2",137,149,(3,5))
    plan("pilotQ",rows)


def extend():
    arms=[]
    records=[]
    for g in PILOT:
        p=twins("pilotQ",g,"ProbeQ")
        records.append(p)
        print(g,p["hu"],p["feedback"],p["first_new_rpm"],p["actual_rear"])
        if p["hu"] is None or p["feedback"] is None or p["hu_l"] is None:
            continue
        q=p["feedback"]
        for road in ROADS:
            _,r=find("pilotQ",g+"-"+road+"-ProbeQ")
            for j in range(q if road=="S09" else q-1,q+3 if road=="S09" else q+5):
                if j>=max(p["hu"],p["hu_l"]):
                    arms.append(force("pilotQ",r,j,GO if road=="S09" else STOP,tag="Q"))
            if road=="L":
                arms.append(force("pilotQ",r,q,GO,tag="Q"))
    for r in records:
        r["method"]="Probe"
    if not (ROOT/"evidence_Q.csv").exists():
        pd.DataFrame(records).to_csv(ROOT/"evidence_Q.csv",index=False,na_rep="NA")
    plan("pilotBranches",arms)


def review():
    from outcomes_cobra_probe import decision_evidence
    arms,summary=decision_evidence(["pilotPlus"])
    arms=arms[arms.cap.eq(.04)]
    summary=summary[summary.cap.eq(.04)]
    index=pd.read_csv(ROOT/"evidence_Q.csv").set_index("group")
    known=set()
    for g in PILOT:
        tick=index.loc[g,"feedback"]
        current=arms[arms.group.eq(g)&arms.own&arms.prefix&arms.common_probe&arms.switch_j.ge(tick)]
        s=current[current.road.eq("S09")&current.target.eq("GO")]
        l=current[current.road.eq("L")&current.target.eq("STOP")]
        if len(s) and len(l):
            known.add(g)
    offsets={GROUPS[g]["offset"] for g in known}
    configure("Q04_review",dict(matched=sorted(known),offsets=sorted(offsets),
                                  potential=len(offsets)>=2))
    print(summary.to_string(index=False))


def fill():
    from dataclasses import replace
    from run_cobra_probe_study import Drive
    trials=[Drive(**q) for q in read(ROOT/"plan_pilotBranches.json")]
    # Independent .05 physical work, keeping the .04 registry unchanged.
    # Ap: first downstream IMU j=142/141, held stop so far only at j=140.
    _,r=find("test1a","Ap-L-R1M2")
    for lead,when in [(1,142),(2,141)]:
        for j in range(when+2,when+6):
            b=force("test1a",r,136,STOP,j-136,tag=f"Adj{lead}_")
            trials.append(replace(b,common_go=lead))
        b=force("test1a",r,136,GO,when-136,tag=f"Adj{lead}_")
        trials.append(replace(b,common_go=lead))
    # m35: successful early release precedes information, so ask whether
    # the same prefix can continue probing and separate later.
    trials+=samples("challenge3","R3m35","FixM1",136,146,(1,))
    # For the two most recent single-tick-then-redrive errors, test
    # terminal choices at j+2..j+4, not a trajectory splice.
    for g,stage,method,h,lead,when in [
            ("R3p85","challenge3","FixM1",123,8,147),
            ("R3m85","challenge3","FixM1",136,2,146),
            ("R2m125","challenge2","R1M2",137,3,146)]:
        for road in ROADS:
            _,r=find(stage,g+"-"+road+"-"+method)
            for j in range(when+3,when+6):
                b=force(stage,r,h,GO if road=="S09" else STOP,j-h,tag=f"Extend{lead}_")
                trials.append(replace(b,common_go=lead))
    plan("pilotPlus",trials)


if __name__=="__main__":
    {"register":register,"extend":extend,"review":review,"fill":fill}[sys.argv[1]]()
