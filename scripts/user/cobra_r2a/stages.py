"""A single isolated dry qualification is the only source of commissioning authority."""
from campaign import *


def selection():
    p=ROOT/"qualification.json"
    q=read(p)
    assert q["measured"] and q["models"]==identity() and q["grade"]==8 and q["offset"]==0
    assert all(sha(REPO/f)==h for f,h in q["motion_code"].items())
    src=ROOT/q["source"]
    assert q["launch"]==sha(src/"launch.json") and q["end"]==sha(src/"done.json")
    assert q["evidence"]==sha(src/"analysis.json")
    return q


def tasks(model,side,roads,offset,settings):
    rows=[]
    for road in roads:
        for role in (["B1","noSide","R2A"] if side else ["B1","R2A"]):
            rows.append(dict(scene=road,name=road+"_"+role,method=role,speed=.20,
                goal=5.6 if side else 2.30,offset=offset,side=side and role=="R2A",
                timeout=180 if side else 75,path=settings))
    return rows


def done(stage):
    return [read(f/"launch.json") for f in batches() if read(f/"exit.json")["ok"]
            and read(f/"launch.json")["stage"]==stage]


def create_cases(a):
    if a.scene=="S5S6":
        # Only batch the public demonstrations: both still have to pass the
        # same individual gates. No mixing, tuning or re-selection here.
        from argparse import Namespace
        assert a.stage=="formal"
        return [case for road in ("S5","S6")
                for case in create_cases(Namespace(**{**vars(a),"scene":road}))]
    if a.stage in ("maneuver","correction"):
        assert not (ROOT/"qualification.json").exists()
        assert a.config is not None
        doc=read(a.config)
        assert doc["model"]==a.model and doc["reason"] and doc["decision"]
        assert {l["model"] for l in done("bench")}=={"A0","A1","A2"}
        if a.stage=="correction":
            assert len(done("correction"))<2
        return [dict(name=k+"_"+("L" if sign==1 else "R"),scene="S1",method="lane",offset=0.,
                     speed=.20,sign=sign,timeout=155,path={**s,"name":k,"decision":doc["decision"],
                     "reason":doc["reason"]}) for k,s in doc["paths"].items() for sign in (1,-1)]
    if a.stage=="regression":
        # Section 5.5: independent longitudinal regression, never a trial or side transfer.
        assert not done("regression") and not (ROOT/"frozen.json").exists()
        q=read(ROOT/"qualification.json")
        assert q["model"]==a.model and q["models"]==identity()
        if q["measured"]:
            selection()
        else:
            assert not q["released"] and q["evidence"]==sha(ROOT/q["source"]/"analysis.json")
        return tasks(a.model,False,["S1","S2","S4"],0.,
                     dict(dry_qualified=False,return_s=2.85,qualification=sha(ROOT/"qualification.json")))
    q=selection()
    assert a.model==q["model"]
    formal=a.stage=="formal"
    if formal:
        cfg=read(ROOT/"frozen.json")
        assert cfg["qualification"]==sha(ROOT/"qualification.json")
        assert all(sha(REPO/f)==h for f,h in cfg["runtime"].items())
        assert not any(c["scene"]==a.scene for launch in done("formal") for c in launch["cases"])
    else:
        assert not (ROOT/"frozen.json").exists()
    prefix=[p for p in done("task") if p["cases"][0]["scene"]==a.scene]
    settings=dict(**q["track"],length=q["reservation_m"],return_s=2.85,
                  dry_qualified=q["measured"],qualification=sha(ROOT/"qualification.json"))
    assert done("regression") and (ROOT/"regression.json").exists()
    measured=read(ROOT/q["source"]/"analysis.json")
    settings["paths"]={}
    from measure import load_slot,pose,blocks
    for i in q["slots"]:
        car=measured[i]
        assert car["behavior"] and not car["contact"]["severe"]
        rows,data=load_slot(ROOT/q["source"],i)
        samples=[]
        for role,start,end in blocks(rows):
            if role in ("change","return"):
                s,y,h=pose(data["raw"][100*start:100*end:200])
                samples.append([[float(a-s[0]),float(b-y[0]),float(c)] for a,b,c in zip(s,y,h)])
        settings["paths"]["L" if car["sign"]>0 else "R"]=samples
    if a.scene=="S6":
        prior=read(ROOT/"S5_pass.json")
        assert prior["chain"] and prior["side_room"] and prior["qualification"]==settings["qualification"]
    assert (len(prefix)<3 if not formal else bool(prefix))
    return tasks(a.model,True,[a.scene],.01130 if formal else 0.,settings)
