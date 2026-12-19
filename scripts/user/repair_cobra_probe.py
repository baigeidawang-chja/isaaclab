"""Measured, alternate-prefix development cases. Never a deployed timing rule."""
from design_cobra_probe import plan, groups
from fork_cobra_probe import find, log, first, force, chunks, GO, PROBE, STOP
import numpy as np


def go_prefix(stage,method,group,begin,lead,approx):
    # The first divergent proposal is a real one from the current policy.
    # Wait to replace at a later proposal. Verify *both* nominal and actual
    # prefix identities offline, never import response times from other paths.
    tag=f"C{begin}_{lead}_"
    rows=[]
    start=begin+lead
    sent=[]
    for road in ("S09","L"):
        key=group+"-"+road+"-"+method
        _,route=find(stage,key)
        d=log(stage,key,start+1)
        assert d.active.iat[begin] and d.chosen.iat[begin]==GO
        assert (d.chosen.iloc[begin:start]==GO).all()
        sent.append(d[["M1","M2","M3","M4"]].to_numpy())
        rows.append(force(stage,route,start,PROBE,tag=tag))
        for j in range(approx-2 if road=="L" else approx-1,
                       approx+5 if road=="L" else approx+3):
            if j>=start:
                rows.append(force(stage,route,start,STOP if road=="L" else GO,j-start,tag=tag))
    assert np.array_equal(*sent)
    return rows


def repair1():
    rows=[]
    for lead in (1,2,3,4):
        rows+=go_prefix("test1a","R1M1","R1m145",137,lead,150-lead)
    rows+=go_prefix("test1a","R1M1","R1m15",138,1,145)
    rows+=go_prefix("test1a","R1M1","R1m15",140,1,144)
    # M1 requested zero at j=145 but proposed PROBE again at j=146.
    _,long=find("test1a","R1m15-L-R1M1")
    for single in (False,True):
        rows.append(force("test1a",long,146,STOP,single=single,tag="After"))
    # Additional neighbors around the early departure actually chosen by M1.
    for road in ("S09","L"):
        _,r=find("test1a","R1m15-"+road+"-R1M1")
        for wait in (0,1,2):
            rows.append(force("test1a",r,138,GO if road=="S09" else STOP,wait,tag="Near"))
        rows.append(force("test1a",r,138,PROBE,single=True,tag="Once"))
    plan("deviation1",rows)


def bridge1():
    """Actual R1 M2 histories, including A0 regression and the late S09/L fork."""
    inverse=[]
    for road in ("S09","L"):
        key="Ap-"+road+"-R1M2"
        _,route=find("test1a",key)
        d=log("test1a",key,150)
        assert (d.chosen.iloc[136:145]==PROBE).all()
        for j in range(141,148):
            if road=="S09" and j==145:
                continue  # already executed by the R1 M2 S09 parent
            inverse.append(force("test1a",route,141,GO if road=="S09" else STOP,j-141,tag="Ap"))
        inverse.append(force("test1a",route,143,GO if road=="S09" else STOP,single=True,tag="Ap"))
        if road=="L":
            inverse.append(force("test1a",route,143,GO,tag="ApNeg"))
    # Measured GO history reaches its first legal differential at 145.
    # A STOP proposed on 145 is sent on 146. Only one side needs braking;
    # the other already has a qualified complete B1 trajectory.
    _,long=find("test1a","R1m145-L-R1M2")
    d=log("test1a",long.key,148)
    assert (d.chosen.iloc[137:147]==GO).all()
    for j in range(142,148):
        inverse.append(force("test1a",long,j,STOP,tag="Late"))
    inverse.append(force("test1a",long,145,STOP,single=True,tag="Late"))
    for lead in (5,6,7):
        inverse+=go_prefix("test1a","R1M2","R1m145",137,lead,150-lead)
    return inverse


def test_repair():
    from round_cobra_probe import runset, model
    models={n:model("fit1repair",n) for n in ("Repair","RepairAux")}
    test=runset(["A","Am","Ap","Ad"]+groups("R1"),models,["S09","L"])
    plan("repairtest",test+bridge1())


if __name__=="__main__":
    repair1()
