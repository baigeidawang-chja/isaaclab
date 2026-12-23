"""Choose a *single* dev level from frozen, uncalibrated on-vehicle prefixes.

The prior readout on inherited histories remains diagnostic only. No physical
tag, offset, encounter tick or script is used during deployment.
"""
from collections import defaultdict
import sys

import numpy as np
from setup_iv import ROOT, allowed, read, put, sha
from light import load


def select(points):
    required={"S1","S2","S3","SR","S4","S5","S6"}
    assert len(points)==4 and all(set(p)==required for p in points.values())
    levels=sorted({score for point in points.values() for score in point.values()})
    grid=[]
    for lo,hi in zip(levels,levels[1:]):
        level=(lo+hi)*.5
        def count(names):
            return sum(p[n]>=level for p in points.values() for n in names)
        covered=count(("S4",))+.5*count(("S5","S6"))
        bad=count(("S1","S2"))
        lateral=count(("S3","SR"))
        score=[2*covered-2*bad-lateral,covered,-bad,-lateral,(hi-lo)/level]
        grid.append(dict(candidate=level,visible=covered,wrong=bad,side=lateral,order=score))
    return max(grid,key=lambda p:p["order"]),grid


def record(tag):
    folder=ROOT/tag
    cfg=read(folder/"launch.json")
    assert allowed() and not (ROOT/"freeze.json").exists()
    assert cfg["stage"]=="dev" and cfg["compact"] and 200<=cfg["cut"]<=600
    assert read(folder/"exit.json")["ok"] and (folder/"replay.json").exists()
    assert not any(cfg["levels"].values())
    data=defaultdict(lambda:defaultdict(dict))
    for i,c in enumerate(cfg["cases"]):
        assert c["method"]=="C" and c["group"] in ("dev","public") and c["clock"]=="N"
        ck=c["checkpoint"]
        assert sha(ROOT/"weights"/(ck+".pt"))==cfg["weights"][ck]
        point=data[ck][c["name"].split("_")[1]]
        o,d=load(folder,i)
        assert o[-1]["done"]=="cut" and all(r.get("d")!=2 for r in o)
        assert c["scene"] not in point
        point[c["scene"]]=max(r["prob"][2] for r in o if "d" in r and not r.get("bootstrap"))
    for ck,points in data.items():
        best,grid=select(points)
        print(ck,best)
        put(folder/(ck+"_pilot.json"),dict(scores=grid,selection=best,peaks=points,tag=tag,ck=ck))


if __name__=="__main__":
    record(sys.argv[1])
