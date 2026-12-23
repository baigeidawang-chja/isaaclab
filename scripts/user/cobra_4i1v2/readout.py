"""Pilot replay vs full deterministic deployment. No parameter update or hidden point access."""
from calibrate import *


def inspect(tag,model,record=False):
    points={}
    # From round 9, collect no-threshold trajectories to inspect scores
    # beyond the first threshold crossing. No action from these enters PPO.
    cfg=read(ROOT/tag/"launch.json")
    uncut=any(c["method"]=="argmax" and c["scene"]=="S5" for c in cfg["cases"])
    for c,q in curves(tag,model):
        if c["method"]=="argmax" and not uncut:
            continue
        scores=points.setdefault(round(c["offset"]*1e6),{})
        if c["scene"] not in scores or c["method"]=="argmax":
            scores[c["scene"]]=q
            if uncut and c["method"]=="argmax" and c["scene"]=="S5":
                scores.pop("S6",None)
    assert all(set(scores)>={"S1","S2","S3","SR","S4"} for scores in points.values())
    choices=[]
    peaks=[q.max() for p in points.values() for q in p.values()]
    for x,y in zip(sorted(set(peaks)),sorted(set(peaks))[1:]):
        t=float((x+y)/2)
        def count(names):
            return sum(q.max()>=t for scenes in points.values() for scene,q in scenes.items() if scene in names)
        c=count(["S4"])+(count(["S5"]) if uncut else .5*count(["S5","S6"]))
        f=count(["S1","S2"])
        side=count(["S3","SR"])
        choices.append(dict(candidate=t,separation=(y-x)/t,n=len(points),visible=c,wrong=f,side=side,
                            order=(2*c-2*f-side,c,-f,-side,(y-x)/t)))
    if not choices:
        print("No separation")
        return
    z=max(choices,key=lambda q:q["order"])
    for p,scores in points.items():
        print(p,"max per mille",*[f"{s}:{q.max()*1000:.4f}@{q.argmax()}" for s,q in sorted(scores.items())],
              "first on S4",index(scores["S4"]>=z["candidate"]))
    print("DEV replay only",z)
    if record:
        put(ROOT/tag/(model+"_pilot.json"),dict(scores=choices,peaks=peaks,selection=z))
    return z


if __name__=="__main__":
    restrict(ROOT)
    inspect(*sys.argv[1:3],record="--record" in sys.argv)
