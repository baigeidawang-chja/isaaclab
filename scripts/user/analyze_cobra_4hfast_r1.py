"""Read-only R1 time-aligned measurements; no simulator imports."""
import numpy as np
from run_cobra_4hfast_r1 import ROOT, REG, PACK, read, checked, sha, store, DRY
from analyze_cobra_4hfast import load_slot, index, longest, contact, DT, read_radius, parking, segment
from cobra_flex.flow4h_r1.plan import tangent
from cobra_flex.flow4h_r1.signals import outcome


def dry_result(o,d,grade):
    x=d["raw"]
    axis=tangent(grade)
    t=(np.arange(len(x))+1)*DT
    k=(t>4)&(t<=10)
    late=(t>7)&(t<=10)
    l=x[:,1]
    yaw=d["extra"][:,0]
    diff=lambda z:z[:,1::2].mean(1)-z[:,::2].mean(1)
    target=diff(d["wire"])[80:200]
    want=np.array([q["request_delta"] for q in o[79:199]])
    assert max(abs(target-want))<=np.pi/300+1.e-8
    actual=diff(x[:,11:15])
    sign=np.sign(want[0])
    sat=(abs(x[:,27:31]-x[:,31:35])>1.e-6)
    turn_axis=x[:,7:10].astype(float)@axis
    w=float(yaw[late].mean())
    v=float(turn_axis[late].mean())
    angle=np.unwrap(x[:,10])
    deg=np.rad2deg(angle-angle[7999])
    first=index((deg*sign>=1.)&k)
    support=(x[:,19:23]>.01)
    norm=(x[:,3:7]*(-grade*.01)+d["extra"][:,5:9]*np.hypot(1.,grade*.01))
    return dict(grade=grade,requested=want.mean(),sent=target.mean(),measured=actual[late].mean(),
        requested_yaw=np.mean([q["yaw"] for q in o[79:199]]),yaw=w,speed=v,angle=deg[19999],
        delay_1deg_s=None if first is None else t[first]-4,late_yaw_sd=yaw[late].std(),
        curvature=w/v if abs(v)>.02 else None,radius=v/w if abs(v)>.02 and sign*w>.005 else None,
        drift=(x[19999,:3]-x[7999,:3])@axis,peak_y=abs(l[k]).max(),imu=np.mean(d["rx"][30:60,0]),
        saturated=sat[late].mean(),gap_all_ms=.5*longest(~support.any(1)),
        min_height=norm.min(),max_height=norm.max(),**contact(x,d["tiles"]))


def data(tag,test=False):
    folder,cfg=checked(tag)
    if cfg["stage"]=="collect" and cfg["cases"][0]["split"]=="test" and not test:
        raise RuntimeError("isolated test")
    done=read(folder/"done.json")
    assert cfg["grade"] in (0,8)
    runtime=read(folder/"runtime.json")
    assert runtime["full_config_equal"] and runtime["source_USD_equal"] and not runtime["iq_valid"]
    for i,c in enumerate(cfg["cases"]):
        o,d=load_slot(folder,i)
        assert done[c["name"]]==dict(k=len(o)-1,reason=o[-1]["done"])
        assert len(d["raw"])==100*len(o) and o[-1]["done"]
        yield c,o,d,cfg


def process(a):
    if a.stage=="analyze":
        for c,o,d,cfg in data(a.tag):
            if c["method"] in DRY:
                v=dry_result(o,d,cfg["grade"])
                print(c["name"],{k:round(float(v[k]),5) for k in ("sent","measured","yaw","angle","peak_y","drift","saturated","imu","gap_all_ms","max_height")},max(v["gap_ms"]))
            elif c["method"]=="collect":
                y,v=outcome(o,d,tangent(8))
                print(c["name"],len(o),(y==1).sum(0),v["onsets"],v["violations"])
            else:
                from review_cobra_4hfast_r1 import assess
                print(c["name"],assess(c,o,d)["summary"])
        return
    if a.stage in ("fit","test"):
        from fit_cobra_4hfast_r1 import learn
        return learn(a)
    from review_cobra_4hfast_r1 import finalize
    finalize(a)
