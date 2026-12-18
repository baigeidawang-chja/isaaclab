"""4F-2A-R development endpoints. S is computed without any change by retreat_score."""
import numpy as np

from .retreat_score import first, stamp, at, longest
from .risk_stop import tolerance, hold_runs


def confirmation(mask):
    runs=hold_runs(mask)
    i=next((c for _,_,c in runs if c is not None),None)
    broken=None if i is None else first(~mask[i:])
    stop=bool(i is not None and i<=25999 and len(mask)-1-i>=4000 and broken is None)
    return i,None if broken is None else i+broken,stop


def layers(t,row,passive,axis,legacy,gate,events):
    x=t.x[-30000:]
    y=t.y[-30000:]
    z=t.z[-30000:]
    act=t.u[-300:]
    if not (len(act)==300 and np.isfinite(act).all()):
        raise ValueError("Missing actual command")
    zero=np.all(act==0,1).repeat(100)
    g=(x[:,3:7]<.30).all(1)
    upstream=(z[:,:,0]>.01).all(1)
    other=(z[:,:,1:]>.01).any((1,2))
    slow=tolerance(x,y,axis)
    motion=g&~other&zero&slow
    ci,exit_i,hold=confirmation(motion)
    gi=first(g)
    forward=1000*(x[:,:3]@axis)
    offset=(passive[:,:3]@axis)*1000-forward
    support=x[:,19:23]>.01
    lost=~support[:,:2].any(1)|~support[:,2:].any(1)
    long_gap=any(longest(~on)>4 for on in support.T)
    hazard=bool(lost.any() or long_gap)
    for kind,mask in dict(motion=motion,after_break=np.zeros_like(motion) if ci is None else
                           (~motion&(np.arange(len(motion))>ci)),missing=~support.all(1),
                           non_upstream=other).items():
        for l,r,_ in hold_runs(mask):
            events.append(dict(key=t.key,kind=kind,first=stamp(l),last=stamp(r-1),
                world_first=36.85+stamp(l),world_last=36.85+stamp(r-1),samples=r-l,
                duration_ms=(r-l)/2,span_ms=(r-l-1)/2))
    def cause(i):
        if i is None:
            return None
        return "+".join(k for k,ok in dict(clear=g[i],other=not other[i],zero=zero[i],
            wheel=np.max(abs(x[i,11:15]))<=.20,yaw=abs(y[i])<=.05,
            body=np.hypot(x[i,7:10]@axis,x[i,8])<=.01).items() if not ok)
    post=None if ci is None else gate(x[ci:])
    term=bool(upstream[-1] and not other[-1])
    # Intentional testing cannot count as autonomous; report its kinematics separately.
    ok=bool(row["safe"] and row["permission"] and row["contribution"] and not row["reentry"]
            and row["first_H"] is not None and hold and t.stop["strict_hold"] and row["prefix_contact"])
    teacher=bool(ok and row["contact"] and term and not hazard and not row["external"] and not t.job.override)
    row.update(stopped=legacy["stopped"],recovered=legacy["recovered"],motion=ok,
         motion_confirm=stamp(ci),motion_break=stamp(exit_i),motion_reason=cause(exit_i),
         motion_hold=hold,continuous_ms=max(0,longest(motion)-1)/2,
         final_span_ms=max(0,np.logical_and.accumulate(motion[::-1]).sum()-1)/2,
         continuous_support=bool(ci is not None and upstream[ci:].all()),
         motion_drift_mm=None if ci is None else forward[-1]-forward[ci],
         extra_motion_mm=at(offset,ci),terminal_support=term,support_post=post,
         ever_support=bool((upstream&~other).any()),lost_axle_n=int(lost.sum()),hazard=hazard,
         unresolved_n=int((~support.all(1)).sum()),teacher=teacher,
         after_clear_other=bool(gi is not None and other[gi:].any()),
         geometric_over_mm=None if gi is None else forward[gi]-forward[gi:].min(),
         autonomous_motion=False)
    return row


def candidates(rows):
    # Rank only continuous R-then-H branches; unknown neighbor is distinct from a known failure.
    pool={r["R"]:r for r in rows if r["first_R"]==.05 and r["switches"]==2 and r["safe"]
          and r["contribution"] and not r["reentry"] and r["exclusive"] and not r["external"]}
    def key(r):
        n=r["R"]
        def neighbor(j):
            if j in pool:
                return "yes"
            return "no" if any(x["R"]==j and x["switches"]==2 and x["first_R"]==.05 for x in rows) else "NA"
        r["neighbors"]="/".join(neighbor(j) for j in (n-1,n+1))
        e=r["eps_mm"]
        def val(x):
            return 1e9 if x is None else round(x/e) if e else x
        return (not r["teacher"],not r["motion"],not r["contact"],not r["terminal_support"],
                not r["usable"],r["neighbors"]!="yes/yes",val(r["over_mm"]),
                val(None if r["motion_drift_mm"] is None else abs(r["motion_drift_mm"])),
                r["motion_confirm"] or 100,r["switches"],n)
    return sorted(pool.values(),key=key)


def counterfactual(actual,preferred):
    if len(actual)!=300 or len(preferred)!=300 or actual[0] or preferred[0]:
        raise ValueError("Bad handoff")
    i=first(np.array(actual)!=np.array(preferred))
    if i is None:
        return None
    return i-1,"".join("R" if x else "H" for x in actual[1:i])
