"""Offline endpoints only. Keep the legacy estimator and the physical tests separate."""
import numpy as np
from .risk_stop import tolerance,hold_runs
from .night_recovery import evaluate_exit
from .coordination import boundary

DT=.0005


def first(mask):
    k=np.flatnonzero(mask)
    return int(k[0]) if len(k) else None


def stamp(k):
    return None if k is None else (k+1)*DT


def longest(mask):
    return max((b-a for a,b,_ in hold_runs(mask)),default=0)


def at(x,i):
    return None if i is None else float(x[i])


def score(x,z,y,cmd,initial,passive,axis,eps,radius,*,permission,protected,external,cover):
    if not (x.shape==passive.shape==(30000,43) and z.shape==(30000,4,3)
            and np.isfinite(z).all() and np.isfinite(initial).all()):
        raise ValueError("Incomplete endpoints")
    edge=boundary(x).any()
    legacy=evaluate_exit(x,y,z[:,:,0],cmd,passive,axis,permission=permission,protected=protected,
                         edge=edge,external_brake=external,radius=radius)
    neg=(cmd<0).all(1)
    zero=(cmd==0).all(1)
    legal=((neg|zero).all() and (cmd==cmd[:,:1]).all() and (abs(cmd)*radius<=.05).all())
    rear=1000*(.30-x[:,5:7].astype(float).max(1))
    load=z>.01
    geom=(x[:,3:7]<.30).all(1)
    exclusive=load[:,:,0].all(1)&~load[:,:,1:].any((1,2))
    clear=geom&exclusive
    rear_strip=load[:,2:,1:].any((1,2))
    mixed=(load.sum(2)>1).any(1)
    start=bool((initial[3:5]>=.30).any() and (initial[5:7]<.30).all())
    safe=bool(start and (rear>0).all() and not rear_strip.any() and not edge and legal)
    slow=tolerance(x,y,axis)
    complete=clear&zero&slow
    runs=hold_runs(complete)
    ci=next((c for _,_,c in runs if c is not None),None)
    interruptions=[]
    if ci is not None:
        for left,right,_ in hold_runs(~complete[ci:]):
            k=left+ci
            reason=[label for label,ok in (
                ("geometry",geom[k]),("load",exclusive[k]),("target",zero[k]),
                ("yaw",abs(y[k])<=.05),("omega",max(abs(x[k,11:15]))<=.20),
                ("speed",np.hypot(x[k,7:10]@axis,x[k,8])<=.01)) if not ok]
            interruptions.append(dict(start_s=stamp(k),end_s=stamp(ci+right-1),
                                      samples=right-left,reason="+".join(reason)))
    hold=ci is not None and len(x)-ci-1>=4000 and not interruptions
    d=(initial[:3].astype(float)@axis-x[:,:3]@axis)*1000
    delta=(passive[:,:3]@axis-x[:,:3]@axis)*1000
    speed=x[:,7:10]@axis
    omega=(x[:,11:15]<0).all(1)
    torque=(x[:,35:39]<0).all(1)
    beyond=delta-delta[0]>.001
    strict=neg&omega&torque&(speed<0)&beyond
    assert bool(strict.any())==legacy["active"]
    extra=(delta>max(5,3*eps))&np.maximum.accumulate(neg)
    response=neg&(speed<0)&omega
    paired=bool(response.any() and longest(extra)>=101 and
                np.any(x[:,35:39]!=passive[:,35:39]))
    quality=bool(protected and safe and permission and not external and paired and hold)
    idx=first(clear)
    gi=first(geom)
    stable=first(np.minimum.accumulate(clear[::-1])[::-1])
    r=neg[::100]
    zeroes=np.flatnonzero(np.diff(r.astype(int))<0)+1
    switches=np.diff(r.astype(int))!=0
    if not permission or external:
        reason="dispatch"
    elif not protected or not safe:
        reason="unsafe"
    elif not paired:
        reason="passive/no contribution"
    elif idx is None:
        reason="no exclusive clearance"
    elif ci is None:
        reason="no confirmation"
    elif interruptions:
        reason="interrupted:"+interruptions[0]["reason"]
    elif not hold:
        reason="too late"
    else:
        reason="usable"
    row=dict(safe=safe,exclusive=bool(clear.any()),hold=hold,contribution=paired,
        usable=quality,reason=reason,permission=permission,external=external,override=int(cover),
        strict=legacy["recovered"],active=legacy["active"],start=start,edge=bool(edge),
        rear_mm=rear.min(),rear_s=stamp(int(rear.argmin())),rear_strip_ms=rear_strip.sum()*.5,
        mixed_ms=mixed.sum()*.5,first_mix_s=stamp(first(mixed)),geom_s=stamp(gi),clear_s=stamp(idx),
        stable_s=stamp(stable),clear_end=bool(clear[-1]),reentry=bool(gi is not None and not geom[gi:].all()),
        first_loss_s=None if idx is None else stamp(first((np.arange(len(x))>idx)&~exclusive)),
        confirm_s=stamp(ci),interruptions=None if ci is None else len(interruptions),
        break_s=interruptions[0]["start_s"] if interruptions else None,
        hold_ms=longest(complete)*.5,
        R=int(r.sum()),duration_s=float(r.sum())*.05,first_R=None if not r.any() else first(r)*.05,
        first_H=zeroes[0]*.05 if len(zeroes) else None,last_H=zeroes[-1]*.05 if len(zeroes) else None,
        switches=int(switches.sum()),peak_mm=d.max(),net_mm=d[-1],eps_mm=eps,
        extra_clear_mm=at(delta,idx),extra_stop_mm=at(delta,ci),extra_mm=delta[-1],
        extra_span_ms=max(0,longest(extra)-1)*.5,
        clearance_mm=(.30-float(x[-1,3:7].max()))*1000,
        over_mm=None if idx is None else d[idx:].max()-d[idx],
        lateral_mm=1000*(x[-1,1]-initial[1]),heading_rad=x[-1,10]-initial[10],
        drift_up_mm=None if ci is None else d[-1]-d[ci],tail_mm_s=(d[-1]-d[-10001])/5,
        min_speed=speed.min(),max_torque_change=np.max(abs(x[:,35:39]-passive[:,35:39])))
    for name,mask in dict(command=neg,omega=omega,torque=torque,body=speed<0,delta=beyond,
                          simultaneous=strict,drive=response).items():
        row[name+"_s"]=stamp(first(mask))
        row[name+"_n"]=int(mask.sum())
        row[name+"_ms"]=longest(mask)*.5
    return row,legacy,interruptions


def rank(row):
    if row["usable"]:
        e=row["eps_mm"]
        distance=row["over_mm"]
        return (0,not row["contact"],not row["strict"],round(distance/e) if e else distance,
                row["confirm_s"],row["switches"],row["R"])
    return (1,not row["safe"],not row["exclusive"],-row["hold_ms"],
            max(0,-row["clearance_mm"]),row["R"])
