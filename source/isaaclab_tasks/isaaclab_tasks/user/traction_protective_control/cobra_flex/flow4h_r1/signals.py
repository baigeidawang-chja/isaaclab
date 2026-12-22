"""Supervision from complete B1 intervals; inputs contain no task phase, pose or future values."""
import numpy as np
from ..risk_stop import hold_runs


def received(rx,previous,ref,t):
    wheels=rx[2:].reshape(4,5)
    assert (wheels[:,1]<=wheels[:,2]+1e-10).all() and (wheels[:,2]<=t+1e-10).all()
    valid=wheels[:,3]>0
    age=t-wheels[:,1:3]
    assert (age[valid,0]<=.20001).all()
    fields=np.c_[wheels[:,0],age,wheels[:,3:]]
    fields[~valid]=0.
    return np.r_[rx[:2],fields.ravel(),previous,ref].astype(np.float32)


def points(rows,d):
    x=np.stack([received(row,d["wire"][k-1] if k else np.zeros(4),rows[k]["original"],k*.05)
                for k,row in enumerate(d["rx"])])
    assert x.shape==(len(rows),27) and np.isfinite(x).all()
    return x


def labels(progress,ref,lateral,psi,valid):
    """k indexes the interval about to run. Strict >2s occurs at the 41st end."""
    n=len(ref)
    k=np.arange(n)
    on=(ref>0)&valid
    bad=on&(progress<ref*.5)&(k>=80)
    flags=np.stack([abs(progress-ref)>np.maximum(.03,ref*.25),abs(lateral)>.05,abs(psi)>np.deg2rad(5)])
    err=on&flags.any(0)
    danger=[(i,j) for i,j,_ in hold_runs(bad) if j-i>=20]
    violations=[(i,j) for i,j,_ in hold_runs(err) if j-i>40]
    # Each run contributes only one event. Already-failed frames are censored.
    targets=np.full((n,2),-1,dtype=np.int8)
    for column,width in enumerate((40,60)):
        if n>=width:
            complete=np.lib.stride_tricks.sliding_window_view(on,width).all(1)
            targets[np.flatnonzero(complete),column]=0
    for i,j in danger:
        mask=(k>=i-20)&(k<i)&(targets[:,0]>=0)
        targets[mask,0]=1
    for i,j in violations:
        mask=(k>=i+41-60)&(k<i+41)&(targets[:,1]>=0)
        targets[mask,1]=1
    for i,j in danger:
        targets[i:j,0]=-1
    for i,j in violations:
        targets[i+41:j,1]=-1
    targets[:39]=-1
    return targets,dict(onsets=[i for i,j in danger],confirm=[i+20 for i,j in danger],
                       violations=[i+41 for i,j in violations],violation_start=[i for i,j in violations],
                       causes=[np.flatnonzero(flags[:,i:i+41].any(1)).tolist() for i,j in violations],
                       insufficient_s=.05*sum(j-i for i,j in danger),worst_tracking_s=.05*max(
                           (j-i for i,j,_ in hold_runs(err)),default=0))


def outcome(rows,d,axis):
    x=d["raw"]
    pos=x[99::100,:3].astype(float)@axis
    ref=np.array([q["original"] for q in rows])
    pose=np.array([q["p"] for q in rows])
    progress=(pos-pose[:,0])/.05
    # Evaluate lateral/heading at the end of the same control interval.
    ok=(d["rx"][:,2:].reshape(len(ref),4,5)[:,:,3]>0).all(1)
    return labels(progress,ref,x[99::100,1],x[99::100,10],ok)
