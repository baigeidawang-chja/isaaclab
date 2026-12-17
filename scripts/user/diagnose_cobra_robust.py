"""R7 read-only wheel-end diagnostics. Endpoints are one-based; control labels are zero-based."""
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from run_cobra_robust import read, stage, finished, digest, write
from analyze_cobra_settled import a, Trace, old, csv, seal, contact_gate
import analyze_cobra_robust as run
from cobra_flex.robust_plan import MODEL, REFERENCE, Route, MEDIA, KNOWN
from cobra_flex.protocol import WHEELS

NAMES=("FL","FR","RL","RR")
HISTORY=[("R0",REFERENCE,"pure"),("R1",REFERENCE,"task"),("R2",REFERENCE,"task"),
         ("R3+",REFERENCE,"pure"),("R3-",REFERENCE,"pure"),("R3+","HU-200","task")]


def table(folder,name):
    return pd.read_csv(folder/(name+".csv"),float_precision="round_trip")


def get_trace(row):
    t=Trace(Path(row.path),row.trace)
    assert t.i==row.slot
    return t


def identity(t):
    return ".".join(map(run.h,(t.x,t.y,t.z,t.settle,old.packet_trace(t))))


def extract(t,center,label,tables):
    x=t.x
    q=round(center/a.DT)-1
    sent=old.packet_trace(t)
    for i in range(max(0,q-1000),min(len(x),q+1001)):
        vel=x[i,7:10].astype(float)
        fields=dict(id=t.key,event=label,step=i+1,tick=i//100,time_s=(i+1)*a.DT,ms=(i-q)/2,
                    update=int(i%2==0),along=vel@a.TANGENT,cross=vel[1],yaw=t.y[i],
                    root_mm=(t.pos[i+1]-t.pos[q])*1000)
        for j,w in enumerate(NAMES):
            val=dict(sent=sent[i//100,j],ramp=x[i,23+j],w=x[i,11+j],before=x[i-1,11+j],angle=x[i,15+j],
                integral=x[i,39+j],request=x[i,27+j],limited=x[i,31+j],submitted=x[i,35+j],
                world_Z=x[i,19+j],up=t.z[i,j,0],patch=t.z[i,j,1],down=t.z[i,j,2])
            fields.update({w+"_"+name:y for name,y in val.items()})
        tables["context"].append(fields)
        if abs(i-q)<=100:
            tables["close"].append(fields)
    for span,sel in (("pre50",slice(q-100,q)),("event",slice(q,q+1)),("post50",slice(q+1,q+101)),
                     ("pre500",slice(q-1000,q)),("post500",slice(q+1,q+1001))):
        z=x[sel]
        for j,w in enumerate(NAMES):
            f=z[:,19+j]
            tables["local"].append(dict(id=t.key,event=label,center_s=center,span=span,wheel=w,
                min_w=z[:,11+j].min(),max_w=z[:,11+j].max(),min_Z=f.min(),max_Z=f.max(),mean_Z=f.mean(),
                low_steps=(f<=.01).sum(),integral=z[-1,39+j],delta_I=z[-1,39+j]-z[0,39+j],
                max_req=abs(z[:,27+j]).max(),max_submitted=abs(z[:,35+j]).max(),
                clipped_steps=(abs(z[:,27+j]-z[:,31+j])>1e-7).sum(),peak_ramp=abs(z[:,23+j]).max()))


def wheel_check(t,tables,expected=None,interrupted=False):
    x=t.x
    breaks=[]
    j=t.k*100
    assert len(x)==j+60000
    active=~t.d.applied.to_numpy(bool)[t.k:]
    assert bool(active.any())==interrupted
    np.testing.assert_array_equal((old.packet_trace(t)[t.k:]>0).any(axis=1),active)
    z=a.stopping(t.key,x,t.y,t.pos,t.k/20,len(x),breaks,"long")
    np.testing.assert_array_equal(x[::2,23:],x[1::2,23:])
    if expected:
        np.testing.assert_allclose([len(breaks),1000*sum(b["duration_s"] for b in breaks)],expected)
        assert all(b["wheel_ids"]=="front_left" for b in breaks)
    for b in breaks:
        lo=round(b["first_s"]/a.DT)-1
        hi=round(b["last_s"]/a.DT)
        w=x[lo:hi,11]
        peak=lo+np.argmax(abs(w))
        b.update(step=lo+1,tick=lo//100,FL_signed_peak=x[peak,11],peak_step=peak+1,peak_s=(peak+1)*a.DT,
                 first_update=lo%2==0,peak_update=peak%2==0,first_Z=x[lo,19],peak_Z=x[peak,19],
                 first_I=x[lo,39],pre_I=x[lo-1,39],first_req=x[lo,27],first_T=x[lo,35])
        tables["wheel_events"].append(b)
    c=round(z["confirm_s"]/a.DT) if z["confirm_s"] else None
    pos=t.pos[c:] if c else None
    tables["wheel_summary"].append(dict(id=t.key,path=str(t.path),slot=t.i,send_s=t.k/20,
           count=len(breaks) if c else None,total_ms=sum(b["duration_s"] for b in breaks)*1000 if c else None,
           longest_ms=max((b["duration_s"]*1000 for b in breaks),default=0) if c else None,
           events_net_mm=sum(b["net_mm"] for b in breaks) if c else None,
           max_event_speed=max((b["peak_speed"] for b in breaks),default=None),
           max_event_yaw=max((b["peak_yaw"] for b in breaks),default=None),
           first_break_s=z["hold_exit_s"],confirmed_s=z["confirm_s"],
           peak_FL=abs(x[c-1:,11]).max() if c else None,
           drift_mm=(pos[-1]-pos[0])*1000 if c else None,
           advance_mm=(pos.max()-pos[0])*1000 if c else None,
           rollback_mm=(np.maximum.accumulate(pos)-pos).max()*1000 if c else None,
           margin_mm=z["dmin_mm"],contact=contact_gate(x),point_detail=None,
           saturated_steps=(abs(x[c-1:,27:31]-x[c-1:,31:35])>1e-7).any(1).sum() if c else None))
    return breaks


def wheels(root):
    tables=defaultdict(list)
    anchors={"R1":(8,28),"R3+":(6,15.5),"R3-":(6,11)}
    seen={};passed=[];centers=[]
    cars=[run.historical(c,"O070",n,m) for c,n,m in HISTORY]
    for st in ("freeze","audit"):
        df=table(stage(root,st),"conditions")
        for r in df[(df.medium=="O070")&(df.network==MODEL)].itertuples():
            if r.first_packets==600 and pd.notna(r.hold_exit_s):
                cars.append(get_trace(r))
    for t in cars:
        key=identity(t)
        tables["dedup"].append(dict(id=t.key,rep=seen.setdefault(key,t.key),identity=key))
        if seen[key]!=t.key:
            continue
        ref=next((k for k in anchors if t.key.startswith("O070-"+k+"_HU-300")),None)
        events=wheel_check(t,tables,anchors.get(ref))
        if events:
            worst=max(events,key=lambda b:b["peak_wheel"])
            for label,at in (("first",events[0]["first_s"]),("peak",worst["peak_s"])):
                extract(t,at,label,tables)
                centers.append((t.key,label,at-t.k/20))
        else:
            passed.append(t)
    for t in passed:
        for key,label,offset in centers:
            extract(t,t.k/20+offset,label+"-aligned-"+key,tables)
    for name,rows in tables.items():
        csv(rows,name)
    seal(physical=len(seen),vehicles=len(cars),events=len(tables["wheel_events"]),points=False,
         rows=len(tables["close"]))

def diagnose(root,out,task):
    if task=="wheels":
        return wheels(root)
    from summarize_cobra_robust import summarize
    summarize(root,out)
