"""Same-endpoint force consistency and raw 0.5 ms wheel events; no control feedback."""
import numpy as np
import pandas as pd
from run_cobra_coherent import read
import analyze_cobra_risk as a
from analyze_cobra_first import contact_gate,failures

W=("FL","FR","RL","RR")


def contact(t,rows,gaps):
    mapping=read(t.path/"filters.json")
    prefix=t.init["roots"][t.i]
    assert len(set(mapping["ids"]))==len(mapping["paths"])
    assert len(set(mapping["paths"]))==len(mapping["paths"])
    n=a.geometry_limit(t.x) or len(t.x)
    assert len(t.x)==100*len(t.d)==len(t.z)
    raw=t.x[:n,19:23]
    matrix=t.z[:n].sum(2)
    assert np.isfinite(matrix).all()
    both=(raw[:,:2]>.01).any(1)&(raw[:,2:]>.01).any(1)
    for i,w in enumerate(W):
        j=4*t.i+i
        path=mapping["paths"][j]
        assert path==prefix+"/Cobra/wheel_"+w
        assert mapping["filters"][j]==[prefix+"/ground/"+name for name in ("approach","strip","exit")]
        ok=raw[:,i]>.01
        missing=a.runs(~ok)
        durations=[stop-start for start,stop in missing]
        longest=max(durations,default=0)
        missing_indices=np.flatnonzero(~ok)
        exhaustion=missing_indices[n//20] if len(missing_indices)>n//20 else None
        bad=next((lo for lo,hi in missing if hi-lo>4),None)
        peak=next((lo for lo,hi in missing if hi-lo==longest),None)
        def second(v):
            return (v+1)*a.DT if v is not None else None
        for lo,hi in missing:
            if hi-lo>4 or not both[lo:hi].all() or (exhaustion is not None and lo<=exhaustion<hi):
                gaps.append(dict(id=t.key,slot=t.i,wheel=w,first_step=lo+1,last_step=hi,
                    start=second(lo),end=hi*a.DT,ms=(hi-lo)*.5,axle_loss=not both[lo:hi].all(),
                    z_max=raw[lo:hi,i].max(),tile_max=matrix[lo:hi,i].max()))
        rows.append(dict(id=t.key,slot=t.i,n=n,wheel=w,path=path,view_id=mapping["ids"][j],
             capacity=32*len(mapping["paths"]),source=str(t.path),min_z=raw[:,i].min(),tile_min=t.z[:n,i].min(),
             load_frac=ok.mean(),both_axles=both.mean(),max_gap_ms=longest*.5,
             longest_start=second(peak),first_gap_start=second(bad),first_gap_fail=second(None if bad is None else bad+4),
             fraction_fail=second(exhaustion),first_axis_fail=a.onset(~both,1,a.DT),
             joint_zero=((raw[:,i]==0)&(matrix[:,i]==0)).sum(),
             max_difference=abs(raw[:,i]-matrix[:,i]).max(),
             threshold_disagreements=np.count_nonzero(ok!=(matrix[:,i]>.01)),gate=contact_gate(t.x[:n]),**failures(t.x[:n])))


def event_frame(t,n):
    x=t.x[:n]
    idx=np.arange(n)
    y=pd.DataFrame(dict(time=(idx+1)*a.DT,step=idx+1,tick=idx//100,along_m_s=x[:,7:10]@a.TANGENT,
                       lateral_m_s=x[:,8],yaw_rad_s=t.y[:n],travel_mm=1000*(t.pos[1:n+1]-t.origin),
                       rl_mm=(.30-x[:,5].astype(float))*1000,rr_mm=(.30-x[:,6].astype(float))*1000))
    for j,w in enumerate(W):
        y[w+"_target"]=t.d[a.WHEELS[j]+"_sent"].to_numpy()[idx//100]
        for label,c in (("omega",11),("z_N",19),("ramp",23),("request_Nm",27),("limited_Nm",31),
                        ("torque_Nm",35),("integral_Nm",39)):
            y[w+"_"+label]=x[:,c+j]
        for h,label in enumerate(("up_N","strip_N","down_N")):
            y[w+"_"+label]=t.z[:n,j,h]
    return y


def motion(t,notes):
    k=t.k
    n=a.geometry_limit(t.x) or len(t.x)
    if k is None:
        return
    send=k/20
    x=t.x[:n]
    changes=[]
    st=a.stopping(t.key,x,t.y[:n],t.pos[:n+1],send,n,changes,"observed")
    conf=st["confirm_s"]
    if conf is None:
        st["hold_breaks"]=None
    start=round(conf/a.DT) if conf is not None else n
    observed=start<n
    v=x[start:,7:10].astype(float)
    quiet=np.hypot(v@a.TANGENT,v[:,1])<=.01
    d=np.diff(t.pos[start:n+1])*1000
    pos=t.pos[start:n+1]*1000
    release=next((i/20 for i in range(k,len(t.d)) if not t.d.request[i]),None)
    positive=next((i/20 for i in range(k,len(t.d)) if t.d.velocity[i]>0),None)
    latched=t.key.endswith("-Z") or t.key.startswith("O070-L") or "Long115" in t.key
    row=dict(id=t.key,source=str(t.path),send=send,lead=7.2195-send,role="reference" if latched else "actor",
             end=n*a.DT,full=n>=(k+600)*100,first_release=release if not latched else None,
             first_positive=positive,rear=t.rear,upstream_send=(t.z[k*100,2:,0]>.01).all(),
             no_strip=not (t.z[:n,2:,1]>.01).any(),contact=contact_gate(x),**st)
    if observed:
        row.update(post_peak_mm=pos.max()-pos[0],post_rollback_mm=(np.maximum.accumulate(pos)-pos).max(),
                   slow_backward_mm=-d[quiet&(d<0)].sum(),post_positive_mm=d[d>0].sum(),slow_frac=quiet.mean())
    notes["consequences"].append(row)
    for j,w in enumerate(W):
        omega=abs(x[start:,11+j])
        runs=a.runs(omega>.20)
        ms=[(b-a0)*.5 for a0,b in runs]
        notes["wheels"].append(dict(id=t.key,wheel=w,events=len(ms) if observed else None,
            total_ms=sum(ms) if observed else None,peak=omega.max() if observed else None,
            largest_over=max(0,omega.max()-.2) if observed else None,
            median_ms=np.median(ms) if ms else None,max_ms=max(ms) if ms else None))
        for lo,hi in runs:
            notes["excursions"].append(dict(id=t.key,wheel=w,start=(start+lo+1)*a.DT,end=(start+hi)*a.DT,
                duration_ms=(hi-lo)*.5,peak=omega[lo:hi].max(),dx_mm=pos[hi]-pos[lo],
                peak_v=np.hypot(v[lo:hi]@a.TANGENT,v[lo:hi,1]).max()))
    if t.key.startswith(("O070-L","O070-R4-Seq","O070-R5","O070-Long")):
        frame=event_frame(t,n)
        centers=dict(packet=send,confirmation=conf,first_exit=st["hold_exit_s"],
                     release=None if latched else release,drive=positive)
        for event,center in centers.items():
            if center is None:
                continue
            j=round(center/a.DT)-1
            for radius,stride,tag in [(100,1,"micro"),(1000,10,"overview")]:
                block=frame.iloc[max(j-radius,0):j+radius+1:stride].copy()
                block.insert(0,"offset_ms",(block.index-j)*.5)
                block.insert(0,"event",event)
                block.insert(0,"id",t.key)
                notes[tag].append(block)
        notes["slow"].append(frame.iloc[99::100].assign(id=t.key))


def run(traces,out):
    tables={k:[] for k in ("contacts","gaps","consequences","wheels","excursions","micro","overview","slow")}
    for tr in traces:
        contact(tr,tables["contacts"],tables["gaps"])
        if tr.key.startswith("O070-"):
            motion(tr,tables)
    for label,rows in tables.items():
        if rows:
            df=pd.concat(rows,ignore_index=True) if isinstance(rows[0],pd.DataFrame) else pd.DataFrame(rows)
            df.to_csv(out/(label+".csv"),index=False,na_rep="NA")
    return dict(wheels=len(tables["contacts"]),mismatches=sum(x["threshold_disagreements"] for x in tables["contacts"]),
                max_abs=max(x["max_difference"] for x in tables["contacts"]))
