"""4G-1R3V2 exact offline/end-of-episode assessment. No policy consumes these arrays."""
import numpy as np
from cobra_r3_config import layout,LENGTHS,B
from cobra_flex.critical_passage import recovery,first_step
from cobra_flex.risk_stop import hold_runs,tolerance
from cobra_flex.coordination import boundary
from cobra_flex.patrol import command

DT=.0005
AXIS=np.array([1.,0.,.08])/np.hypot(1.,.08)


def index(mask):
    a=np.flatnonzero(mask)
    return int(a[0]) if len(a) else None


def when(mask):
    j=first_step(mask)
    return None if j is None else j*DT


def contact(x,z):
    on=x[:,19:23]>.01
    def gap(a):
        k=np.flatnonzero(np.r_[True,a,True])
        return int(np.diff(k).max()-1)
    gaps=[gap(a) for a in on.T]
    duty=on.mean(0)
    axes=bool((on[:,:2].any(1)&on[:,2:].any(1)).all())
    error=float(abs(z.sum(-1)-x[:,19:23]).max())
    return dict(C=bool(min(duty)>=.95 and max(gaps)<=4 and axes and error<=1e-4),
                load_fraction=duty.tolist(),gap_ms=[k*.5 for k in gaps],both=axes,tile_error=error)


def score(d,road,radius,grid):
    t=len(d["rx"])
    wire=d["wire"]
    zero=(wire==0).all(1)&(d["ref"]>0)
    k=index(zero)
    j=index(d["stop"]>0)
    park=road=="L"
    maxsteps=(max(189,k+120)*100 if park and k is not None else 150000)
    x=d["raw"][:maxsteps]
    shared=first_step((x[:,3:7]>=2.30).all(1))
    if not park and shared:
        maxsteps=min(150000,max(60000,shared+4000))
        x=x[:maxsteps]
    edge=index(boundary(x))
    n=len(x) if edge is None else edge
    if n<1:
        raise ValueError("No usable on-route physics")
    x=x[:n]
    z=d["tiles"][:n]
    mesh=layout(road,grid)
    assert z.shape==(n,4,len(mesh))
    y=d["extra"][:n,0]
    wheels=x[:,3:7].astype(float)
    local=.30+LENGTHS[road]*.001
    targets=command(d["nav"],radius)
    lc=(n+99)//100
    reduced=(wire[:lc,0]<targets[:lc])&(wire[:lc,0]>0)
    moving=(d["applied"][:lc]>0)&(d["applied"][:lc]<1.01)&(d["issued"][:lc]>=0)
    alpha=d["applied"][:lc][moving]
    redrive=index((np.arange(lc)>k)&(wire[:lc]>0).any(1)) if k is not None else None
    after=np.array([m[1]>=local-1e-10 for m in mesh])
    downstream=(z[:,:2,after]>.01).any(2)
    region=(z[:,:2,1:]>.01).any(2)
    before=~after
    before[0]=False
    band=(z[:,:2,before]>.01).any(2)
    recover=downstream & ~band & (np.cumsum(band,axis=0)>0)
    rear_low=(z[:,2:,1:]>.01).any((1,2))
    reargeo=(wheels[:,2:]>=.30).any(1)
    first=index(d["active"]>0)
    firstlimit=index(reduced)
    complete=n==maxsteps and edge is None
    row=dict(ticks=t,scored=n,complete=complete,edge=edge,hu=first,limit=firstlimit,
             nlimit=int(reduced.sum()),amin=float(alpha.min()) if len(alpha) else None,
             amax=float(alpha.max()) if len(alpha) else None,
             unique_packets=int(len(np.unique(wire[:lc,0][reduced]))),
             front=when((wheels[:,:2]>=.30).any(1)),front_down=when(recover.any(1)),
             down_each=[when(a) for a in recover.T],
             load_front=when(region.any(1)),rear_geom=when(reargeo),rear_tile=when(rear_low),
             margin_mm=float((.30-wheels[:,2:].max())*1000),
             proposal=j,zero=k,redrive=redrive,confirm=None,breaks=None,first_break=None,
             exit=None,local_exit=None,recovery=None,lost=bool(reargeo.any() or rear_low.any()),
             dt_mean=float(d["dx"][:lc].mean()/.05),**contact(x,z))
    if park:
        safe=ok=False
        if k is not None and 0<k*100<n:
            b=k*100
            upstream=bool((z[b-1,2:,0]>.01).all())
            v=x[:,7:10].astype(float)@AXIS
            decel=bool((v[b:]<v[b-1]).any())
            safe=bool(row["front"] is not None and row["front"]<=(k-1)*.05 and
                      j==k-1 and d["issued"][k]==j and upstream and not row["lost"] and decel)
            tol=tolerance(x[b:],y[b:],AXIS)
            hit=next((c for a,e,c in hold_runs(tol) if c is not None),None)
            row.update(upstream=upstream,decelerated=decel)
            if hit is not None:
                c=b+hit
                breaks=hold_runs(~tol[hit:])
                row.update(confirm=(c+1)*DT,breaks=len(breaks),
                           first_break=(c+1+breaks[0][0])*DT if breaks else None)
                ok=bool(safe and complete and redrive is None and n-c-1>=4000 and not breaks)
        row.update(safe=safe,behavior=ok)
    else:
        passed=complete
        for key,threshold in (("local_exit",local),("exit",2.30)):
            i=first_step((wheels>=threshold).all(1))
            if i is None:
                passed=False
                continue
            row[key]=i*DT
            _,conf=recovery(d["dx"][:n//100],max(14900,i))
            passed=passed and conf is not None and n-i>=4000 and not (wheels[i:]<threshold).any()
            if key=="exit":
                row["recovery"]=conf
        row.update(behavior=bool(passed and k is None and j is None))
    row["success"]=row["behavior"] and row["C"]
    row.update(extension(d,row,mesh))
    row["grid"]=grid
    return row


def extension(d,row,mesh):
    n=row["scored"]
    x=d["raw"][:n]
    z=d["tiles"][:n]
    active=(z[:,:2,:]>.01)
    low=np.array([m[-1]=="O070" for m in mesh])
    dry=np.array([m[-1]=="D" and m[1]>=.3 for m in mesh])
    wet=active[:,:,low].any(2)
    recovered=active[:,:,dry].any(2)&~wet&(wet.cumsum(axis=0)>0)
    stable=(recovered.all(1))
    # Only declare recovery after 20 ms of consecutive, positive dry loads.
    t=index(np.convolve(stable.astype(int),np.ones(40,int),"valid")==40) if n>=40 else None
    on=x[:,19:23]>.01
    missing=index(~(on[:,:2].any(1)&on[:,2:].any(1)))
    fail={"axes":missing,"sum":index((np.abs(z.sum(-1)-x[:,19:23])>1e-4).any(1))}
    fail["gap"]=index((np.lib.stride_tricks.sliding_window_view(~on,5,axis=0)).all(2).any(1)) if n>=5 else None
    if fail["gap"] is not None:
        fail["gap"]+=4
    if on.mean(0).min()<.95:
        fail["duty_at_end"]=n-1
    bad=sorted((v,k) for k,v in fail.items() if v is not None)
    hu=row["hu"]
    j=row["proposal"]
    k=row["zero"]
    loss=min([s for s in (row["rear_tile"],row["rear_geom"])if s is not None],default=None)
    q={} if k is None else dict(at_zero_mm=1000*(.30-float(x[k*100-1,5:7].max())))
    if j is not None and k==j+1 and row["complete"] and row["redrive"] is None and j>0 and k*100<n:
        far=x[j*100-1:,5:7]
        q.update(M_now_mm=1000*(.30-float(far.max())),d_stop_mm=1000*float(far.max()-far[0].max()))
    return dict(wet=when(wet.any(1)),recovered_both=(t+40)*DT if t is not None else None,
                recovered_each=[when(b)for b in recovered.T],loss_s=loss,
                first_C=bad[0][1] if bad else None,first_C_s=(bad[0][0]+1)*DT if bad else None,
                pre_dispatch_failure=bool(bad and (hu is None or bad[0][0]<(hu+1)*100)),
                **q)


def targets(d,row,road):
    """Offline sampled reference COM at the previous physical endpoint. Never policy input."""
    x=d["raw"][:row["scored"]]
    n=len(d["rx"])
    idx=np.arange(n)*100-1
    valid=(idx>=0)&(idx<len(x))
    labels=np.full((n,8),np.nan)
    pos=x[:,:3].astype(float)@AXIS
    at=pos[np.clip(idx,0,len(pos)-1)]
    labels[:,0]=0.
    labels[1:,6]=np.diff(at)/B
    if row["front"] is not None and road!="D":
        origin=round(row["front"]/DT)-1
        after=valid&(idx>=origin)
        span=(at-pos[origin])/B
        labels[after,0]=1.
        labels[after,1]=0.
        if row["recovered_both"] is not None:
            labels[valid&(idx>=round(row["recovered_both"]/DT)-1),1]=1.
        near=after&(np.maximum.accumulate(span)<=1.6)
        labels[near,2]=span[near]
        labels[near,5]=(np.maximum.accumulate(pos[origin:])[idx[near]-origin]-pos[origin])/B
        labels[:,4]=near.astype(float)
    else:
        labels[:,4]=0.
    if road=="L" and "M_now_mm" in row:
        j=row["proposal"]
        labels[j,3]=row["d_stop_mm"]/(B*1000)
        labels[j,7]=row["M_now_mm"]/(B*1000)
    labels[~valid]=np.nan
    return labels
