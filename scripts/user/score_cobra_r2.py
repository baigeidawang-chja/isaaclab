"""4G-1R2 exact offline/end-of-episode assessment. No policy consumes these arrays."""
import numpy as np
from cobra_r2_config import layout,LENGTHS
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


def score(d,road,radius):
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
    mesh=layout(road,z.shape[-1])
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
    return row
