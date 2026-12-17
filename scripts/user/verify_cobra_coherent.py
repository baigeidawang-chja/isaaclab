"""Read-only R5 cross-check. Keep the historical masks when suppressing target values."""
from pathlib import Path
import shlex
import sys

import numpy as np
import pandas as pd

import analyze_cobra_coherent as analysis
from analyze_cobra_first import Trace
from cobra_flex.first_policy import features
from cobra_flex.patrol import command
from cobra_flex.protocol import WHEELS
from run_cobra_coherent import stage, registry, read, now, write, digest


def verify(root,out):
    out.mkdir(exist_ok=False,parents=True)
    start=now()
    analysis.setup(root,out)
    prior=stage(root,"audit")
    intervals=pd.read_csv(prior/"sensitivity.csv")
    rows=[];ticks=[];checks=[]
    for s in ("play","counter"):
        for r in registry(root,s):
            t=Trace(stage(root,s),r.key)
            f,u=analysis.inputs(t)
            d=t.d
            model=analysis.actor(r.network)
            h,names=features(f,"H","names")
            np.testing.assert_array_equal(h,model.inputs(f,u)[:,:len(names)])
            p=model.prob(f,u)
            np.testing.assert_allclose(p,d.prob,rtol=0,atol=1.e-9)
            ask=(p>.5)&(d.ref.values>0)
            pending=np.r_[False,ask[:-1]]
            # Rebuild the actual packet, including the external override, without changing any decisions.
            force=(np.arange(len(p))==61)&(s=="counter")
            # Only Z queues latch. Risk edges still refer to the raw previous request.
            queued=np.maximum.accumulate(pending) if r.latch else pending
            applied=(queued & (d.ref.values>0))|force
            for key,values in zip(("request","queued","forced","applied"),(ask,queued,force,applied)):
                np.testing.assert_array_equal(d[key],values)
            reports=read(t.path/"reports.json")[r.key]
            np.testing.assert_allclose([v["monotonic_s"] for v in reports],np.flatnonzero(ask&~pending)*.05)
            radius=t.rt["source"]["wheels"]["front_left"]["radius_m"]
            speed=np.where(applied,0,d.nav.values)
            expected=command(speed,radius)
            np.testing.assert_allclose(speed,d.velocity,rtol=0,atol=1.e-10)
            np.testing.assert_allclose(analysis.packet_trace(t),np.tile(expected[:,None],(1,4)),atol=1.e-10,rtol=0)
            check=dict(id=t.key,n=len(d),maximum_error=max(abs(p-d.prob)),manual=force.sum(),
                       network_requests=ask.sum(),edges=np.count_nonzero(ask&~pending),
                       actual_zeros=applied.sum(),wait=int((p[:60]>.5).sum()))
            checks.append(check)
            if r.network!="R5-HU" or r.latch:
                continue
            muted=u.copy()
            muted[...,0]=0
            q=model.prob(f,muted)
            np.testing.assert_array_equal(muted[...,1],u[...,1])
            for k in range(len(p)):
                ticks.append(dict(id=t.key,k=k,t=k/20,p=p[k],values_off=q[k]))
            for rec in intervals[(intervals.id==t.key)&(intervals.ablation=="U_off")].itertuples():
                idx=slice(rec.lo,rec.hi)
                x,y=p[idx],q[idx]
                rows.append(dict(id=t.key,phase=rec.phase,lo=rec.lo,hi=rec.hi,n=len(x),
                              flips=((x>.5)!=(y>.5)).sum(),max_abs=max(abs(x-y)),
                              raw=(x>.5).sum(),masked=(y>.5).sum(),mask_unchanged=True))
    for data,label in [(checks,"wire"),(rows,"mask_preserved"),(ticks,"masked_prob")]:
        pd.DataFrame(data).to_csv(out/(label+".csv"),index=False)
    extra=[f"sent_{n}_{field}_{w}" for n in (1,5,10,20,40) for field in ("mean_div8","fraction") for w in WHEELS]
    write(out/"order.json",dict(H=names,HU_extension=extra))
    write(out/"status.json",dict(start=start,end=now(),command=shlex.join([sys.executable,*sys.argv]),
          ok=True,rows=sum(c["n"] for c in checks),source=digest(Path(__file__)),audit=digest(prior/"hashes.json")))
    write(out/"manifest.json",{f.name:digest(f) for f in out.iterdir()})


if __name__=="__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
