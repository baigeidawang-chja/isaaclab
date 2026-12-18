"""Separate PhysX manifold / post-step body evidence from net vertical support."""
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_renew import BAG, Trace, K, N, stage, read, csv, packet_trace, h
from cobra_flex.risk_stop import hold_runs,tolerance
from verify_cobra_retreat import AX
from run_cobra_night import now


def analyze(root,s,out):
    p=stage(root,"contact")
    old=Path(read(root/"preregistration.json")["old"])
    info=read(p/"detail.json")
    f=np.load(p/"detail.npz")
    assert np.array_equal(f["step"],np.arange(N+1,N+30001))
    up=np.array([-AX[2],0,AX[0]])
    b=f["body"]
    base=np.load(p/"body.npy")
    wh=b[:,:,:,:3]@up
    vn=b[:,:,:,7:10]@up
    points="count" in f and len(f["count"])==30000
    peak=0
    if points:
        ids=info["ids"]
        count,start=(f[k][:,ids,:].astype(int) for k in ("count","start"))
        peak=int(count.sum((1,2)).max())
        valid=count>0
        ij=np.where(valid)
        a,d=start[ij],count[ij]
        assert peak<=info["capacity"] and a.min()>=0 and (a+d).max()<=info["capacity"]
        # Gather individual solver records, including zero impulses.
        normal=f["normal"]
        force=f["force"].reshape(30000,-1)
        gap=f["distance"].reshape(30000,-1)
        fn=np.zeros(count.shape)
        fz=np.zeros_like(fn)
        sep=np.full_like(fn,np.inf)
        for i in range(int(count.max())):
            mask=d>i
            dest=tuple(z[mask] for z in ij)
            src=dest[0],a[mask]+i
            fn[dest]+=force[src]
            fz[dest]+=force[src]*normal[src][:,2]
            sep[dest]=np.minimum(sep[dest],gap[src])
        sep[~valid]=np.nan
        np.savez_compressed(out/"points.npz",force_N=fn,z_N=fz,min_solver_sep_m=sep,
                    count=count,wheel_normal_m=wh,wheel_vn_m_s=vn)
    table=pd.read_csv(BAG/"audit/all_trials.csv").set_index("key")
    summaries=[]
    events=[]
    local=[]
    for slot,key in enumerate(read(p/"done.json")["names"]):
        row=table.loc[key]
        t=Trace(p,key)
        ref=Trace(stage(old,row.batch),key)
        equal=all(np.array_equal(getattr(t,n),getattr(ref,n)) for n in ("x","y","z","f","settle"))
        matched=np.array_equal(packet_trace(t),packet_trace(ref))
        x,y,z=t.x[N:],t.y[N:],t.z[N:]
        u=packet_trace(t)[K:].repeat(100,axis=0)
        slow=tolerance(x,y,AX)
        good=slow&(u==0).all(1)&(x[:,3:7]<.3).all(1)&~(z[:,:,1:]>.01).any((1,2))
        joint=good&(z[:,:,0]>.01).all(1)
        ci=next((c for _,_,c in hold_runs(joint) if c is not None),None)
        start0=ci if ci is not None else (np.flatnonzero((u<0).any(1))[-1]+1)
        bad=~joint if ci is not None else (good&~joint)
        gaps=hold_runs(bad[start0:])
        summaries.append(dict(key=key,equal=equal,wire_equal=matched,raw=h(t.x),historical=h(ref.x),
            first_confirm_s=None if ci is None else (ci+1)/2000,
            scope="post_confirm" if ci is not None else "post_zero_load_block",
            events=len(gaps),ms=sum(r-l for l,r,_ in gaps)/2,
            per_s=len(gaps)*2000/(29999-start0) if ci is not None else None,
            longest_motion_span_ms=max([r-l-1 for l,r,_ in hold_runs(good)]+[0])/2,
            longest_joint_span_ms=max([r-l-1 for l,r,_ in hold_runs(joint)]+[0])/2,
            peak_net_tile_error_N=abs(z.sum(2)-x[:,19:23]).max(),
            point_z_diff_N=abs(fz[:,slot*4:slot*4+4]-z).max() if points else None))
        for event,(l,r,_) in enumerate(gaps,1):
            k,j=start0+l,start0+r
            missing=(z[k:j,:,0]<=.01).any(0)
            motion=not slow[k:j].all()
            a0=max(0,k-20)
            for w in np.flatnonzero(missing if missing.any() else np.ones(4,bool)):
                wheel=slot*4+w
                dz=wh[:,slot,w]-wh[k-1,slot,w]
                n=count[k:j,wheel,0] if points else None
                reason="movement_violation" if motion else "unresolved"
                if points and not motion:
                    if np.any(abs(fz[k:j,wheel,0]-z[k:j,w,0])>.01):
                        reason="force_chain_discrepancy"
                    elif np.all(n>0):
                        reason="solver_contact_low_support"
                events.append(dict(key=key,event=event,match=equal and matched,wheel=["FL","FR","RL","RR"][w],
                    combination="+".join(np.array(["FL","FR","RL","RR"])[missing]),rel_s=(k+1)/2000,
                    abs_s=36.85+(k+1)/2000,samples=j-k,span_ms=(j-k-1)*.5,occupied_ms=(j-k)*.5,
                    point_min=n.min() if points else None,delta_h_um=dz[k:j].max()*1e6,
                    same_axis_delta_N=z[k,w^1,0]-z[k-1,w^1,0],diagonal_delta_N=z[k,w^3,0]-z[k-1,w^3,0],
                    peak_w=abs(x[k:j,11:15]).max(),reason=reason))
                for i in range(a0,min(30000,j+20)):
                    local.append(dict(key=key,event=event,wheel=w,rel_s=(i+1)/2000,abs_s=(N+i+1)/2000,
                        offset_ms=(i-k)*.5,up_N=z[i,w,0],other_N=z[i,w,1:].sum(),net_N=x[i,19+w],
                        normal_N=fn[i,wheel,0] if points else None,points=count[i,wheel,0] if points else None,
                        separation_um=1e6*sep[i,wheel,0] if points else None,height_um=1e6*dz[i],
                        normal_speed_mm_s=vn[i,slot,w]*1000,body_vz=base[i,slot,9],omega=x[i,11+w],
                        max_omega=abs(x[i,11:15]).max(),integral=x[i,39+w],torque=x[i,35+w]))
    csv(out,"summary",summaries)
    csv(out,"events",events)
    csv(out,"windows",local)
    return dict(end=now(),capacity=info["capacity"],peak_points=peak,solver=points,error=info.get("backend_error"),
        match=all(r["equal"] and r["wire_equal"] for r in summaries),events=len(events),
        reasons=pd.Series([r["reason"] for r in events]).value_counts().to_dict())
