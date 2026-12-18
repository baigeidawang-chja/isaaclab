"""Post-hoc paired diagnostics only. Nothing here is available to an actor."""
import numpy as np
import pandas as pd
import torch

from study_cobra_triad import match, path, read, ROOT, a, history, first
from cobra_flex.triad import encode, ACTIONS, controller, Trial


def probe_histories():
    for folder,g,m in [("first","A","F0"),("third","A","Continuous5"),("first","A","Probe4"),("first","A","Probe3"),
                      ("first","Am","Probe5"),("first","Ap","Probe5"),
                      ("errors","Ad","Probe5")]+[("errors",g,"Probe"+q) for q in "43" for g in ("Am","Ap")]:
        yield match(folder,g,m)
    for folder,groups,names in [("validation",["V"],["Continuous4","Continuous5"]),
                                 ("external",["H1","H2"],["Continuous"]),
                                 ("known",["Om","Op"],["Continuous"])]:
        for group in groups:
            for method in names:
                yield match(folder,group,method)


def frames_for(folder,key):
    d=pd.read_csv(path(folder)/(key+".csv"),nrows=250,float_precision="round_trip")
    return d,*history(d)


@torch.no_grad()
def diagnostics(stage,key):
    p=path(stage)
    routes=[Trial(**x) for x in read(p/"registered.json")]
    r=next(r for r in routes if r.key==key)
    assert r.road=="S09" and r.model
    net=controller(r)
    peer=key.replace("-S09-","-L-")
    d,f,u=frames_for(stage,key)
    e,h,v=frames_for(stage,peer)
    mask=(np.abs(a.vec(d,"sent")-a.vec(e,"sent"))>1e-8).any(1)
    diff=first(mask)
    # The first unequal packet is sent *after* observing that frame.
    n=min(len(d),diff+1 if diff is not None else len(d))
    x=encode(f[:n],u[:n],r.variant)
    y=encode(h[:n],v[:n],r.variant)
    normal=(x-net.offset)/net.scale
    other=(y-net.offset)/net.scale
    z,w=normal.clamp(-5,5),other.clamp(-5,5)
    assert np.array_equal(u[:n],v[:n])
    def onset(dx):
        return first(np.abs(np.asarray(dx)).max(1)>0)
    changes=(z-w).abs().amax(1).numpy()
    summary=dict(stage=stage,key=key,pair=peer,wire_k=diff,
                 input_j=onset(x-y),processed_j=onset(z-w),
                 imu_j=onset(f[:n,-1,:2]-h[:n,-1,:2]),
                 rpm_j=onset(f[:n,-1,2:22:5]-h[:n,-1,2:22:5]),
                 start_j=first(d.active),other_start=first(e.active))
    study=[]
    for label,s,t,vec in [("short",f,h,u),("long",h,f,v)]:
        for j in range(130,n):
            variants={"original":s[j].copy(),"stale":s[j].copy(),"swap_last":s[j].copy(),
                      "remove_distinct_imu":s[j].copy()}
            variants["stale"][-1,:2]=s[j,-2,:2]
            variants["swap_last"][-1,:2]=t[j,-1,:2]
            # Pure diagnostic, substitute pre-divergence measurement on BOTH trajectories.
            if summary["imu_j"] is not None and j>=summary["imu_j"]:
                lag=j-summary["imu_j"]+1
                variants["remove_distinct_imu"][-lag:,:2]=s[summary["imu_j"]-1,-1,:2]
            inp=encode(np.stack(list(variants.values())),np.repeat(vec[j:j+1],4,axis=0),r.variant)
            logits=net(inp).numpy()
            study.append(dict(stage=stage,id=key,which=label,j=j,dAx=9.81*(s[j,-1,0]-t[j,-1,0]),
                dYaw=2*(s[j,-1,1]-t[j,-1,1]),wheel_units=8*np.max(abs(s[j,-1,2:22:5]-t[j,-1,2:22:5]))/a.RAD_S_PER_UNIT,
                dx=(x[j]-y[j]).abs().max().item(),dn=(normal[j]-other[j]).abs().max().item(),
                dz=changes[j],different=int((z[j]!=w[j]).sum()),G=logits[0,0],P=logits[0,1],S=logits[0,2],
                **dict(zip(variants,[ACTIONS[t] for t in logits.argmax(1)]))))
    return summary,study


def evidence(out,tests):
    pd.DataFrame(probe_histories()).to_csv(out/"probes.csv",index=False)
    records=[]
    masks=[]
    for stage,key in tests:
        h,w=diagnostics(stage,key)
        records.append(h)
        masks.extend(w)
    pd.DataFrame(records).to_csv(out/"divergence.csv",index=False)
    pd.DataFrame(masks).to_csv(out/"occlusion.csv",index=False)
