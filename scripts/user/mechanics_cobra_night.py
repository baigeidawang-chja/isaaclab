"""Read-only A1/A2 mechanics; same-length physical windows and contact attribution."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import analyze_cobra_risk as a
from run_cobra_night import read,stage,write

DT=a.DT


def audits(archive,out,prior):
    df=pd.read_csv(archive/"analysis/conditions.csv")
    mechanics=[]
    contact=[]
    extremes=[]
    for r in df.itertuples():
        key=r.id
        path=archive/r.stage
        src=read(path/"runtime.json")["source"]
        raw=np.load(archive/"analysis"/r.stage/(key+".npy"),mmap_mode="r")
        x=raw.astype(float)
        settle=np.load(path/"settling.npy",mmap_mode="r")[-1,r.slot].astype(float)
        mass=src["mass_sum_kg"]
        assert mass==2.375
        wheels=[src["wheels"][w] for w in a.WHEELS]
        assert all(w["forward_sign"]==1 for w in wheels)
        radius=np.array([w["radius_m"] for w in wheels])
        inertia=np.array([w["axle_inertia_kg_m2"] for w in wheels])
        gravity=mass*9.81*a.TANGENT[2]
        forces=mass*9.81*a.TANGENT[0]
        t=np.arange(1,len(x)+1)*DT
        ok=x[:,19:23]>.01
        support=ok[:,:2].any(1)&ok[:,2:].any(1)
        flag=np.full(len(t),"upstream",object)
        flag[t<=3]="waiting"
        flag[t>=r.first_center_s]="mixed"
        flag[t>=r.rear_center_s]="rear_enters"
        inside=(x[:,3:7]>=.3)&(x[:,3:7]<2.30)
        flag[inside.all(1)]="all_inside"
        flag[(x[:,3:7]>=2.30).any(1)]="leaving"
        flag[t>=r.exit_s]="downstream"
        motion=flag.copy()
        flag[t>r.send_s]="braking"
        flag[t>r.confirm_s]="holding"
        gaps=[(hi-lo,lo,j) for j,z in enumerate(ok.T) for lo,hi in a.runs(~z)]
        breaches=[lo+4 for length,lo,j in gaps if length>4]+list(np.flatnonzero(~support))
        if ok.mean(0).min()<.95:
            # This condition is defined only on the entire trajectory.
            breaches.append(len(ok)-1)
        s=min(breaches,default=None)
        assert (s is None)==bool(r.contact_ok)
        contact.append(dict(id=key,stage=r.stage,first_failure_end_s=t[s] if s is not None else None,
                   phase=flag[s] if s is not None else None,terrain_phase=motion[s] if s is not None else None,
                   min_fraction=ok.mean(0).min(),min_z_n=x[:,19:23].min(),max_gap_ms=r.max_no_contact_s*1000,
                   first_lost_support_s=a.onset(~support,1,DT),support_fraction=support.mean(),
                   contact_ok=r.contact_ok,pair_ok=r.pair_ok))
        if r.stage not in ("baseline","grid","start"):
            continue
        n=len(x)//100
        post=x[99::100]
        before=np.vstack([settle,post[:-1]])
        mv=mass*((post[:,7:10]-before[:,7:10])@a.TANGENT)
        tau=x[:n*100,35:39].reshape(n,100,4)
        fc=(tau.sum(1)*DT-(post[:,11:15]-before[:,11:15])*inertia)/radius
        limited=abs(x[:n*100,27:31]-x[:n*100,31:35])>1.e-7
        for phase in np.unique(flag):
            mask=(flag[:n*100].reshape(n,100)==phase).all(1)
            if not mask.any():
                continue
            err=fc[mask].sum(1)-mv[mask]-.05*gravity
            mechanics.append(dict(id=key,phase=phase,intervals=int(mask.sum()),weight_slope_N=gravity,
               f070_N=forces*.070,f080_N=forces*.080,estimated_front_Ns=fc[mask,:2].sum(1).mean(),
               estimated_rear_Ns=fc[mask,2:].sum(1).mean(),gravity_Ns=.05*gravity,delta_p_proxy_Ns=mv[mask].mean(),
               estimated_residual_Ns=err.mean(),rms_residual_Ns=np.sqrt((err**2).mean()),
               limiting_fraction=limited.reshape(n,100,4)[mask].mean(),mean_radius_m=radius.mean(),
               inertia_kgm2=inertia.mean()))
        if not key.startswith("O070-L") or pd.isna(r.hold_exit_s) and pd.isna(r.confirm_s):
            continue
        z=a.arrays(path,"tiles",r.slot,len(x))
        yaw=a.arrays(path,"yaw",r.slot,len(x))
        events=pd.read_csv(archive/"analysis/breaks.csv")
        events=events[(events.id==key)&(events.window=="long")]
        for e in events.itertuples():
            j=round(e.first_s/DT)-1
            end=round(e.last_s/DT)
            first=events.index[0]==e.Index
            worst=events.peak_wheel.idxmax()==e.Index
            b=x[j:end]
            wheel=np.argmax(abs(b[:,11:15]).max(0))
            extremes.append(dict(id=key,first=first,worst=worst,begin_s=e.first_s,end_s=e.last_s,
                 wheel=a.WHEELS[wheel],duration_ms=e.duration_s*1000,max_rad_s=e.peak_wheel,
                 peak_speed_m_s=e.peak_speed,yaw=e.peak_yaw,net_mm=e.net_mm,
                 z_min_N=b[:,19:23].min(),z_wheel_N=b[:,19+wheel].min(),
                 upstream_peak_N=z[j:end,wheel,0].max(),strip_peak_N=z[j:end,wheel,1].max(),
                 max_tau_Nm=abs(b[:,35+wheel]).max(),pi_range_Nm=np.ptp(b[:,39+wheel]),
                 clipped=(abs(b[:,27:31]-b[:,31:35])>1e-7).any()))
            if first or worst:
                sl=slice(max(0,j-500),min(len(x),end+500))
                delta=x[sl,:3]-x[j,:3]
                local=dict(t=t[sl],relative_s=t[sl]-e.first_s,delta_mm=1000*(delta@a.TANGENT),
                           speed=x[sl,7:10]@a.TANGENT,yaw=yaw[sl])
                for n,w in enumerate(a.WHEELS):
                    for k,sig in enumerate(["speed","angle","z","ramp","pi","limited","submitted","integral"]):
                        local[w+"_"+sig]=x[sl,11+k*4+n]
                    for k,sig in enumerate(["up","strip","exit"]):
                        local[w+"_"+sig]=z[sl,n,k]
                a.table(pd.DataFrame(local),out/(key+"_"+str(j)+".csv"))
    tag="old" if prior else "new"
    for field,rows in [("mechanics",mechanics),("contacts",contact),("extremes",extremes)]:
        if rows:
            a.table(rows,out/(tag+"_"+field+".csv"))
    return len(mechanics),len(contact),len(extremes)


def generate(root,out):
    out.mkdir(exist_ok=False)
    old=audits(stage(root,"history"),out,True)
    new=audits(stage(root,"check"),out,False)
    write(out/"done.json",dict(old=old,new=new))


if __name__=="__main__":
    generate(Path(sys.argv[1]),Path(sys.argv[2]))
