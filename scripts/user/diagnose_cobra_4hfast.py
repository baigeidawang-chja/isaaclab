"""Additional read-only evidence: authority, previous run interruption, contact windows."""
import numpy as np
from run_cobra_4hfast import ROOT, PACK, read, sha, store, DEMO
from analyze_cobra_4hfast import checked, load_slot, DT, AXIS, command, read_radius, hold_runs
from export_cobra_4hfast import write_table


def differences():
    index=[]
    left=ROOT/"main6"
    right=ROOT/DEMO
    original=read(left/"launch.json")
    repeat=read(right/"launch.json")
    for k in ("cases","settings","models","registered"):
        assert original[k]==repeat[k]
    for k,h in original["sources"].items():
        if k.startswith("source/") or k.endswith("sim_cobra_4hfast.py"):
            assert repeat["sources"][k]==h
    for i in range(len(original["cases"])):
        a,u=load_slot(left,i)
        b,v=load_slot(right,i)
        assert a==b[:len(a)]
        for k,x in u.items():
            delta=abs(x-v[k][:len(x)])
            if delta.any():
                index.append(dict(slot=i,column=k,coordinates=np.argwhere(delta>0).tolist(),
                                  peak=delta.max(),n=len(x)))
    return index


def diagnostics(tag):
    folder,cfg=checked(tag)
    for i,c in enumerate(cfg["cases"]):
        rows,d=load_slot(folder,i)
        x=d["raw"]
        pressure=x[:,19:23]
        contact=pressure>.01
        off=~contact.any(1)
        gaps=hold_runs(off)
        details={}
        if gaps:
            j,k,_=max(gaps,key=lambda seg:seg[1]-seg[0])
            height=d["extra"][j:k,5:9]*np.hypot(1,.08)-x[j:k,3:7]*.08
            details=dict(longest_all_off_start_s=(j+1)*DT,all_off_ms=(k-j)*DT*1000,
                 ds_during_gap_mm=1000*((x[k-1,:3]-x[max(j-1,0),:3])@AXIS),
                 min_normal_h_mm=height.min()*1000,max_normal_h_mm=height.max()*1000,
                 vz_first=x[j,9],vz_last=x[k-1,9])
        nav=np.array([q["b1"] for q in rows])
        pre=np.array([q["phase"]=="forward" for q in rows])
        reduced=pre&(d["wire"][:,0]<command(nav,read_radius))&(d["wire"][:,0]>0)
        limits=np.flatnonzero(reduced)
        after=next((q["k"] for q in rows if q["src"]=="Y_STOP_ACK"),None)
        first_neg=next((k for k,w in enumerate(d["wire"]) if after is not None and k>after and max(w)<0),len(rows))
        ready=[q["pose_change_2s_m"] for q in rows if q.get("pose_change_2s_m") is not None]
        if after is not None:
            assert not d["wire"][after:first_neg].any()
            details.update(ack=after,zero_packets_before_reverse=first_neg-after,
                   pose_change_best_mm=min(ready)*1000 if ready else None,
                   peak_wheel_during_zero=float(abs(x[after*100:first_neg*100,11:15]).max()))
        yield dict(batch=tag,slot=i,name=c["name"],rounds=len(rows),
              reduced_packets=len(limits),first_reduced_k=limits[0] if limits.size else None,
              last_reduced_k=limits[-1] if limits.size else None,
              peak_requested=float(abs(x[:,27:31]).max()),peak_applied=float(abs(x[:,35:39]).max()),
              peak_lateral=abs(x[:,1]).max(),projection_1s_m=(x[-1,:3]@AXIS)-rows[-20]["p"][0],
              min_load_share=contact.mean(0).min(),both_axes_share=(contact[:,:2].any(1)&contact[:,2:].any(1)).mean(),
              **details)


if __name__=="__main__":
    store(PACK/"prefix_audit.json",dict(counts=read(ROOT/"prefix_audit.json"),differences=differences()))
    write_table(PACK/"diagnostics.csv",[q for tag in ("dry1","dev1","dev2",DEMO,"noSide") for q in diagnostics(tag)])
