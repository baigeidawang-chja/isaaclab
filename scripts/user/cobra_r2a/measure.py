"""Physical endpoints, no permission or control writes."""
import csv
from itertools import groupby
import numpy as np
from campaign import ROOT,read,sha,identity
from analyze_cobra_4hfast import (AXIS,DT,contact,load_slot,parking as previous_stop,
                                 longest,extent,inside,segment)


def write_table(path,rows):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def parking(d,start,end):
    p=previous_stop(d["raw"],d["extra"],100*start,100*end)
    p["okay"]=bool(p["okay"] and p["max_translation_mm"]<=20)
    return p


def blocks(rows):
    a=0
    for label,part in groupby(rows,key=lambda r:r["phase"]):
        b=a+sum(1 for _ in part)
        yield label,a,b
        a=b


def pairs(y):
    return (y[:,1]+y[:,3]-y[:,0]-y[:,2])*.5


def pose(x):
    return x[:,:3].astype(float)@AXIS,x[:,1],np.arctan2(np.sin(x[:,10])*AXIS[0],np.cos(x[:,10]))


def verified(tag):
    folder=ROOT/tag
    status=read(folder/"exit.json")
    assert status["ok"] and sha(folder/"launch.json")==status["launch"] and sha(folder/"done.json")==status["done"]
    launch=read(folder/"launch.json")
    runtime=read(folder/"runtime.json")
    assert launch["models"]==identity() and launch["model"]==runtime["model"] and runtime["G01_checked"]
    for i,c in enumerate(launch["cases"]):
        o,d=load_slot(folder,i)
        assert read(folder/"done.json")[c["name"]]==dict(k=len(o)-1,reason=o[-1]["done"])
        x=d["raw"]
        assert np.array_equal(x[::2,27:],x[1::2,27:])
        assert abs(x[:,31:39]).max()<=launch["law"][0]+1e-6
        yield i,c,o,d


def screen(d):
    x=d["raw"]
    s,y,a=pose(x)
    dw,dh=extent(a)
    contact_info=contact(x,d["tiles"])
    unsupported=longest((x[:,19:23]<=.01).all(1))*.5
    low=(d["extra"][:,5:9]*np.hypot(1,.08)-x[:,3:7]*.08).min()
    out=not (inside(s,y,a).all() and x[:,3:7].min()>-2.8 and x[:,3:7].max()<7.8
             and abs(d["extra"][:,1:5]).max()<1.8)
    min_z,max_z=x[:,19:23].min(),x[:,19:23].max()
    # Gross shape/normal failures are separate from missing one contact frame.
    high=(d["extra"][:,5:9]*np.hypot(1,.08)-x[:,3:7]*.08).max()
    severe=(out or unsupported>=10 or low<.030 or high>.08 or min_z<-.01
            or abs(d["extra"][:,9:11]).max()>.5 or d["extra"][:,11].max()>-.85)
    return dict(**contact_info,unsupported_ms=unsupported,wheel_height_min_m=low,bounds_failure=out,
                min_Fz_N=min_z,peak_Fz_N=max_z,gravity_z_max=d["extra"][:,11].max(),
                severe=bool(severe),y_clearance=(1.8-abs(y)-dh).min(),
                sweep_s_min=(s-dw).min(),sweep_s_max=(s+dw).max())


def moments(folder,d,i):
    path=folder/"anchors.npz"
    if not path.is_file():
        return None
    x=d["raw"]
    with np.load(path) as src:
        f=src["anchors"]
    f=f[(f[:,1]==i)&(f[:,0]>0)&(f[:,0]<=len(x))]
    if not len(f):
        return None
    h=f[:,0].astype(int)-1
    _,_,theta=pose(x[h])
    u,v=np.cos(theta),np.sin(theta)
    def body(z):
        a,b=z@AXIS,z[:,1]
        return u*a+v*b,-v*a+u*b
    fx,fy=body(f[:,7:10])
    rx,ry=body(f[:,4:7]-x[h,:3])
    t=np.zeros((len(x)//20,3))
    np.add.at(t,h//20,np.column_stack((-ry*fx,rx*fy,np.ones(len(h)))))
    return t


def sections(tag,i,c,o,d):
    tor=moments(ROOT/tag,d,i)
    for label,a,b in blocks(o):
        sl=slice(a*100,b*100)
        x=d["raw"][sl]
        s,y,h=pose(x)
        yaw=d["extra"][sl,0]
        meas=pairs(x[:,11:15])
        loaded=(x[:,19:23]>.01).all(1)
        start=o[a]["p"]
        sign=c["sign"]*(-1 if label=="reverse" else 1)
        trail=sign*yaw>.03
        runs=np.flatnonzero(np.diff(np.r_[False,trail,False].astype(int))).reshape(-1,2)
        onset=next((float(j+1)*DT for j,k in runs if k-j>=300),None)
        t=tor[5*a:5*b] if tor is not None else None
        yield dict(tag=tag,name=c["name"],slot=i,phase=label,start=a*.05,end=b*.05,
            differential_command=pairs(d["wire"][a:b]).mean(),actual=meas.mean(),
            loaded_actual=meas[loaded].mean() if loaded.any() else None,
            delta_request_Nm=pairs(x[:,27:31]).mean(),delta_applied_Nm=pairs(x[:,35:39]).mean(),
            max_requested_Nm=abs(x[:,27:31]).max(),max_limited_Nm=abs(x[:,31:35]).max(),
            max_applied_Nm=abs(x[:,35:39]).max(),saturation=(abs(x[:,27:31]-x[:,31:35])>1e-6).mean(),
            integral_diff_start=pairs(x[:,39:43])[0],integral_diff_end=pairs(x[:,39:43])[-1],
            yaw_mean_rad_s=yaw.mean(),yaw_tail_rad_s=yaw[-4000:].mean(),
            imu_mean_rad_s=d["rx"][a:b,1].mean(),onset_150ms_s=onset,
            delta_heading_deg=np.rad2deg(h[-1]-start[2]),end_heading_deg=np.rad2deg(h[-1]),
            dy_m=y[-1]-start[1],ds_m=s[-1]-start[0],end_y_m=y[-1],end_s_m=s[-1],
            drive_moment_Nm=t[:,0].mean() if t is not None else None,
            lateral_moment_Nm=t[:,1].mean() if t is not None else None,
            anchors=int(t[:,2].sum()) if t is not None else None)


def tail(d,o,b,goal):
    if b<20:
        return dict(valid=False)
    x=d["raw"][(b-20)*100:b*100]
    s,y,h=pose(x)
    v=np.diff(np.r_[o[b-20]["p"][0],s[99::100]])/.05
    cross=(d["raw"][:b*100,3:7]>=goal).all(1)
    return dict(valid=bool(cross.any() and cross[cross.argmax():].all() and cross[-2000:].all()
                           and max(abs(y))<=.05 and max(abs(h))<=np.deg2rad(5)
                           and min(v)>=.19 and max(v)<=.21),speed_min=v.min(),speed_max=v.max(),
                y_abs_max=abs(y).max(),heading_deg_max=np.rad2deg(abs(h)).max())


def inspect_path(o,d):
    out=[]
    for phase,a,b in blocks(o):
        x=d["raw"][a*100:b*100]
        s,y,h=pose(x)
        row=dict(phase=phase,k=a,until=b,s0=o[a]["p"][0],y0=o[a]["p"][1],s=s[-1],y=y[-1],
                 y_peak_m=abs(y).max(),heading_deg=np.rad2deg(h[-1]),heading_peak_deg=np.rad2deg(abs(h)).max(),
                 s_span_m=s.max()-min(o[a]["p"][0],s.min()),duration_s=(b-a)*.05)
        if phase in ("parallel","trial","final","change","return","forward","center"):
            row.update(segment(o,d,a,b))
            if phase in ("parallel","trial","final"):
                row.update(y_worst_m=abs(y-o[a]["ref_y"]).max(),
                           straight_ok=bool(abs(y-o[a]["ref_y"]).max()<=.05 and abs(h).max()<=np.deg2rad(5)))
        out.append(row)
    return out


def evaluate_lane(c,o,d):
    rows=inspect_path(o,d)
    phases={q["phase"]:q for q in rows}
    gates=screen(d)
    required=["change","parallel","return","final","brake"]
    chain=[q["phase"] for q in rows if q["phase"] not in ("settle","stage")]==required
    finish=phases.get("brake",{}).get("k",len(o))
    last=tail(d,o,finish,5.6)
    held=parking(d,finish,len(o))
    u=phases.get("parallel",{})
    v=phases.get("final",{})
    lengths=[phases[r]["s_span_m"] for r in ("change","return") if r in phases]
    j=phases["stage"]["until"]
    start_stop=1+np.flatnonzero(d["wire"][:j].any(1))[-1]
    stand=parking(d,start_stop,j)
    tests=dict(order=chain,stage=stand["okay"],branch=u.get("straight_ok",False) and u["ds_m"]>=.6 and u["s"]>=2.85,
               recenter=v.get("straight_ok",False),tail=last["valid"],hold=held["okay"],
               time_room=chain and max(phases[r]["duration_s"] for r in ("change","return"))<45
               and max(lengths)+2.85+.40<5.6 and phases["final"]["s0"]+.40<5.6,
               tracking=chain and all(phases[r]["any_longest_s"]<=2 for r in required[:-1]),
               completion=o[-1]["done"]=="parked_test_end",containment=not gates["severe"])
    return dict(name=c["name"],result=o[-1]["done"],sign=c["sign"],tests=tests,
                behavior=all(tests.values()),contact=gates,stop=held,stage_stop=stand,tail=last,phases=rows)
