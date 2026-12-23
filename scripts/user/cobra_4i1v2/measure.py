"""Physical scoring, adapted from 4H/R1 and R2A, no side-channel into the policy."""
from setup_iv import *
from itertools import groupby
import csv
import numpy as np
from cobra_flex.flow4h_physics.mission import AXIS,inside,extent,TICK
from cobra_flex.flow4h_r1.plan import surface
from cobra_flex.risk_stop import hold_runs,tolerance

DT=.0005


def index(mask):
    a=np.flatnonzero(mask)
    return int(a[0]) if len(a) else None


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


def load_slot(folder,i):
    slot=folder/f"slot{i:02d}"
    rows=[json.loads(line) for line in (slot/"control.jsonl").read_text().splitlines()]
    arrays={}
    for f in sorted(slot.glob("[0-9][0-9][0-9][0-9].npz")):
        with np.load(f,allow_pickle=False) as d:
            for k,a in d.items():
                arrays.setdefault(k,[]).append(a)
    result={k:np.concatenate(v) for k,v in arrays.items()}
    assert [x["k"] for x in rows]==list(range(len(rows)))
    for k,a in result.items():
        assert len(a)==len(rows) and np.isfinite(a).all()
        if k in ("raw","extra","tiles"):
            assert a.shape[1]==100
            result[k]=a.reshape(-1,*a.shape[2:])
    return rows,result


def first(mask,offset=0):
    k=index(mask)
    return (offset+k+1)*DT if k is not None else None


def longest(mask):
    return max((b-a for a,b,_ in hold_runs(mask)),default=0)


def parking(raw,aux,a,b):
    """Inclusive first endpoint after a zero packet; b exclusive, no re-confirmation."""
    x=raw[a:b]
    yaw=abs(aux[a:b,0])
    v=np.hypot(x[:,7:10].astype(float)@AXIS,x[:,8])
    good=(v<=.01)&(yaw<=.05)
    points=hold_runs(good)
    c=next((c for _,_,c in points if c is not None),None)
    out=dict(confirmed=None,complete=False,okay=False,peak_wheel=None,out_wheel_ms=None,
             drift_mm=None,net_mm=None,first_body_exit=None,strict_confirm=None)
    if not len(x):
        return out
    strict=next((q for _,_,q in hold_runs(tolerance(x,yaw,AXIS)) if q is not None),None)
    if strict is not None:
        out["strict_confirm"]=(a+strict+1)*DT
    if c is None:
        return out
    dv=(x[c:,:3].astype(float)-x[c,:3])
    displacement=np.hypot(dv@AXIS,dv[:,1])
    w=np.abs(x[c:,11:15])
    extra=len(good)-c-1>=4000
    drift=float(displacement[:4001].max()) if extra else None
    out.update(confirmed=(a+c+1)*DT,complete=extra,drift_mm=1000*drift if extra else None,
               net_mm=1000*float(dv[-1]@AXIS),peak_wheel=w.max(0).tolist(),
               out_wheel_ms=((w>.2).sum(0)*.5).tolist(),first_body_exit=first(~good[c:],a+c),
               speed_out_ms=.5*int(sum(v[c:]>.01)),yaw_out_ms=.5*int(sum(yaw[c:]>.05)),
               peak_speed=float(v[c:].max()),peak_yaw=float(yaw[c:].max()),
               max_translation_mm=1000*float(displacement.max()),
               okay=bool(extra and displacement.max()<=.02 and good[c:].all()))
    return out


def segment(rows,d,start,end):
    r=rows[start:end]
    x=d["raw"][start*100:end*100]
    after=x[99::100]
    expected=np.array([v["ref"] for v in r])
    a=np.array([v["ref_psi"] for v in r])
    w=np.array([v["ref_yaw"] for v in r])
    y=np.array([v["ref_y"] for v in r])
    ps=np.array([v['p'] for v in r])
    ds=after[:,:3].astype(float)@AXIS-ps[:,0]
    dy=after[:,1]-ps[:,1]
    prog=(ds*np.cos(a)+dy*np.sin(a))/TICK
    yaw=d["extra"][start*100+99:end*100:100,0]
    errs=dict(lateral=np.abs(ps[:,1]-y),heading=np.rad2deg(abs(ps[:,2]-a)),
              speed=abs(prog-expected),yaw=abs(yaw-w))
    masks={k:errs[k]>v for k,v in dict(lateral=.05,heading=5.,speed=np.maximum(.03,expected*.25)).items()}
    masks["any"]=np.logical_or.reduce(list(masks.values()))
    forward=expected>0
    bad=forward & (prog<expected*.5)
    if start==0:
        on=index(forward)
        if on is not None:
            bad[:on+20]=False
    else:
        bad[:20]=False
    deficit=[(i+start,j+start) for i,j,_ in hold_runs(bad) if j-i>=20]
    out=dict(phase=r[0]["phase"],start=start*.05,end=end*.05,ds_m=float(ds.sum()),
             low_first_s=deficit[0][0]*.05 if deficit else None,
             low_confirm_s=(deficit[0][0]+20)*.05 if deficit else None,
             low_time_s=.05*sum(j-i for i,j in deficit),peak_abs_yaw=float(abs(yaw).max()),
             mean_speed=float(prog.mean()),speed_ref=float(expected.mean()),peak_y=float(abs(ps[:,1]).max()),
             peak_deg=float(np.rad2deg(abs(ps[:,2]).max())),max_ref_y=float(abs(y).max()),
             requested_yaw=float(max(abs(v["yaw"]) for v in r)),
             yaw_ref_max=float(abs(w).max()),saturated_fraction=float((abs(x[:,27:31]-x[:,31:35])>1e-6).mean()))
    for k,v in errs.items():
        out[k+"_mae"]=float(v.mean())
        out[k+"_peak"]=float(v.max())
    for k,m in masks.items():
        m=m & forward
        out[k+"_total_s"]=int(m.sum())*.05
        out[k+"_longest_s"]=longest(m)*.05
    out["tracking"]=bool(out["any_longest_s"]<=2.) if forward.any() else None
    out["requested_peak_per_wheel"]=np.max(abs(d["wire"][start:end]),axis=0).tolist()
    out["measured_peak_per_wheel"]=np.max(abs(x[:,11:15]),axis=0).tolist()
    out["saturated_per_wheel"]=(abs(x[:,27:31]-x[:,31:35])>1e-6).mean(0).tolist()
    out["ds_goal_m"]=float(expected.sum()*TICK)
    out["peak_wheel_delta"]=float(np.ptp(x[:,11:15],axis=1).max())
    out["above_half_recovered"]=next((.05*(j+start) for i,j,_ in hold_runs(bad)
                                            if j-i>=20 and j<len(bad)),None)
    out["recovery_s"]=next((.05*(i+start+20) for i,j,_ in hold_runs(
        (abs(prog-expected)<=.01)&(expected>0)&~masks["any"]) if j-i>=20),None)
    return out


def write_table(path,rows):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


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
    assert launch["models"]==assets() and launch["model"]==runtime["model"] and runtime["G01_checked"]
    for i,c in enumerate(launch["cases"]):
        o,d=load_slot(folder,i)
        assert read(folder/"done.json")[c["name"]]==dict(k=len(o)-1,reason=o[-1]["done"])
        x=d["raw"]
        assert np.array_equal(x[::2,27:],x[1::2,27:])
        assert abs(x[:,31:39]).max()<=.125+1e-6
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


def assess(c,o,d):
    x=d["raw"]
    n=len(o)
    a=d["extra"]
    w=d["wire"]
    pos=x[:,:3].astype(float)@AXIS
    parts=[]
    k=0
    for (phase,task),group in groupby(o,key=lambda row:(row["phase"],row["task"])):
        j=k+len(list(group))
        parts.append(dict(task=task,**segment(o,d,k,j)))
        k=j
    ev=[dict(k=i,t=i*.05,**e) for i,r in enumerate(o) for e in r["events"]]
    end=o[-1]["done"]
    final=x[-2000:]
    reached=(x[:,3:7]>=c["goal"]).all(1)
    ix=index(reached)
    tail=bool(len(final)==2000 and reached[-2000:].all() and abs(final[:,1]).max()<=.05
               and abs(final[:,10]).max()<=np.deg2rad(5) and
               np.all(abs((final[99::100,:3]@AXIS-np.array([row["p"][0]for row in o[-20:]]))/.05-c["speed"])<=.01))
    straight=[s for s in parts if s["phase"] in ("forward","trial","final","change","return","center")]
    track=all(s["tracking"] is not False for s in straight)
    fit=contact(x,d["tiles"])
    gap_ms=.5*longest((x[:,19:23]<=.01).all(1))
    height=a[:,5:9]*np.hypot(1.,.08)-x[:,3:7]*.08
    off=(x[:,19:23]<=.01).all(1)
    off_travel=np.sum(abs(np.diff(pos))[off[1:]])
    normal=abs(a[:,9:11]).max()
    invalid=bool(gap_ms>=10 or height.min()<.02 or height.max()>.08 or normal>.5)
    corridor=bool(end!="corridor" and inside(pos,x[:,1],x[:,10]).all() and x[:,3:7].min()>-2.8 and x[:,3:7].max()<7.8
                  and abs(a[:,1:5]).max()+.011<2)
    arrival=bool(end in ("end_of_route","timeout") and tail and ix is not None and reached[ix:].all() and corridor and track)
    marks=[dict(t=r["k"]*.05,task=r["task"],demand=r["ref"],heading=r["p"][2],mark=r["mark"])
           for r in o if r.get("mark")]
    logs=[]
    geometry=surface(c["scene"])
    for notice in (e for e in ev if e["event"]=="notice_ack"):
        start=notice["effect"]
        if start==n:
            assert end in ("timeout","cut","corridor")
            continue
        assert start==notice["k"]+1 and o[start]["src"] in ("Y_STOP_ACK","PPO_STOP_ACK") and not w[start].any()
        stop=next((e["k"]+1 for e in ev if e["event"]=="retired" and e["k"]>=start),n)
        # Relevant tiles for this actual approach, not a universal entrance or a hidden side input.
        first_tick=next(i for i,r in enumerate(o) if r["task"]==notice["task"])
        lo,hi=first_tick*100,stop*100
        region=[i for i,b in enumerate(geometry) if b[-1]=="O070" and
                (d["tiles"][lo:hi,:2,i]>.01).any()]
        hit=(d["tiles"][lo:hi,:,region]>.01).any(2)
        if region:
            entry=min(geometry[j][1]for j in region)
            rear=1000*(entry-float(x[lo:hi,5:7].max()))
        else:
            entry=rear=None
        grants=[q for q in ev if q["event"]=="grant" and start<=q["k"]<stop]
        negative=[i for i in range(start,stop) if (w[i]<0).any()]
        for i in negative:
            assert any(v["grant"]["first"]<=i<=v["grant"]["end"] and v["grant"]["role"]==o[i]["src"]
                       and v["grant"]["task"]==o[i]["task"] for v in grants)
        assert not (w[start:stop]>0).any()
        neg=[i for i in negative if o[i]["src"]=="M3"]
        aux=[i for i in negative if o[i]["src"]=="supplement"]
        for j in neg:
            assert o[j-1]["m3"]>.5 and np.allclose(w[j],-128*np.pi/300)
        b=neg[0] if neg else stop
        j=neg[-1]+1 if neg else stop
        k=aux[0] if aux else stop
        h=aux[-1]+1 if aux else stop
        stage1=parking(x,a,start*100,b*100)
        stage2=parking(x,a,j*100,k*100) if j<k else None
        stage3=parking(x,a,h*100,hi) if h<stop else None
        def delta(i,j):
            return 1000*(pos[100*j-1]-pos[100*i-1]) if i<j else None
        def sample(k):
            p=100*k-1
            return dict(s=pos[p],t=k*.05,gaps_mm=(1000*(entry-x[p,3:5].astype(float))).tolist() if region else None,
                        load=float(d["tiles"][p,:2,region].sum()) if region else None)
        def check_exit(st,en):
            if not region or st>=en:
                return None,None,None
            front=x[st*100:en*100,3:5]
            safe=(front<entry).all(1)&~hit[st*100-lo:en*100-lo,:2].any(1)
            fi=index(safe)
            return (bool(fi is not None and safe[fi:].all()),first(safe,st*100),
                    first(~safe[fi:],st*100+fi) if fi is not None else None)
        self_clear,_,_=check_exit(b,k)
        clear,clear_t,reentry=check_exit(b,stop)
        closing=stage3 if aux else stage2
        effective=bool(neg and stage1["okay"] and stage2 and stage2["okay"] and closing and closing["okay"] and
                       clear and rear is not None and rear>0 and not hit[:,2:].any() and
                       o[notice["k"]].get("mark") and any(e["event"]=="retired" and start<=e["k"]<stop for e in ev))
        loads=hit[:,2:]
        rear_data=[]
        for widx in (0,1):
            path=x[lo:hi,5+widx]
            peak=int(np.argmax(path))
            rear_data.append(dict(peak_s=(lo+peak+1)*DT,load_s=first(loads[:,widx],lo),
                cross_s=first(path>=entry,lo) if region else None,
                min_mm=(entry-path.max())*1000 if region else None,
                delta_mm=(path[peak]-path[0])*1000,body_mm=(pos[lo+peak]-pos[lo])*1000))
        logs.append(dict(a=start,rear=rear_data,first=stage1,M3_stop=stage2,extra_stop=stage3,entry=entry,first_reverse=b*.05 if neg else None,
            rear_mm=rear,rear_load=bool(hit[:,2:].any()),m3_packets=len(neg),extra_packets=len(aux),
            m3_stop_s=j*.05 if neg else None,supplement_start=k*.05 if aux else None,extra_zero=h*.05 if aux else None,
            brake_mm=delta(start,b),m3_mm=delta(b,j),after_m3_mm=delta(j,k),supplement_mm=delta(k,h),coast_mm=delta(h,stop),
            m3_clear=self_clear,exit_clear=clear,exit_s=clear_t,reentry_s=reentry,handled=effective,
            clearance_mm=1000*(entry-float(x[hi-1,3:5].max())) if region else None,
            boundaries={s:sample(t) for s,t in dict(zero=start,reverse=b,M3_end=j,extra=k,extra_end=h,end=stop).items()}))
    episode=logs[0] if logs else {}
    handled=bool(logs and all(h["handled"] for h in logs))
    attempts=[v["choice"]for v in ev if v["event"]=="attempt"]
    chain=bool(attempts and handled and arrival and any(p["phase"]=="trial" for p in parts)
               and any(p["phase"]=="return" for p in parts) and parts[-1]["phase"]=="final")
    assert len(attempts)<=2 and len(set(attempts))==len(attempts)
    protect_only=c["scene"]=="S4"
    task=bool(handled and end=="replan" if protect_only else arrival and (not logs or chain))
    summary=dict(name=c["name"],seconds=n*.05,done=end,case_status="PASS" if task and not invalid and corridor else "FAIL",
        task=task,original_goal=arrival,tracking=track,cross=first(reached),tail=tail,attempts=len(attempts),
        exploration=chain,handled=handled if logs else None,first_stop=episode.get("a"),rear_mm=episode.get("rear_mm"),
        clearance_mm=episode.get("clearance_mm"),C=fit["C"],gap_ms=max(fit["gap_ms"]),all_off_ms=gap_ms,
        max_horizontal_gravity=normal,invalid=invalid,unloaded_displacement_mm=off_travel*1000,
        height_min=height.min(),height_max=height.max(),s_end=pos[-1],lat_peak=abs(x[:,1]).max(),
        yaw_peak_deg=np.rad2deg(abs(x[:,10])).max(),corridor=corridor,
        path_m=float(np.hypot(np.diff(pos,prepend=o[0]["p"][0]),np.diff(x[:,1],prepend=o[0]["p"][1])).sum()),
        deficit_s=sum(p["low_time_s"]for p in straight),wheel_delta_max=np.ptp(x[:,11:15],axis=1).max(),
        first_failure="stop_on_passage_task" if logs and c["scene"] in ("S1","S2","S3","SR") else "support" if invalid else
             None if task else "no_turn_permission" if handled else "unprotected" if protect_only and not logs else
             "tracking" if not track else end)
    return dict(summary=summary,events=ev,parts=parts,stops=logs,contact=fit,marks=marks)


def park_lane(d,start,end):
    return parking(d["raw"],d["extra"],100*start,100*end)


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
    held=park_lane(d,finish,len(o))
    u=phases.get("parallel",{})
    v=phases.get("final",{})
    lengths=[phases[r]["s_span_m"] for r in ("change","return") if r in phases]
    j=phases["stage"]["until"]
    start_stop=1+np.flatnonzero(d["wire"][:j].any(1))[-1]
    stand=park_lane(d,start_stop,j)
    tests=dict(order=chain,stage=stand["okay"],branch=u.get("straight_ok",False) and u["ds_m"]>=.6 and u["s"]>=2.85,
               recenter=v.get("straight_ok",False),tail=last["valid"],hold=held["okay"],
               time_room=chain and max(phases[r]["duration_s"] for r in ("change","return"))<45
               and max(lengths)+2.85+.40<5.6 and phases["final"]["s0"]+.40<5.6,
               tracking=chain and all(phases[r]["any_longest_s"]<=2 for r in required[:-1]),
               completion=o[-1]["done"]=="parked_test_end",containment=not gates["severe"])
    return dict(name=c["name"],result=o[-1]["done"],sign=c["sign"],tests=tests,
                behavior=all(tests.values()),contact=gates,stop=held,stage_stop=stand,tail=last,phases=rows)


def evaluate(tag):
    rows=[]
    for i,c,o,d in verified(tag):
        if c["method"] in ("left","right"):
            one=evaluate_lane(c,o,d)
        else:
            one=assess(c,o,d)
            s=one["summary"]
            s["invalid"]=screen(d)["severe"]
            s.update(scene=c["scene"],clock=c["clock"],offset=c["offset"],method=c["method"],
                     moves=sum("d" in r and not r.get("bootstrap") for r in o),
                     probes=sum(r.get("d")==1 and not r.get("bootstrap") for r in o),
                     new_packets=sum(("nominal" in r and not np.array_equal(r["nominal"],w))
                                     for r,w in zip(o,d["wire"])),
                     clip=sum(r.get("clipped",False) for r in o))
            if s["done"]=="cut":
                s.update(case_status="CUT",task=None)
            elif s["invalid"]:
                s.update(case_status="SEVERE")
            print(i,c["name"],s["case_status"],s["done"],s["moves"],s["probes"],s["new_packets"],s["first_stop"],s["rear_mm"],flush=True)
            one["screen"]=screen(d)
        rows.append(one)
    put(ROOT/tag/"analysis.json",rows)


if __name__=="__main__":
    evaluate(sys.argv[1])
