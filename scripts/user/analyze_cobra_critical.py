"""Full-rate extraction and causal prefix audits for the fixed 4E-0 development matrix."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_cobra_critical import read, sha, ORDER, SPEC
from analyze_cobra_patrol import DT, WHEELS, TANGENT, SLOPE, spans, contact, longest, dry_gates, gate_pass
from cobra_flex.critical_passage import Limit, demand, switch_tick, rear_entry, first_step, recovery
from cobra_flex.patrol import command, navigation
from cobra_flex.motion_demand import evaluation_end
from cobra_flex.progress_failure import evaluate
from cobra_flex.timed_feedback import TimedWheelFeedback


def save(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.item()))


def table(rows, path):
    pd.DataFrame(rows).to_csv(path,index=False,na_rep="NA")


def raw_data(path):
    n = len(SPEC["order"][path.name])
    steps = 0
    chunks = []
    for file in sorted(path.glob("raw_*.npy")):
        x = np.load(file,mmap_mode="r")
        last = int(file.stem[4:])
        assert x.shape == (100*(last-steps),n,43)
        steps = last
        chunks.append(x)
    assert steps==max(read(path/"done.json")["ticks"])
    return np.concatenate(chunks)


def schedule(root, path, raw):
    rear = rear_entry(raw[:,0,3:7])
    tick = switch_tick(rear)
    assert tick<600 and tick*.05 not in json.loads((root/"source/source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex/patrol.json").read_text())["reserved_unused"]["speed_step_s"]
    commands = pd.DataFrame({"tick":np.arange(1500),"time_s":np.arange(1500)*.05})
    for b in ("H","B1","R","W"):
        commands[b] = demand(commands.tick,b,tick)
    commands.to_csv(root/"commands.csv",index=False)
    hashes = {f.name:sha(f) for f in path.iterdir() if f.is_file() and f.name!="seal.json"}
    save(root/"clock.json",dict(rear_step=rear,tR=rear*DT,tick=tick,t_star=tick*.05,
                                command_sha256=sha(root/"commands.csv"),anchor=hashes))
    return tick


def validate_run(root,path,run,names,init):
    cfg=read(root.parents[1]/"cobra_flex_motion_demand/20261215_3C1_r1/V2-O/config.json")
    assert run["actuator"]==cfg["actuator"] and run["timing"]==cfg["observation_timing"]
    assert run["clock"]==SPEC["timing_s"] and not run["iq_valid"]
    assert run["source"]["usd_sha256"]==read(root/"input_audit.json")["usd_sha256"]
    assert run["geometry"]==SLOPE["geometry"]
    assert run["cases"]==[list(reversed(name.split("-"))) for name in names]
    assert len(run["materials_min"])==len(names)*7
    assert init["collision_filter"]==(len(names)>1)
    for i,scene in enumerate(init["roots"]):
        shapes={k:v for k,v in run["materials_min"].items() if k.startswith(scene+"/")}
        assert len(shapes)==7
        for p,values in shapes.items():
            medium=names[i].split("-")[0] if p.endswith("/strip") else "D"
            np.testing.assert_allclose(values,[[*SPEC["materials"][medium],0]],atol=1e-6)
    assert read(path/"done.json")["names"]==names


def check_loop(data, settling, log, branch, switch, origin, run):
    k = np.arange(len(log))
    np.testing.assert_allclose(log.t,k*.05)
    np.testing.assert_array_equal(log.ref,demand(k,branch,switch))
    pos = data[:, :3].astype(float)@TANGENT
    np.testing.assert_allclose(pos[99::100],log.pos,rtol=0,atol=1e-10)
    np.testing.assert_allclose(np.diff(np.r_[origin,log.pos]), log.dx,atol=1e-10)
    goal=np.r_[0.,np.cumsum(log.ref.to_numpy()[:-1]*.05)]
    err=goal-np.r_[0.,log.pos.to_numpy()[:-1]-origin]
    np.testing.assert_allclose(log.goal,goal,atol=1e-10)
    np.testing.assert_allclose(log.error,err,atol=1e-10)
    raw,nav=navigation(log.ref.to_numpy(),err)
    np.testing.assert_allclose(raw,log.raw_nav,atol=1e-10)
    np.testing.assert_allclose(nav,log.nav,atol=1e-10)
    expected=np.full(len(k),.30)
    if branch in ("R","W"):
        elapsed=np.maximum(0,k[switch:]-switch-SPEC["delay_ticks"][branch])
        expected[switch:]=np.minimum(.30,nav[switch-1]+.005*elapsed)
    np.testing.assert_allclose(log.cap,expected,rtol=0,atol=1e-10)
    np.testing.assert_allclose(np.minimum(nav,expected),log.v,atol=1e-10)
    np.testing.assert_allclose(log.nav*log.action,log.v,atol=1e-10)
    assert log.action.between(0,1).all()
    radius=run["source"]["wheels"]["front_left"]["radius_m"]
    np.testing.assert_allclose(log.sent,command(log.v.to_numpy(),radius))
    np.testing.assert_allclose(log.last_sent,np.r_[0,log.sent.to_numpy()[:-1]])
    # Check the original servo equations, including state across the reset-free step.
    np.testing.assert_array_equal(data[::2,23:],data[1::2,23:])
    prev=np.vstack([settling[-1],data[1:-1:2]])
    now=data[::2]
    target=np.repeat(log.sent.to_numpy(),50)[:,None]
    w=prev[:,11:15]
    ramp=prev[:,23:27].astype(float)
    np.testing.assert_allclose(now[:,23:27],ramp+np.clip(target-ramp,-np.pi/30,np.pi/30),atol=1e-6)
    error=now[:,23:27]-w
    request=.012*error+prev[:,39:43]
    free=run["actuator"]["no_load_speed_rad_s"]
    limited=request.clip(-.08*np.clip(1+w/free,0,1),.08*np.clip(1-w/free,0,1))
    applied=prev[:,35:39]+np.float32(-np.expm1(-.001/.005))*(limited-prev[:,35:39])
    integral=prev[:,39:43]+.001*(.010*error+(limited-request)/.05)
    np.testing.assert_allclose(now[:,27:],np.column_stack([request,limited,applied,integral]),atol=5e-8,rtol=0)
    rx=TimedWheelFeedback(run["timing"])
    obs=[]
    for j,x in enumerate(data):
        if j%100==0:
            obs.append(rx.observe(j//100*.05))
        rx.advance((j+1)*DT,dict(zip(WHEELS,x[11:15].tolist())),
                   dict(zip(WHEELS,x[35:39].astype(float)/.30)))
    for col,values in pd.DataFrame(obs).items():
        np.testing.assert_allclose(pd.to_numeric(values),log[col],atol=1e-9,rtol=0,equal_nan=True)
    return pos, radius


def contact_stats(name,data,gaps):
    z=data[:,19:23]
    result=contact(z)
    for j,wheel in enumerate(WHEELS):
        a,b=spans(z[:,j]<=.01)
        for lo,hi in zip(a,b):
            spot=lo+int(z[lo:hi,j].argmin())
            s=float(data[spot,3+j])
            gaps.append(dict(id=name,wheel=wheel,begin_s=lo*DT,end_s=hi*DT,duration_ms=(hi-lo)*.5,
                             minimum_z_n=float(z[spot,j]),minimum_s=(spot+1)*DT,wheel_s_m=s,
                             seam_distance_m=min(abs(.30-s),abs(2.30-s)),over_limit=hi-lo>4))
    worst=max(WHEELS,key=lambda w:result[w+"_gap_ms"])
    result.update(worst_wheel=worst,lowest_fraction_wheel=min(WHEELS,key=lambda w:result[w+"_load_fraction"]))
    return result


def geometry(name,coords,switch,geo):
    before=coords[switch*100-1]
    flags=(coords>=.3)&(coords<2.3)
    for j,w in enumerate(WHEELS):
        s=coords[:,j]
        inside=s>=.30
        a,b=spans(inside)
        geo.append(dict(id=name,wheel=w,at_switch_m=before[j],inside=flags[switch*100-1,j],
                        first_entry_s=None if not len(a) else (a[0]+1)*DT,entries=len(a),
                        back_outs=int((b<len(s)).sum()),first_back_s=(b[0]+1)*DT if len(b) and b[0]<len(s) else None,
                        near_1mm_s=(abs(s-.3)<=.001).sum()*DT,near_20mm_s=(abs(s-.3)<=.02).sum()*DT,
                        last_s=s[-1],max_s=s.max(),peak_rollback_m=max(np.maximum.accumulate(s)-s)))
    first=lambda mask: (first_step(mask)*DT if mask.any() else None)
    tF=first(flags[:,:2].any(1))
    tR=first(flags[:,2:].all(1))
    return dict(first_front_s=tF,first_rear_s=first(flags[:,2:].any(1)),both_rear_s=tR,
                common_inside_s=longest(flags.all(1))*DT,
                delta_front_s=None if tF is None else switch*.05-tF,
                delta_rear_s=None if tR is None else switch*.05-tR,
                status_at_switch="".join("I" if v else ("U" if x<.3 else "D")
                                         for v,x in zip(flags[switch*100-1],before)),
                **{w+"_switch_m":before[j] for j,w in enumerate(WHEELS)})


def effective_stop(exit_step, available):
    end=evaluation_end(None if exit_step is None else exit_step*DT)
    n=round(end/DT)
    if not n<=available<n+100:
        raise ValueError("Incomplete log or extra active control interval")
    return n


def geometry_limit(data):
    """Conservative 0.20 m margin to the finite deck perimeter, not an entry/exit cue."""
    unsafe=(np.abs(data[:,1])>=1.80)|(data[:,3:7].max(1)>=7.80)|(data[:,3:7].min(1)<=-2.80)
    if not unsafe.any():
        return None
    return int(unsafe.argmax())


def metrics(name, data, settling, log, switch, origin, heading, run, gaps, geo, events):
    medium,branch=name.split("-")
    recorded=len(data)
    edge=geometry_limit(data)
    crossing=first_step(abs(data[:,1])>=2.)
    if edge is not None:
        data=data[:((edge+99)//100)*100]
        log=log.iloc[:len(data)//100]
    pos,radius=check_loop(data,settling,log,branch,switch,origin,run)
    coords=data[:,3:7]
    exited=(coords[:edge]>=2.30).all(1)
    x=first_step(exited)
    n=edge if edge is not None else effective_stop(x,len(data))
    if edge is not None:
        assert x is None and n>switch*100+1000
    assert (coords[:n]>-3).all() and (coords[:n]<8).all()
    end=n*DT
    s=np.r_[origin,pos[:n]]
    k=n//100
    start=np.arange(k)*.05
    expected=log.ref.to_numpy()[:k]*.05
    actual=log.dx.to_numpy()[:k]
    bad,deficit,runs=evaluate(start,start+.05,expected,actual,start>=4,SLOPE["failure"])
    confirmed=[r for r in runs if r["confirmation_s"] is not None]
    for e in runs:
        phase="before" if e["last_interval"]<switch else "after" if e["first_interval"]>=switch else "cross"
        events.append(dict(id=name,phase=phase,**e))
    t=switch*.05
    times=geometry(name,coords[:n],switch,geo)
    stats=contact_stats(name,data[:n],gaps)
    short=contact(data[:60000,19:23]) if n>=60000 else None
    m=dict(logs_complete=True,all_exited=x is not None,failure_count=len(confirmed),
           heading_max_rad=float(abs(data[:n,10]-heading).max()),**times,**stats)
    gates=dry_gates(m,SLOPE,"V1")
    if branch!="H":
        gates["moving_acceleration_after_rear_entry"]=m["both_rear_s"] is not None and m["both_rear_s"]<t
    for key in ("contact_min_fraction","max_no_contact_s","both_axles_supported_fraction"):
        m[key+"30"]=short[key] if short else None
    m["contact30"]=dry_gates({**m,**short},SLOPE,"V1")["contact_ok"] if short else None
    rec,confirm=recovery(actual,switch*100 if branch!="H" else None)
    post,post_confirm=recovery(actual,x if branch!="H" else None)
    ground=np.diff(np.vstack([settling[-1,3:7],coords[:n]]).astype(float),axis=0)/DT
    mid=(data[:n,11:15]+np.vstack([settling[-1,11:15],data[:n-1,11:15]]))*.5
    mismatch=mid*radius-ground
    rollback=lambda y: max(np.maximum.accumulate(y)-y)
    overlap=np.minimum(.05,end-log.t.to_numpy())
    saturation=abs(log.nav-log.raw_nav)>1e-10
    slow=longest((abs(actual/.05)<=.01)&(start>=4))
    row=dict(id=name,medium=medium,branch=branch,steps=len(log),effective_steps=n,end_s=end,
             recorded_physics=recorded,excluded_steps=recorded-n,geometry_ok=edge is None,
             max_abs_y_m=float(abs(data[:n,1]).max()),com_side_cross_s=None if crossing is None else crossing*DT,
             outcome="edge_limited" if edge is not None else "exit" if x else "censored75",
             exit_s=None if not x else x*DT,
             reentry=bool(x and not exited[x:n].all()), full_exit_tail=bool(x and n-x>=4000),
             first_recovery_s=rec,recovery_confirm_s=confirm,post_exit_recovery_s=post,post_exit_confirm_s=post_confirm,
             deficit30_m=deficit[80:600].sum() if n>=60000 else None,
             bad30_s=bad[:600].sum()*.05 if n>=60000 else None,
             first_confirm_s=confirmed[0]["confirmation_s"] if confirmed else None,
             confirmed_pre=sum(e["first_interval"]<switch-19 for e in confirmed),
             cross=sum(e["first_interval"]<switch<=e["last_interval"] for e in confirmed),
             confirmed_post=sum(e["first_interval"]>=switch for e in confirmed),
             pre_v=actual[switch-10:switch].mean()/.05,post_v=actual[switch:switch+10].mean()/.05,
             rollback_start_mm=1000*rollback(s[6000:]),rollback_step_mm=1000*rollback(s[switch*100:]),
             last5_v=(s[-1]-s[-10001])/5, mismatch_rms=np.sqrt(np.mean(mismatch[6000:]**2)),
             mismatch30_rms=np.sqrt(np.mean(mismatch[6000:60000]**2)) if n>=60000 else None,
             saturation_s=overlap@saturation,withheld_m=overlap@(log.nav-log.v),
             zero_sent_s=overlap@((log.sent==0)&(log.ref>0)),near_stop=slow>=10,
             peak_nav=log.nav.max(),nav_over_low_s=overlap@(log.nav>.10+1e-10),
             contact_ok=gates["contact_ok"],dry_gate=gate_pass(gates) if medium=="D" else None,**m)
    trace=log.copy()
    trace["dt"]=overlap
    trace["actual"]=np.diff(s[np.minimum(np.arange(len(log)+1)*100,n)])/overlap
    trace["deficit"]=np.r_[np.where(start>=4,deficit,0).cumsum(),np.full(len(log)-k,np.nan)]
    trace["bad"]=np.r_[bad.astype(float),np.full(len(log)-k,np.nan)]
    ends=np.minimum(np.arange(1,len(log)+1)*100,n)-1
    trace["pos"]=pos[ends]
    trace["dx"]=trace.actual*overlap
    for j,w in enumerate(WHEELS):
        trace[w+"_s"]=coords[ends,j]
        trace[w+"_omega"]=data[ends,11+j]
        trace[w+"_ramp"]=data[ends,23+j]
        trace[w+"_mismatch"]=mismatch[ends,j]
    return row,trace,gates


def load_prefix(root,name):
    folder=next(key for key,ids in SPEC["order"].items() if name in ids)
    path=root/folder
    idx=SPEC["order"][folder].index(name)
    settle=np.load(path/"settling.npy")[:,idx]
    raw=np.concatenate([np.load(f,mmap_mode="r")[:,idx] for f in sorted(path.glob("raw_*.npy"))[:6]])
    return settle,raw,pd.read_csv(path/(name+".csv"))


def prefix(left,right,a,b,switch,cross):
    settle,raw,log=a
    other,r,l=b
    n=switch*100
    if cross:
        near=np.maximum(raw[:n,3:5].max(1),r[:n,3:5].max(1))>=.30-SPEC["margin_m"]
        n=int(near.argmax()) if near.any() else n
    k=n//100
    sensor=[c for c in log if c.startswith((*WHEELS,"imu_")) or c in ("goal","last_sent","error")]
    def difference(x,y):
        x,y=np.asarray(x,float),np.asarray(y,float)
        if not np.array_equal(np.isnan(x),np.isnan(y)):
            raise ValueError("Prefix missingness mismatch")
        return float(np.nanmax(abs(x-y)))
    diff=dict(settle=difference(settle,other),raw=difference(raw[:n],r[:n]),
              controls=difference(log.iloc[:k],l.iloc[:k]),
              switch_feedback=difference(log[sensor].iloc[:k+1],l[sensor].iloc[:k+1]))
    ok=(max(diff["settle"],diff["raw"])<=SPEC["raw_atol"] and
        diff["controls"]<=SPEC["control_atol"] and diff["switch_feedback"]<=SPEC["feedback_atol"])
    return dict(left=left,right=right,cross=cross,through_s=n*DT,passed=ok,**diff)


def analyze(root, batch):
    path=root/batch
    names=SPEC["order"][batch]
    run,init=read(path/"runtime.json"),read(path/"initial.json")
    validate_run(root,path,run,names,init)
    raw=raw_data(path)
    settle=np.load(path/"settling.npy")
    assert settle.shape==(2000,len(names),43) and np.isfinite(settle).all()
    if batch=="anchor":
        switch=schedule(root,path,raw)
    else:
        switch=read(root/"clock.json")["tick"]
        assert init["switch"]==switch and sha(root/"commands.csv")==read(root/"clock.json")["command_sha256"]
    out=path/"review"
    out.mkdir(exist_ok=True)
    gaps,rows,geo,events,pairs=[],[],[],[],[]
    audit={}
    for i,name in enumerate(names):
        medium,branch=name.split("-")
        log=pd.read_csv(path/(name+".csv"))
        assert len(log)==read(path/"done.json")["ticks"][i]
        data=raw[:len(log)*100,i]
        assert np.isfinite(data).all()
        assert 15<settle[-1000:,i,19:23].mean(0).sum()<31
        row,trace,gates=metrics(name,data,settle[:,i],log,switch,init["origin"][i],init["heading"][i],
                                run,gaps,geo,events)
        audit[name]=gates
        rows.append(row)
        trace.to_csv(out/(name+".csv"),index=False,na_rep="NA")
        b=settle[:,i],data,log
        if branch!="H":
            h=medium+"-H"
            pairs.append(prefix(h,name,load_prefix(root,h),b,switch,False))
        if medium!="D":
            dry="D-"+branch
            pairs.append(prefix(dry,name,load_prefix(root,dry),b,switch,True))
    save(out/"gates.json",audit)
    for file,records in [("conditions",rows),("gaps",gaps),("geometry",geo),("events",events),("prefix",pairs)]:
        table(records,out/(file+".csv"))
    print(pd.DataFrame(rows)[["id","both_rear_s","exit_s","first_confirm_s","recovery_confirm_s","contact_ok","dry_gate"]])
    if not all(x["passed"] for x in pairs):
        print("Prefix differences require diagnosis",pairs)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("batch",choices=ORDER)
    args=parser.parse_args()
    if (args.root/args.batch/"seal.json").exists():
        raise FileExistsError("Sealed evidence")
    analyze(args.root,args.batch)
