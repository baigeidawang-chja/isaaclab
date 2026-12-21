"""Read-only 4H endpoint assessment. No scoring signal is imported into the simulator."""
from itertools import groupby
from types import SimpleNamespace
import hashlib
import sys

import numpy as np
from run_cobra_4hfast import ROOT,REG,MODELS,read,sha,json,SCENES
from cobra_flex.flow4h_physics.mission import layout,AXIS,NORMAL,inside,extent,TICK
from cobra_flex.patrol import command
from cobra_flex.risk_stop import hold_runs, tolerance

# Supply only the matching layout to the pure historical scorer, not an R3 session.
def old_layout(road,grid):
    assert grid==10
    return layout({"D":"S1","S05":"S2","L":"S4","SL":"S3"}[road])


assert "cobra_r3_config" not in sys.modules
sys.modules["cobra_r3_config"]=SimpleNamespace(layout=old_layout,LENGTHS=dict(D=2000,S05=77,L=2000,SL=2000),B=.154)
from score_cobra_r3 import score,contact,index
del sys.modules["cobra_r3_config"]
DT=.0005


def load_slot(folder,i):
    slot=folder/f"slot{i:02d}"
    rows=[json.loads(line) for line in (slot/"control.jsonl").read_text().splitlines()]
    arrays={}
    for f in sorted(slot.glob("*.npz")):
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
               okay=bool(extra and drift<=.02 and good[c:].all()))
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
        (abs(prog-.2)<=.01)&(expected==.2)&~masks["any"]) if j-i>=20),None)
    return out


def old_result(c,rows,d,dx):
    if c["scene"] not in ("S1","S2","S3","S4") or c["method"] in ("left","right"):
        return dict(comparable=False,reason="different layout or dry calibration")
    if any(x["phase"]!="forward" for x in rows):
        return dict(comparable=False,reason="withdrawn, not Y holding")
    road=dict(S1="D",S2="S05",S3="SL",S4="L")[c["scene"]]
    z=dict(d,ref=np.array([x["original"] for x in rows]),nav=np.array([x["b1"] for x in rows]),
           active=np.array([x["active"] for x in rows]),stop=np.array([x.get("proposed")==0. for x in rows]),
           issued=np.array([x["issued"] for x in rows]),applied=np.array([rows[j-1].get("proposed",1.) if j else 1. for j in range(len(rows))]),dx=dx)
    old=score(z,road,read(MODELS["G01"])["geometry"]["wheel_radius_m"],10)
    return dict(comparable=old["complete"],reason=None if old["complete"] else "old window incomplete",details=old)


def analyze_slot(folder,i,c):
    rows,d=load_slot(folder,i)
    assert rows[-1]["done"] and not any(x["done"] for x in rows[:-1])
    t=len(rows)
    x=d["raw"]
    aux=d["extra"]
    w=d["wire"]
    z=d["tiles"]
    mesh=layout(c["scene"])
    wet=np.array([m[-1]=="O070" for m in mesh])
    loads=(z[:,:,wet]>.01).any(2)
    rear=loads[:,2:].any(1)
    trace=contact(x,z)
    stance=x[:,19:23]>.01
    detached=~stance.any(1)
    heights=aux[:,5:9]*np.hypot(1,.08)-x[:,3:7]*.08
    normal=x[:,:3].astype(float)@NORMAL
    anomaly=(heights.min()<.02 or heights.max()>.08 or normal.min()<.015 or longest(detached)>=20)
    pos=x[:,:3].astype(float)@AXIS
    xy=np.array([v["p"] for v in rows])
    before=xy[:,0]
    np.testing.assert_allclose(before[1:],pos[99:-1:100],rtol=0,atol=1e-8)
    dx=pos[99::100]-before
    times=np.arange(t)*.05
    rx=d["rx"][:,2:].reshape(t,4,5)
    assert np.all((rx[:,:,3]==0)|((rx[:,:,1]<=rx[:,:,2])&(rx[:,:,2]<=times[:,None]+1e-9)))
    for k,r in enumerate(rows):
        if r["phase"]=="forward":
            cmd=r["b1"]*(rows[k-1].get("proposed",1.) if k else 1.)
            assert np.all(w[k]==command(cmd,read_radius))
        if r["src"]=="M3":
            assert rows[k-1]["m3_intent"]==(rows[k-1]["m3"]>.5)
            np.testing.assert_allclose(w[k],(-128*np.pi/300 if rows[k-1]["m3_intent"] else 0),atol=1e-12)
        if r["src"]=="Y_STOP_ACK":
            assert not w[k].any() and rows[k-1]["proposed"]==0.
    events=[dict(k=j["k"],t=j["k"]*.05,**v) for j in rows for v in j.get("events",[])]
    names=[e["event"] for e in events]
    moves=[e for e in events if e["event"]=="attempt"]
    parts=[]
    p=0
    for phase,g in groupby(rows,key=lambda r:r["phase"]):
        length=len(list(g))
        parts.append(segment(rows,d,p,p+length))
        p+=length
    direct=[a for a in parts if a["phase"] in ("forward","trial","final")]
    track=all(u["tracking"] is not False for u in direct)
    clearance=np.minimum.reduce([pos-extent(x[:,10])[0]+2.8,7.8-pos-extent(x[:,10])[0],1.8-abs(x[:,1])-extent(x[:,10])[1]])
    corridor=bool(inside(pos,x[:,1],x[:,10]).all() and x[:,3:7].min()>-2.8 and x[:,3:7].max()<7.8)
    at_goal=(x[:,3:7]>=c["goal"]).all(1)
    crossed=index(at_goal)
    no_reentry=bool(crossed is not None and at_goal[crossed:].all())
    tail=bool(at_goal[-2000:].all() and abs(x[-2000:,1]).max()<=.05 and abs(x[-2000:,10]).max()<=np.deg2rad(5)
              and np.all(abs(dx[-20:]/TICK-.2)<=.01+1e-12))
    route=bool(no_reentry and tail and corridor and not anomaly)
    audit=old_result(c,rows,d,dx)
    stamp=next((e["k"] for e in events if e["event"]=="notice_ack"),None)
    details=[]
    for e in (v for v in events if v["event"]=="notice_ack"):
        a=e["effect"]
        h=next((v["k"] for v in events if v["event"]=="handoff" and v["k"]>=a),None)
        end=next((v["k"]+1 for v in events if v["event"]=="retired" and v["k"]>=a),t)
        reverse=np.flatnonzero((w[a:end]<0).all(1))+a
        b=int(reverse[0]) if len(reverse) else end
        m=a*100
        old=parking(x,aux,m,b*100)
        last=int(reverse[-1])+1 if len(reverse) else None
        later=parking(x,aux,last*100,end*100) if last is not None else None
        retired=any(v["event"]=="retired" and a<=v["k"]<end for v in events)
        entry=(x[:b*100,3:5]>=.30).any(1)
        rear_gap=.30-float(x[:end*100,5:7].max())
        mark=rows[e["k"]].get("mark")
        first_clear=None
        clean=False
        if len(reverse):
            band=(x[b*100:end*100,3:5]>=.30).any(1)|loads[b*100:end*100,:2].any(1)
            first_clear=first(~band,b*100)
            clean=bool(first_clear and not band[index(~band):].any())
        margin=.30-float(x[end*100-1,3:5].max())
        rollout={}
        if len(reverse):
            p1,p2=b*100,last*100
            clear_spans=[((b*100+i+1)*DT,(b*100+j)*DT) for i,j,_ in hold_runs(~band)]
            rollout=dict(before_reverse_mm=1000*(pos[p1-1]-pos[m-1]),
                         reverse_command_mm=1000*(pos[p2-1]-pos[p1-1]),
                         coast_mm=1000*(pos[end*100-1]-pos[p2-1]),
                         best_geometric_exit_mm=1000*(.30-float(x[p1:end*100,3:5].max(1).min())),
                         observed_clear_runs_s=clear_spans,
                         longest_clear_ms=max(((v-u+DT)*1000 for u,v in clear_spans),default=0.),
                         low_load_after_start=bool(loads[p1:end*100,:2].any()))
        if h is not None:
            grant=next(ev["grant"] for ev in events if ev["event"]=="grant" and ev["k"]==h)
            assert grant["vehicle"]==str(i) and grant["role"]=="M3" and not w[h].any()
            assert all(grant["first"]<=j<=grant["end"] for j in reverse)
        protect=bool(a==e["k"]+1 and entry[:e["k"]*100].any() and not w[a:b].any() and
                    rear_gap>0 and not rear[:end*100].any() and mark and old["okay"] and corridor and not anomaly)
        reverse_ok=bool(h and len(reverse) and b>h and h>=a+59 and clean and later["okay"] and
                        not (w[b:end]>0).any() and margin>0)
        loaded=loads[:end*100,:2].any(1)
        details.append(dict(a=a,h=h,first_zero=a*.05,first_reverse=b*.05 if len(reverse) else None,
                    last_risk_load_s=(np.flatnonzero(loaded)[-1]+1)*DT if loaded.any() else None,
                    rear_each_mm=(1000*(.30-x[:end*100,5:7].astype(float).max(0))).tolist(),
                    first_front_s=first(entry),front_at_brake=x[m-1,3:5].tolist(),
                    m3_zero_proposal=next((q["k"]*.05 for q in rows[b:end] if q.get("m3_intent")==False),None),
                    withdraw_redrive=bool((w[a:end]>0).any()),handoff_index=h,
                    first_mark_estimate=mark.get("estimate") if mark else None,
                    n_reverse=len(reverse),reverse_end=last*.05 if last is not None else None,clear_s=first_clear,
                    rear_mm=1000*rear_gap,exit_mm=1000*margin,reentry=bool(first_clear and not clean),
                    first=old,second=later,protected=protect,exit_park=reverse_ok,closed=retired,
                    fully_handled=bool(protect and reverse_ok and retired),mark=mark,**rollout))
    s=c["scene"]
    first_stop=details[0] if details else {}
    handling=bool(details and all(h["fully_handled"] for h in details))
    success=bool(track and route and (stamp is None or (handling and s in ("S5","S6") and moves)))
    explore=bool(success and moves and "aligned" in names and "return_requested" in names)
    dry=c["method"] in ("left","right")
    if dry:
        run_good=all(v["any_longest_s"]<=2 for v in parts if v["phase"]!="wait")
        success=bool(corridor and run_good and rows[-1]["done"]=="dry_end" and abs(x[-1,1])<.05
                     and len(parts)>=4 and abs(x[-1,10])<=np.deg2rad(5) and not anomaly)
    elif s=="S4":
        success=handling and rows[-1]["done"]=="replan"
    failure=("invalid_physics" if anomaly else "corridor" if not corridor else
             "dry_tracking" if dry else "false_stop" if stamp is not None and s in ("S1","S2","S3") else
             "first_stop_or_rear" if details and not first_stop["protected"] else
             "exit_or_second_stop" if details and not first_stop["exit_park"] else
             "unprotected" if s=="S4" and not details else
             "tracking" if not track else rows[-1]["done"])
    margin=.30-float(x[:,5:7].max())
    summary=dict(name=c["name"],ticks=t,seconds=t*TICK,goal=c["goal"],status="PASS" if success else "FAIL",
       end=rows[-1]["done"],first_failure=None if success else failure,valid=not bool(anomaly),C=trace["C"],
       tracking=track if not dry else run_good,arrived=route,completion=bool(success and not dry and s!="S4"),
       protection=first_stop.get("protected"),exit_park=first_stop.get("exit_park"),handled=handling if details else None,
       tried="".join(e["choice"] for e in moves),explored=explore if s in ("S5","S6") else None,
       y_proposal=None if stamp is None else stamp*.05,zero=first_stop.get("first_zero"),
       reverse=first_stop.get("first_reverse"),n_reverse=first_stop.get("n_reverse"),exit_mm=first_stop.get("exit_mm"),
       rear_mm=first_stop.get("rear_mm",1000*margin if s=="S4" else None),
       hu=next((e["t"] for e in events if e["event"]=="hu_takeover"),None),
       first_load=first(loads[:,:2].any(1)),rear_low=first(rear),cross=first(at_goal),no_reentry=no_reentry,
       final_s=pos[-1],peak_y=float(abs(x[:,1]).max()),peak_deg=float(np.rad2deg(abs(x[:,10]).max())),
       min_clearance=float(clearance.min()),peak_delta_omega=float(np.ptp(x[:,11:15],axis=1).max()),
       mean_delta_omega=float(np.ptp(x[:,11:15],axis=1).mean()),gap_ms=max(trace["gap_ms"]),
       max_unsupported_ms=.5*longest(detached),min_wheel_z=float(heights.min()),max_wheel_z=float(heights.max()),
       low_time=sum(p["low_time_s"] for p in direct),progress_first=direct[0]["low_confirm_s"] if direct else None,
       redrive_after_ack=bool(details and any(r["src"] in ("Y","B1") and (w[j]>0).any() for j,r in enumerate(rows) if j>=details[0]["a"] and r["task"]==0)))
    summary.update(front_peak_exit_mm=first_stop.get("best_geometric_exit_mm"),
                   clear_s=first_stop.get("clear_s"),reentry=first_stop.get("reentry"),
                   clear_ms=first_stop.get("longest_clear_ms"),
                   initial_park=(first_stop.get("first") or {}).get("okay"),
                   second_park=(first_stop.get("second") or {}).get("okay"),
                   blocking="no_dry_qualification" if s in ("S5","S6") and c["side"] and details and not moves else None)
    return dict(case=c,summary=summary,contact=trace,old=audit,stops=details,segments=parts,events=events),rows,d


read_radius=read(MODELS["G01"])["geometry"]["wheel_radius_m"]


def checked(tag):
    assert tag.isidentifier()
    folder=ROOT/tag
    end=read(folder/"exit.json")
    assert end["ok"] and end["code"]==0
    for k,h in end["hashes"].items():
        assert sha(folder/k)==h,k
    cfg=read(folder/"launch.json")
    assert cfg["registered"]==sha(REG)
    for s in folder.glob("slot*"):
        assert not s.is_symlink()
    return folder,cfg


def analyze(tag):
    folder,cfg=checked(tag)
    for i,c in enumerate(cfg["cases"]):
        a,_,_=analyze_slot(folder,i,c)
        print(json.dumps(a["summary"],default=lambda x:x.item(),allow_nan=False))
