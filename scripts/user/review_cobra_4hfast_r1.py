"""Per-attempt evidence from R1 endpoints, separate task, actuator and contact gates."""
import json
from itertools import groupby
import numpy as np
from run_cobra_4hfast_r1 import ROOT,PACK,read,sha,store,REG
from analyze_cobra_4hfast_r1 import data,DT,parking as original_parking,segment,contact,longest
from analyze_cobra_4hfast import index,first,load_slot,AXIS
from cobra_flex.flow4h_r1.plan import surface,inside
from cobra_flex.flow4h_physics.mission import extent
from export_cobra_4hfast import write_table,divergence


def parking(*args):
    p=original_parking(*args)
    p["okay"]=bool(p["okay"] and p["max_translation_mm"]<=20.)
    return p


def finalize(a):
    if a.stage=="freeze":
        from freeze_cobra_4hfast_r1 import freeze
        return freeze()
    from export_cobra_4hfast_r1 import publish
    return publish(a.tag or "six")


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
               np.all(abs((final[99::100,:3]@AXIS-np.array([row["p"][0]for row in o[-20:]]))/.05-.20)<=.01))
    straight=[s for s in parts if s["phase"] in ("forward","trial","final","change","return")]
    track=all(s["tracking"] is not False for s in straight)
    fit=contact(x,d["tiles"])
    gap_ms=.5*longest((x[:,19:23]<=.01).all(1))
    height=a[:,5:9]*np.hypot(1.,.08)-x[:,3:7]*.08
    off=(x[:,19:23]<=.01).all(1)
    off_travel=np.sum(abs(np.diff(pos))[off[1:]])
    normal=abs(a[:,9:11]).max()
    invalid=bool(gap_ms>=10 or height.min()<.02 or height.max()>.08 or normal>.5)
    corridor=bool(inside(pos,x[:,1],x[:,10]).all() and x[:,3:7].min()>-2.8 and x[:,3:7].max()<7.8
                  and abs(a[:,1:5]).max()+.011<2)
    arrival=bool(tail and ix is not None and reached[ix:].all() and corridor and track)
    marks=[dict(t=r["k"]*.05,task=r["task"],demand=r["ref"],heading=r["p"][2],mark=r["mark"])
           for r in o if r.get("mark")]
    logs=[]
    geometry=surface(c["scene"])
    for notice in (e for e in ev if e["event"]=="notice_ack"):
        start=notice["effect"]
        assert start==notice["k"]+1 and o[start]["src"]=="Y_STOP_ACK" and not w[start].any()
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
        logs.append(dict(a=start,first=stage1,M3_stop=stage2,extra_stop=stage3,entry=entry,first_reverse=b*.05 if neg else None,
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
        first_failure="misstop" if logs and c["scene"] in ("S1","S2","S3") else "support" if invalid else
             None if task else "no_turn_permission" if handled else "unprotected" if protect_only and not logs else
             "tracking" if not track else end)
    return dict(summary=summary,events=ev,parts=parts,stops=logs,contact=fit,marks=marks)
