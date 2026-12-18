"""Read-only scoring and raw independent policy reconstruction for 4F-2A-R."""
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from run_cobra_renew import stage, finished, read, write, digest
from analyze_cobra_renew import csv, Trace, h, K, N
from verify_cobra_renew import inspect, AX, Job, counterfactual
from audit_cobra_retreat import actions, raw_frames, physical, ticks
from cobra_flex.retreat_net import restore
from cobra_flex.retreat_score import first
from train_cobra_renew import stream


REPORT={"decision":"dev","revise":"repair","review":"dev2","results":"main","covers":"interrupt","replica":"repeat"}


def analyze_run(path,r,net=None,shadow=False):
    key=r["key"]
    t=Trace(path,key)
    d,u=actions(path,key)
    q=pd.read_csv(path/"dispatch.csv",float_precision="round_trip").query("key==@key")
    polls=pd.read_csv(path/"polls.csv",float_precision="round_trip").query("vehicle==@key")
    sensors,x=raw_frames(t,d,u,polls)
    obs=np.load(path/"network.npz")
    np.testing.assert_array_equal(sensors,obs["sensors"][:,t.i])
    np.testing.assert_array_equal(x,obs["inputs"][t.i])
    receive=read(path/"handoff.json")
    np.testing.assert_array_equal(receive["raw"][t.i],t.x[N-1])
    assert receive["seq"][t.i]==int((polls.scheduled_poll_s<=36.85+1e-10).sum())
    sent=u[K:,0]<0
    ask=q.proposal.to_numpy()
    pending=np.r_[False,(q.proposal&q.enqueue_ok).to_numpy()[:-1]]
    cover=q.override.to_numpy()
    if r["role"] in ("count5","L5","T5"):
        m=read(path/"registered.json")[t.i]["n"]
        np.testing.assert_array_equal(cover,pending&(np.arange(300)>=m//2)&(np.arange(300)<m//2+5))
        if r["role"]=="count5":
            assert sent.sum()==m and np.array_equal(ask,sent.cumsum()<m)
    else:
        assert not cover.any()
    np.testing.assert_array_equal(pending,q.pending)
    np.testing.assert_array_equal(sent,pending&q.send_ok.to_numpy()&~cover)
    np.testing.assert_array_equal(sent,q.actual)
    info=dict(id=r["id"],polls=len(polls),rows=len(x),handoff_seq=receive["seq"][t.i],
              in_flight=int(((polls.scheduled_poll_s<=36.85+1e-10)&(polls.receive_time_s>36.85+1e-10)).sum()),
              denied=int((~q.send_ok).sum()),covered=int(cover.sum()),mismatch=0,warm=h(x[:40]),
              R=int(sent.sum()),pending_out=bool(ask[-1]),max_input_error=0)
    decisions=[]
    if r["learned"]:
        assert net is not None
        proba,hs=stream(net,torch.from_numpy(x[None]))
        p=proba[0]
        err=abs(p-q.p.to_numpy())
        hidden=abs(hs[0]-obs["hidden"][:,t.i])
        assert err.max()<=1e-10 and hidden.max()<=1e-10 and np.array_equal(p>.5,ask)
        info.update(prob_error=float(err.max()),hidden_error=float(hidden.max()),margin=float(abs(p-.5).min()))
        shadows={}
        if shadow:
            for name,cols in {"wheel":[2,7,12,17],"imu":[0,1],"both":[0,1,2,7,12,17]}.items():
                v=x.copy()
                v[:,cols]=0.
                masked=stream(net,torch.from_numpy(v[None]))[0][0]
                flips=(masked>.5)!=ask
                info[name+"_flips"]=int(flips.sum())
                info[name+"_first"]=first(flips)
                info[name+"_max_dp"]=float(abs(masked-p).max())
                shadows[name]=masked
        decisions=[dict(id=r["id"],j=i,t=i*.05,world=(K+i)*.05,actual=sent[i],proposal=ask[i],
            override=cover[i],probability=p[i],log=q.p.iloc[i],**{k:v[i] for k,v in shadows.items()})
            for i in range(300)]
    return info,decisions,t,u


def independent(t,u,base,r):
    s=physical(t,u,base,r,r["eps_mm"])
    x=t.x[N:]
    z=t.z[N:]
    v=x[:,7:10].astype(float)@AX
    on=x[:,19:23]>.01
    safe=(x[:,3:7].max(1)<.30)
    clear=safe&(z[:,:,1:].max((1,2))<=.01)
    slow=(np.sqrt(v*v+x[:,8].astype(float)**2)<=.01)&(abs(t.y[N:])<=.05)&(abs(x[:,11:15]).max(1)<=.2)
    ok=slow&clear&(u[K:]==0).all(1).repeat(100)
    qualified=[l+1000 for l,b in ticks(ok) if b-l>=1001]
    i=qualified[0] if qualified else None
    passed=i is not None and len(ok)-1-i>=4000 and ok[i:].all()
    entered=np.any(~safe&np.maximum.accumulate(safe))
    safe_rear=(x[:,5:7].max()<.30 and z[:,2:,1:].max()<=.01)
    motion=bool(s["contribution"] and passed and not entered and safe_rear and
        r["permission"] and not r["edge"] and r["start"] and r["prefix_contact"])
    assert motion==r["motion"] and bool(entered)==r["reentry"]
    assert pd.isna(r["motion_confirm"]) if i is None else abs((i+1)/2000-r["motion_confirm"])<1e-9
    def contact(a):
        return bool(a.mean(0).min()>=.95 and (a[:,:2].any(1)&a[:,2:].any(1)).all() and
                    all(max((b-l for l,b in ticks(~v)),default=0)<=4 for v in a.T))
    assert contact(on)==r["contact"]
    if i is not None:
        assert contact(on[i:])==r["support_post"]
        assert abs(1000*((x[-1,:3].astype(float)-x[i,:3])@AX)-r["motion_drift_mm"])<1e-6
    j=first(clear&(z[:,:,0]>.01).all(1))
    if j is not None:
        p=x[j:,:3]@AX
        assert abs((p[0]-p.min())*1000-r["over_mm"])<1e-6
    return dict(**s,motion=motion,contact=contact(on),reentry=entered)


def compare_dev(t,root,r):
    path=stage(root,"labels")
    active=finished(root,"labels")["active"]
    pool=read(path/"rows.json")
    teacher=next(v for v in pool if v["id"] in active and v["switches"]==2)
    ref=Trace(Path(teacher["path"]),teacher["key"])
    def seq(trace):
        return trace.d.M1.to_numpy()[K:]<0
    act=seq(t)
    target=seq(ref)
    fork=counterfactual(act,target)
    i=300 if fork is None else fork[0]+1
    t.prefix(ref,K+i)
    result=dict(teacher=teacher["id"],decision=None if fork is None else i-1,
                send=None if fork is None else i,matched=K+i,alternative=bool(target[i]) if i<300 else None,batch=[])
    if r["motion"] or not fork:
        return result
    return correction(root,r,act,target,result,pool)


def review(root,s,out):
    batch=REPORT[s]
    rows,traces=inspect(root,batch,out)
    path=stage(root,batch)
    if s=="revise":
        return correction_labels(root,out,rows,traces)
    artifact=read(path/"model.json")
    source=finished(root,{"decision":"fit","review":"tune"}.get(s,"freeze"))
    assert source["sha"]==artifact["sha"]
    net=restore(Path(artifact["path"]),artifact["sha"])
    recon=[]
    for r in rows:
        info,_,t,u=analyze_run(path,r,net)
        recon.append(info)
        r["autonomous_motion"]=bool(r["motion"] and r["role"]=="L" and not r["external"] and
                not info["covered"] and not info["denied"] and not info["mismatch"])
        if batch in ("repeat","interrupt"):
            prior=Trace(stage(root,"main"),Job("L" if r["role"]=="L" else "T",r["entry"]).key)
            if batch=="repeat":
                r["same_physics"]=all(np.array_equal(getattr(t,a),getattr(prior,a)) for a in ("x","y","z"))
                r["same_wire"]=bool((t.d.M1==prior.d.M1).all())
    csv(out,"reconstruction",recon)
    csv(out,"trials",rows)
    write(out/"rows.json",rows)
    result=dict(verified=sorted({r["entry"] for r in rows}),cases=len(rows))
    if s in ("decision","review"):
        r=next(r for r in rows if r["role"]=="L")
        result.update(passed=r["autonomous_motion"],model=artifact["sha"],motion=r["motion"])
        if s=="decision":
            result.update(compare_dev(traces[r["key"]],root,r))
    return result


def correction(root,r,act,target,result,pool):
    # Only motion failure and an actual, distinguishable divergence justify this branch.
    i=result["send"]
    stem="".join("R" if a else "H" for a in act[1:i])
    known={}
    for item in pool+[r]:
        trace=pd.read_csv(Path(item["path"])/(item["key"]+".csv"))
        key="".join("R" if x<0 else "H" for x in trace.M1.to_numpy()[K+1:])
        known[key]=item["id"]
    reused=[]
    for extra in dict.fromkeys([0,1,2,3,4,5,6,8,10,12,16,20,int(target[i:].sum())]):
        if extra>300-i:
            continue
        word=stem+"R"*extra
        if word.ljust(299,"H") in known:
            reused.append(known[word.ljust(299,"H")])
        elif len(result["batch"])<12:
            result["batch"].append(Job("fix%d"%extra,n=word.count("R"),sequence=word.ljust(300,"H"),
                                        forced=("1"*len(stem)).ljust(300,"0")).row())
    result.update(reused=reused)
    return result


def correction_labels(root,out,rows,traces):
    from label_cobra_renew import data,assign
    dev=stage(root,"decision")
    decision=read(dev/"done.json")
    before=next(r for r in read(dev/"rows.json") if r["role"]=="L")
    trace=Trace(Path(before["path"]),before["key"])
    send=decision["send"]
    for t in traces.values():
        t.prefix(trace,K+send)
    # Reused measured alternatives may have been seen before; no replayed-prefix loss.
    reused=[r for r in read(stage(root,"labels")/"rows.json") if r["id"] in decision["reused"]]
    items=data([before]+rows+reused)
    for r,x,u,f in items:
        f[:send-1]=1
        if r is not before:
            Trace(Path(r["path"]),r["key"]).prefix(trace,K+send)
            if (u[send]!=decision["alternative"] or send in r["gap_ticks"]):
                r["teacher"]=False
    return assign(items,finished(root,"labels")["nstar"],out,True)


def completeness(rows):
    seen={r["id"] for r in rows}
    manifest=[]
    for batch,entries,roles in [
        ("dev",["P01"],["Z","Z2","T","L"]),("dev2",["P01"],["L"]),
        ("main",["P01","P06","R2"],["Z","Z2","T","L"]),
        ("interrupt",["P01"],["T5","count5","L5"]),("repeat",["P01","P06"],["L"])]:
        for e in entries:
            for role in roles:
                key=batch+"/"+Job(role,e).key
                manifest.append(dict(id=key,present=key in seen,reason=None if key in seen else
                    "conditional correction not run" if batch=="dev2" else "no verified run"))
    return manifest


def contrasts(rows,tables,out):
    pairs=[]
    for x,y in combinations(rows,2):
        if x["batch"] not in ("main","interrupt","repeat","dev","dev2") or y["batch"] not in (
                "main","interrupt","repeat","dev","dev2"):
            continue
        a,b=x["id"],y["id"]
        u,v=tables[a],tables[b]
        same_entry=x["entry"]==y["entry"]
        diff=first(u.d.M1.to_numpy()[K:]!=v.d.M1.to_numpy()[K:])
        start=first(u.d.decision.to_numpy()[K:]!=v.d.decision.to_numpy()[K:])
        length=300 if diff is None else diff
        physical=all(np.array_equal(getattr(u,k)[:N+100*length],getattr(v,k)[:N+100*length])
                     for k in ("x","z","y"))
        if same_entry:
            assert physical
        pairs.append(dict(left=a,right=b,same_entry=same_entry,same_phys_until_send=physical,
            warm_delta=np.max(abs(u.f[698:738]-v.f[698:738])),first_decision=start,first_send=diff,
            wire_delta=y["R"]-x["R"],net_delta_mm=y["net_mm"]-x["net_mm"],
            clearance_delta_mm=y["clearance_mm"]-x["clearance_mm"]))
    csv(out,"contrasts",pairs)


def analyze(root,s,out):
    state=read(root/"state.json")
    inventory=stage(root,"inventory")
    records=read(inventory/"rows.json")
    old_count=len(records)
    records.extend(pd.read_csv(inventory/"contact/trials.csv").to_dict("records"))
    if "supplement" in state["stages"]:
        records.extend([r for r in read(stage(root,"labels")/"rows.json") if r["batch"]=="supplement"])
    for report,batch in REPORT.items():
        if report not in state["stages"]:
            continue
        folder=stage(root,report)
        if (folder/"rows.json").exists():
            records.extend(read(folder/"rows.json"))
        else:
            records.extend(pd.read_csv(folder/"trials.csv").to_dict("records"))
    agreements=[]
    network=[]
    checks=[]
    subset={}
    zeros={}
    for r in records:
        tag=r["id"]
        path=Path(r["path"])
        batch=r["batch"]
        net=None
        if r["learned"]:
            artifact=read(path/"model.json")
            net=restore(Path(artifact["path"]),artifact["sha"])
            if batch in ("main","repeat","interrupt"):
                assert artifact["sha"]==finished(root,"freeze")["sha"]
        info,decisions,t,u=analyze_run(path,r,net,True)
        if batch in ("main","repeat","interrupt","dev","dev2"):
            subset[tag]=t
        if r["role"]=="Z":
            zeros[batch,r["entry"]]=t
        base_batch=batch if batch in ("dev","dev2","main","zero") else (
            "main" if batch in ("repeat","interrupt") else "zero")
        zref=zeros[base_batch,r["entry"]]
        # A run cannot borrow a baseline from a different entry.
        independent_score=independent(t,u,zref,r)
        checks.append(dict(id=tag,**independent_score))
        agreements.append(info)
        network.extend(decisions)
        if len(checks)%10==0:
            print("reconstructed",len(checks),tag,flush=True)
    csv(out,"roles",completeness(records))
    csv(out,"reconstruction",agreements)
    csv(out,"endpoints",checks)
    csv(out,"all_trials",records)
    csv(out,"network",network)
    contrasts(records,subset,out)
    explain_feedback(subset,out)
    positions(subset,records,out)
    csv(out,"matrix",[r for r in records if r["batch"] in ("main","interrupt","repeat")])
    return dict(trajectories=len(records),historical=old_count,new=len(records)-old_count,
        physical_prefixes=len({r["prefix_sha"] for r in records}),
        full_physics=len({r["trajectory"] for r in records}),execution_histories=len({r["sent_sha"] for r in records}),
        feedback_histories=len({r["warm_sha"] for r in records}),endpoint_rows=len(records)*103700,
        post_rows=len(records)*30000,polls=sum(r["polls"] for r in agreements),
        probability_max=max((r["prob_error"] for r in agreements if "prob_error" in r),default=None),
        hidden_max=max((r["hidden_error"] for r in agreements if "hidden_error" in r),default=None),
        mismatches=sum(r["mismatch"] for r in agreements),predictions=len(network),
        assessed=len(checks),blind=0,skipped=state["skipped"])


def explain_feedback(subset,out):
    """Same command, different received signal. Stop a comparison at the first differing send."""
    pairs=[]
    for left,right in combinations(subset,2):
        if not (left.endswith("_L") and right.endswith(("_L","_L5"))):
            continue
        a,b=subset[left],subset[right]
        kk=first(a.d.M1.to_numpy()[K:]!=b.d.M1.to_numpy()[K:])
        last=min(300,(kk if kk is not None else 299)+1)
        i=slice(K,K+last)
        delta=abs(a.f[i]-b.f[i])
        p=a.d.prob.to_numpy()[i]
        q=b.d.prob.to_numpy()[i]
        pairs.append(dict(left=left,right=right,common_observations=last,
            first_sensor=first((delta>0).any(1)),wheel_max_rad_s=float((delta[:,2:22:5]*8).max()),
            imu_ax_max=float(delta[:,0].max()*9.81),yaw_max=float(delta[:,1].max()),
            max_probability=float(abs(p-q).max()),first_flip=first((p>.5)!=(q>.5)),first_wire=kk))
    csv(out,"received_pairs",pairs)


def positions(traces,records,out):
    """Endpoint diagnostics only. No thresholds or inputs are modified."""
    lookup={r["id"]:r for r in records}
    rows=[]
    for tag,t in traces.items():
        r=lookup[tag]
        x=t.x[N:]
        front=1000*(.30-x[:,3:5].astype(float).max(1))
        best=int(front.argmax())
        entry=t.x[N-1,3:5].astype(float).max()
        support=(t.z[N:,:,0]>.01).all(1)&(t.z[N:,:,1:]<=.01).all((1,2))
        ci=r["motion_confirm"]
        begin=round(ci*2000)-1 if pd.notna(ci) else None
        missing=~support[begin:] if begin is not None else None
        after=first(missing) if missing is not None else None
        rows.append(dict(id=tag,initial_intrusion_mm=1000*(entry-.30),
            peak_clearance_mm=front[best],peak_clearance_s=(best+1)/2000,
            end_clearance_mm=front[-1],last_to_best_mm=front[best]-front[-1],
            joint_span_ms=max(0,r["hold_ms"]-.5),
            first_load_gap_post_s=None if after is None else (begin+after+1)/2000,
            support_missing_post_n=None if missing is None else missing.sum(),
            longest_gap_post_ms=None if missing is None else max((b-a for a,b in ticks(missing)),default=0)*.5,
            motion_observed_s=15-ci if pd.notna(ci) else None,
            interrupted_after_confirm=r["motion_break"] if pd.notna(ci) else None,
            wheel_tolerance_samples=int((abs(x[:,11:15])<=.20).all(1).sum())))
    csv(out,"clearance_and_support",rows)
