"""R6 sequential audits. Only this offline process can access the evaluation labels."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import analyze_cobra_coherent as old
import analyze_cobra_risk as a
from analyze_cobra_first import Trace, contact_gate, failures
from analyze_cobra_timing import baseline, receiver_history
from run_cobra_settled import BAG, read, write, stage, digest, finished, registry
from cobra_flex.settled_plan import Route, MEDIA, CHANGES
from cobra_flex.settled_actor import load, Arbitration, Diverged, EXPECTED


def setup(folder,destination):
    global root,out,prev,source
    root,out=folder,destination
    prev=Path(read(root/"preregistration.json")["old"])
    source=stage(prev,"fit")
    old.setup(prev,out)


def csv(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False,na_rep="NA")


def seal(**kw):
    write(out/"done.json",dict(ok=True,**kw))


def hu(m="O070",suffix=""):
    return Trace(stage(prev,"counter" if suffix=="-Pulse" else "play"),m+"-R5-HU"+suffix)


def history():
    assert digest(prev/"state.json")==read(BAG/"index.json")["state"]
    files=read(BAG/"history/input_index.json")
    for s,r in read(prev/"state.json")["stages"].items():
        path=stage(prev,s)
        assert digest(path/"hashes.json")==r["seal"]
        files.update({str(path/k):v for k,v in read(path/"hashes.json").items()})
    for case in (BAG,BAG.parent/"verification",prev/"mask_02"):
        files.update({str(case/k):v for k,v in read(case/"manifest.json").items()})
    for name,h in files.items():
        assert digest(Path(name))==h,name
    write(out/"input_index.json",files)
    csv([dict(source=str(f),records=len(pd.read_csv(f))) for f in BAG.rglob("*.csv")],"coverage")
    b=baseline()
    np.testing.assert_allclose([b.front,b.rear],[5.6615,7.2195])
    actor=load("HU-200",source)
    for r in old.registry(prev,"play"):
        t,base,row,extra=old.check_actor(stage(prev,"play"),r,old.actor(r.network))
        if r.network!="R5-HU":
            continue
        if r.material!="O070":
            assert not row["requests"] and not row["zero_ticks"]
            np.testing.assert_allclose(row["exit_s"],17.2955 if r.material=="D" else 21.001)
            continue
        assert t.k==137
        short,long=extra["windows"]
        np.testing.assert_allclose([row["first_request_s"],row["slower_s"],short["confirm_s"],short["observed_s"],
             short["end_s"],short["dmin_mm"]],[6.8,6.8505,9.031,3.819,12.85,28.716],atol=.0005)
        if r.latch:
            np.testing.assert_allclose([long["end_s"],long["observed_s"],long["drift_mm"],t.d.prob[582],
                 abs(t.x[18062:,11]).max()],[36.85,27.819,-12.877,.487677,.19363],atol=.0005)
            assert long["hold_breaks"]==0
        else:
            np.testing.assert_allclose([t.d.prob[546],t.d.velocity[547],long["hold_exit_s"],t.rear,
                a.clearance(t.x[54699:54700]).min()],[.469196,.30,27.3615,27.7585,49.263],atol=.0005)
            assert t.d.applied[137:547].sum()==410 and not t.d.applied[547]
    pulse=hu("O080","-Pulse")
    np.testing.assert_allclose(actor.prob(*old.inputs(pulse))[137],.497476,atol=1.e-6)
    paths=pd.read_csv(BAG/"history/paths.csv")
    long=paths[paths.H==600].query("status=='measured'")
    assert long.loc[(long.behavior==True)&(long.isolated==False),"send"].tolist()==[137]
    seal(files=len(files),ref=137,contacts=read(BAG/"physics/done.json"),pulse=pulse.d.prob[137])


def replay(task,t,pure,net):
    # Read measurement k only after committing the computed packet for k-1.
    from cobra_flex.risk_stop import sensors
    tf=pd.read_csv(t.path/(t.key+".csv"),float_precision="round_trip",
                   dtype={"imu_ax":np.float32,"imu_yaw":np.float32})
    radius=t.rt["source"]["wheels"]["front_left"]["radius_m"]
    agent=Arbitration(task,net,radius)
    u=old.packet_trace(t)
    frames=np.zeros((40,23),dtype=np.float32)
    records=[]
    for k,row in enumerate(tf.to_dict("records")):
        frames[:-1]=frames[1:]
        frames[-1]=sensors([row["imu_ax"],row["imu_yaw"]],row,row["t"])
        v,x=agent.propose(frames,row["ref"],row["nav"])
        agent.accept_sent(x,u[k])
        records.append(dict(**v,trace=t.key,path=str(t.path),slot=t.i))
    q=pd.DataFrame(records)
    blocked=q[q.blocked]
    j=int(blocked.index[0]) if len(blocked) else len(q)
    t.prefix(pure,j)
    np.testing.assert_array_equal(read(t.path/"reset_pose.json")["actual"][t.i],
                                  read(pure.path/"reset_pose.json")["actual"][pure.i])
    until=min(j+1,len(q),len(pure.d))
    np.testing.assert_array_equal(q.pending[:until],pure.d.queued[:until])
    np.testing.assert_array_equal(q.request[:until],pure.d.request[:until])
    np.testing.assert_allclose(q.p[:until],pure.d.prob[:until],atol=1.e-9,rtol=0)
    np.testing.assert_allclose(q.p,t.d.prob,atol=1.e-9,rtol=0)
    if j<len(q):
        assert pure.d.velocity[j]>0 and abs(q.proposal[j]-pure.d.velocity[j])<1.e-10
    m=agent.manager
    assert sum(r["transition"] for r in m.acks)==int(bool(m.acks))
    unauthorized=(~q.allowed & q.final.gt(0)).sum()
    assert unauthorized==0 and (q.received==q.request.ne(q.request.shift(fill_value=False))&q.request).all()
    result=dict(id=task,reference=t.key,path=str(t.path),ticks=len(q),slot=t.i,equal=True,
        edges=len(m.acks),received=m.acks[0]["accepted_s"] if m.acks else None,
        revoked=m.from_tick/20 if m.from_tick is not None else None,
        denied_at=blocked.time.iloc[0] if len(blocked) else None,
        blocked=len(blocked),duration=len(blocked)*.05,network=q.applied_by_actor.sum(),
        unauthorized=unauthorized,error=max(abs(q.p-t.d.prob)),first_different=j if len(blocked) else None)
    return result,records,m.acks


def primary():
    net=load("HU-200",source)
    summary=[];ticks=[];acks=[];fallback=[]
    for m in MEDIA:
        key=Route("R0",m,"HU-200","task").key
        pure=hu(m)
        t=hu(m,"-Z") if m=="O070" else pure
        try:
            rec,rows,ev=replay(key,t,pure,net)
        except (Diverged,AssertionError) as exc:
            fallback.append(key)
            summary.append(dict(id=key,equal=False,error=str(exc)))
            continue
        summary.append(rec)
        ticks.extend(rows)
        acks.extend(ev)
    csv(summary,"task")
    csv(ticks,"authority")
    csv(acks,"ack")
    seal(fallback=fallback,verified=len(ticks),summary=summary)


def fit():
    from cobra_flex.coherent_policy import costs,combine
    torch.set_num_threads(1)
    assert not list(root.glob("fit_*/*.pt"))
    index,f,u=old.training_set()
    data=np.load(source/"training.npz")
    for key,x in [("sensor",f),("packets",u)]:
        np.testing.assert_array_equal(data[key],x)
    assert [v["n"] for v in index]==[540,540,76,1,119,480]
    assert digest(out/"sources.csv")==digest(source/"sources.csv")
    ref=pd.read_csv(source/"segments.csv",float_precision="round_trip")
    orig=pd.read_csv(source/"loss.csv",float_precision="round_trip")
    assert ref[ref.model=="R5-HU"].groupby("epoch").errors.sum().loc[[190,195,199,200]].tolist()==[385,48,3,2]
    snapshots={};logs=[];segments=[]
    ready={}
    for kind in EXPECTED:
        torch.manual_seed(42)
        net,opt=load(kind+"-200",source,resume=True)
        ready[kind]=net,opt,net.inputs(f,u)
    # Verify BOTH continuations before updating either one.
    for epoch in range(200,301):
        for kind,(net,opt,x) in ready.items():
            name=kind+"-300"
            parts=net(x).split([v["n"] for v in index])
            normal=[];groups={}
            for meta,logits in zip(index,parts):
                pos=meta["positive"]
                value,c=costs(logits,pos)
                if meta["send"]:
                    groups.setdefault(meta["send"],[]).append(value)
                else:
                    normal.append(value)
                p=logits.detach().sigmoid()
                wrong=torch.where((p>.5)!=pos)[0]
                first_bad=int(wrong[0])+meta["first"] if len(wrong) else None
                segments.append(dict(model=name,epoch=epoch,send=meta["send"],segment=meta["segment"],
                    mean=c.detach().mean().item(),worst5=c.detach().topk((len(c)+19)//20).values.mean().item(),
                    weak_correct=1-(p-int(pos)).abs().max().item(),loss=value.item(),peak_nll=c.max().item(),max_error=(p-int(pos)).abs().max().item(),
                    weak_tick=meta["first"]+int(c.argmax()),errors=len(wrong),
                    false_positive=None if pos else first_bad,miss=first_bad if pos else None))
            danger,weights=combine([(s,torch.stack(v).mean()) for s,v in groups.items()])
            loss=(sum(normal)+danger)/3
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.parameters_to_vector([p.grad for p in net.parameters()]).norm()
            assert torch.isfinite(loss) and torch.isfinite(norm)
            logs.append(dict(model=name,epoch=epoch,D=normal[0].item(),O080=normal[1].item(),O070=danger.item(),
                loss=loss.item(),grad=norm.item(),**{f"share_{s}":w.item() for s,w in zip(groups,weights)}))
            if epoch==200:
                base="R5-"+kind
                prev_loss=orig[(orig.model==base)&(orig.epoch==200)].iloc[0]
                assert logs[-1]["loss"]==prev_loss.loss and logs[-1]["grad"]==prev_loss.grad
                assert [v["errors"] for v in segments[-6:]]==([0,0,1,0,49,480] if kind=="H" else [0,0,0,0,0,2])
                ordered=ref[(ref.model==base)&(ref.epoch==200)]
                assert ordered.loss.tolist()==[v["loss"] for v in segments[-6:]]
        if epoch<300:
            for _,opt,_ in ready.values():
                opt.step()
    csv(logs,"loss")
    csv(segments,"segments")
    for kind,(net,opt,x) in ready.items():
        name=kind+"-300"
        file=out/(name+".pt")
        torch.save(dict(name="R5-"+kind,display=name,epoch=300,parent=EXPECTED[kind],use_u=net.use_u,
             actor=net.state_dict(),optimizer=opt.state_dict()),file)
        snapshots[name]=dict(checkpoint=digest(file),parent=EXPECTED[kind],updates=100,
            weights=old.dense.h(torch.nn.utils.parameters_to_vector(net.parameters()).detach()),
            moments=[int(v["step"]) for v in opt.state.values()],use_u=net.use_u)
    b=baseline()
    obs=old.inputs(b)
    timely=[]
    for name in snapshots:
        model,_=load(name,source,out,resume=True)
        k=np.flatnonzero((model.prob(*obs)>.5)&(b.d.ref.to_numpy()>0))
        snapshots[name]["first"]=int(k[0]) if len(k) else None
        if len(k) and k[0]/20>=b.front and (k[0]+1)/20<b.rear:
            timely.append(name)
    seal(models=snapshots,timely=timely,training=digest(source/"training.npz"))


def candidate(r):
    return Trace(stage(root,"nominal"),r.key)


def select():
    from cobra_flex.settled_plan import SPEC
    summary=[];fallback=[];tasks=[];ticks=[];acks=[]
    priority={}
    ref=hu("O070","-Z")
    for name in ("H-300","HU-300"):
        net=load(name,source,stage(root,"fit"))
        ok=True
        for r in registry(root,"nominal"):
            if r.network!=name:
                continue
            t=candidate(r)
            b=baseline(r.material)
            d=t.d
            k=t.k
            t.prefix(b,int(k) if k is not None else min(len(d),len(b.d)))
            p=net.prob(*old.inputs(t))
            np.testing.assert_allclose(p,d.prob,rtol=0,atol=1e-9)
            np.testing.assert_array_equal(d.request,(p>.5)&(d.ref>0))
            peak=int(p[60:].argmax())+60
            exit_s=a.onset((t.x[:,3:7]>=2.30).all(1),1,a.DT)
            row=dict(id=t.key,network=name,material=r.material,mode=r.mode,first=k,requests=d.request.sum(),
                     peak=p[peak],peak_s=peak/20,exit_s=exit_s,contact=contact_gate(t.x),ticks=len(d))
            if r.material=="O070":
                z=bool(k and len(d)==k+600 and d.applied.iloc[k:].all())
                res=a.stopping(t.key,t.x,t.y,t.pos,k/20,len(t.x),[],"long") if k else {}
                row.update(res)
                lead=bool(k and k<=ref.k and t.front and (k-1)/20>=t.front and t.diff(b)["response"]<b.rear)
                passed=bool(lead and z and res["strict_hold"] and res["dmin_mm"]>=a.clearance(ref.x).min()
                            and not (t.z[:,2:,1]>.01).any() and not d.edge.any())
            else:
                passed=bool(not d.request.any() and exit_s and not d.edge.any()
                            and d.applied.sum()==int(r.mode=="pulse"))
            row["behavior_criterion"]=passed
            summary.append(row)
            if r.mode!="Z":
                ok &= passed
        priority[name]=ok
    for m in MEDIA:
        key=Route("R0",m,"HU-300","task").key
        pure=candidate(Route("R0",m,"HU-300"))
        t=candidate(Route("R0",m,"HU-300","Z")) if m=="O070" and pure.k else pure
        try:
            rec,rows,ev=replay(key,t,pure,net)
        except (Diverged,AssertionError) as exc:
            fallback.append(key)
            tasks.append(dict(id=key,equal=False,error=str(exc)))
            continue
        tasks.append(rec)
        ticks.extend(rows)
        acks.extend(ev)
    csv(summary,"recommendation")
    csv(tasks,"task")
    csv(ticks,"authority")
    csv(acks,"ack")
    seal(fallback=fallback,verified=len(ticks),summary=tasks,nominal=priority,
        priority="HU-300" if priority["HU-300"] else ("H-300" if priority["H-300"] else "none"),
        rationale=SPEC["promotion"],system="HU-200",ablation_also_passes=priority["H-300"],
        stress=[r.row() for r in registry(root,"stress")],model_hashes=finished(root,"fit")["models"])


def references():
    tr=old.prior.long_ref(137)
    res=[]
    rows=[]
    for name in ("H-200","HU-200","H-300","HU-300"):
        net=load(name,source,stage(root,"fit"))
        f,u=old.inputs(tr)
        p=net.prob(f,u)
        for label,lo,hi,pos in (("approach",60,136,False),("first",136,137,True),
                                ("short",137,256,True),("extra",256,736,True)):
            seg=p[lo:hi]
            res.append(dict(model=name,path=str(tr.path),vehicle=tr.key,segment=label,
                first=lo,last=hi-1,expected=pos,first_probability=seg[0],wrong=int(((seg>.5)!=pos).sum()),
                margin=(seg-.5 if pos else .5-seg).min(),weak_tick=lo+int((seg if pos else -seg).argmin())))
        if name.startswith("HU"):
            for t in (tr,baseline("D"),baseline("O080")):
                f,u=old.inputs(t)
                actual=net.prob(f,u)
                masked=u.copy()
                masked[...,0]=0
                blank=f.copy()
                blank[:,:,:2]=0
                blank[:,:,2:22:5]=0
                values,sensors=net.prob(f,masked),net.prob(blank,u)
                for k in range(60,len(actual)):
                    phase=("normal" if t!=tr else "approach" if k<136 else "first" if k==136
                           else "queued" if k==137 else "first_visible" if k==138 else "establish" if k<181
                           else "hold" if k<736 else "outside")
                    rows.append(dict(vehicle=t.key,model=name,phase=phase,k=k,t=k/20,p=actual[k],
                        clear_values=values[k],clear_sensors=sensors[k],
                        value_flip=(actual[k]>.5)!=(values[k]>.5),sensor_flip=(actual[k]>.5)!=(sensors[k]>.5)))
    csv(res,"reference")
    csv(rows,"masks")
    csv(pd.DataFrame(rows).groupby(["model","vehicle","phase"],sort=False).agg(
        ticks=("p","size"),min_p=("p","min"),max_p=("p","max"),
        min_values=("clear_values","min"),max_values=("clear_values","max"),
        flipped_values=("value_flip","sum"),flipped_sensors=("sensor_flip","sum")).reset_index(),"mask_summary")
    x=np.load(source/"training.npz")
    extra=net.inputs(x["sensor"],x["packets"]).numpy()[:,-40:]
    csv([dict(col=j+135,unique=np.unique(col).size,first_equal=135+next(i for i in range(j+1)
             if np.array_equal(extra[:,i],col)),minimum=col.min(),maximum=col.max())
             for j,col in enumerate(extra.T)],"columns")


def simulation_inputs(t,net,cache):
    from cobra_flex.first_policy import features
    frames,target=old.inputs(t)
    d=t.d
    if cache is not None:
        np.testing.assert_array_equal(cache[:len(d),t.i],target)
    if net is None:
        return frames,np.zeros(len(d)),None
    # Recompute the sent-command half directly from each outgoing wire history.
    assert a.IDS==["M1","M2","M4","M3"]
    u=d[a.IDS].values.astype(float)*a.RAD_S_PER_UNIT
    parts=[]
    total=np.concatenate([np.zeros((1,4)),u.cumsum(axis=0)])[:-1]
    k=np.arange(len(d))
    for span in (1,5,10,20,40):
        count=np.minimum(k,span)[:,None]
        avg=(total-total[np.maximum(k-span,0)])/np.maximum(count,1)/8
        parts.extend((avg,np.repeat(count/span,4,axis=1)))
    cols=np.column_stack(parts)
    x=net.inputs(frames,target).numpy()
    np.testing.assert_array_equal(features(frames).numpy(),x[:,:135])
    np.testing.assert_allclose(x[:,135:],cols if net.use_u else 0.,rtol=0,atol=1e-12)
    p=net.prob(frames,target)
    err=np.abs(d.prob.to_numpy()-p)
    assert err.max()<=1.e-9
    return frames,p,dict(ticks=len(p),peak_error=err.max(),peak_tick=err.argmax(),features=x.shape[1],
                         feature_sha=old.dense.h(x),**old.causal(t,net,p,target))


def condition(t,r,b,pure,cache,tables,meta):
    """Check each real vehicle, including the arbitration path before physical classification."""
    from types import SimpleNamespace
    from cobra_flex.settled_plan import timing
    from cobra_flex.night import median_alert
    from analyze_cobra_first import timing as reactions
    from analyze_cobra_night import features as diagnostics
    from verify_cobra_night import evaluate_one
    network=r.network!="B1"
    task=r.mode=="task"
    pulse=r.mode=="pulse"
    d,k=t.d,t.k
    cfg=timing(t.rt["timing"],r.case)
    if (t.path/"timings.json").exists():
        assert read(t.path/"timings.json")[t.i]==cfg
    def mats(tr):
        top=tr.init["roots"][tr.i]+"/"
        return {w[len(top):]:v for w,v in tr.rt["materials_min"].items() if w.startswith(top)}
    ref=meta["original"]
    assert len(mats(t))==7 and mats(t)==mats(ref)
    for field in ("source_USD_equal","full_config_equal","timing","clock","geometry","joint_ids",
                  "body_ids","actuator","iq_valid"):
        assert t.rt[field]==ref.rt[field]
    assert t.rt["full_config_equal"] and t.rt["source_USD_equal"] and abs(d.error[0])<1e-9
    if network:
        t.prefix(b,k if k is not None else min(len(d),len(b.d)))
    actor=load(r.network,source,stage(root,"fit")) if network else None
    frames,p,score=simulation_inputs(t,actor,cache)
    moving=d.ref.to_numpy()>0
    req=(p>.5)&moving
    queued=np.r_[False,req[:-1]]
    expected=queued.copy()
    pulse_at=np.arange(len(d))==61 if pulse else np.zeros(len(d),bool)
    if network:
        np.testing.assert_array_equal(d.decision,p>.5)
        np.testing.assert_array_equal(d.request,req)
        np.testing.assert_array_equal(d.forced,pulse_at)
        tables["reconstruction"].append(score)
        if r.mode=="Z":
            expected=np.maximum.accumulate(queued)
        np.testing.assert_array_equal(d.queued,expected)
    blocked=np.zeros(len(d),bool)
    if task:
        rec,timeline,acks=replay(r.key,t,pure,actor)
        expected_acks=meta["ack"].get(r.key,[])
        assert len(acks)==len(expected_acks)
        for obj,ev in zip(acks,expected_acks):
            assert all(obj[v]==ev[v] for v in ("ack_id","accepted_s","revoked_s","transition","sequence"))
        q=meta["permissions"].get_group(r.key).reset_index(drop=True)
        for field in ("request","pending","queued_next","received","applied_by_actor","allowed","blocked",
                      "positive","proposal","final","b1","tick"):
            np.testing.assert_allclose(q[field], [v[field] for v in timeline],atol=1e-12,rtol=0)
        tables["task"].append(rec)
        tables["ack"].extend(acks)
        tables["authority"].extend(timeline)
        blocked=q.blocked.to_numpy(bool)
        expected|=blocked
        # Independently construct the physical Z control from its own would-be first request.
        np.testing.assert_array_equal(expected,np.maximum.accumulate(queued))
    elif r.mode=="Z":
        pure.prefix(t,min(len(d),len(pure.d)) if not (d.applied.values[:len(pure.d)]!=
            pure.d.applied.values[:len(d)]).any() else int(np.flatnonzero(d.applied.values[:len(pure.d)]!=
            pure.d.applied.values[:len(d)])[0]))
    expected|=pulse_at
    np.testing.assert_array_equal(d.applied,expected)
    np.testing.assert_array_equal(d.ref.to_numpy(),a.demand(np.arange(len(d)),"B1",149))
    np.testing.assert_array_equal(expected, moving&(old.packet_trace(t)==0).all(1))
    events=meta["events"].get(t.key,[]) if network else []
    rising=np.flatnonzero(np.diff(np.r_[0,req])==1)
    assert len(events)==len(rising)
    for number,(ev,j) in enumerate(zip(events,rising)):
        assert ev["sequence"]==number+1 and ev["stop_requested"] and ev["replan_requested"]
        assert abs(ev["monotonic_s"]-j/20)<1.e-9
        for name,col in (("valid",5),("fresh",6),("age_s",3)):
            np.testing.assert_allclose(ev[name],frames[j,-1,col:-1:5]*(.2 if col==3 else 1))
        tables["reports"].append(dict(id=t.key,**ev))
    # Legacy dynamics/receiver audit needs a synthetic command source for the pulse.
    # The real, unchanged request stream was checked above and is used for all reporting.
    q=d.copy()
    if pulse:
        q.loc[60,["request","decision","prob"]]=1
    diag=diagnostics(d)
    threshold=finished(old.dense.old.night,"history")["threshold"]
    q["score"]=diag.axle
    q["r1"],q["rh"],q["m10"]=diag.R1,diag.RH,diag.m10
    q["m10_alarm"]=[median_alert(z,threshold) for z in diag.to_dict("records")]
    extra={j:[] for j in ("windows","breaks","samples","support","geometry","gaps","progress","near")}
    packet_path=SimpleNamespace(network=network,method=r.method,direct=False,latch=r.mode in ("Z","task"),send=-1)
    row,x,_=evaluate_one(t.key,r.method,r.material,t.x,t.z,t.y,q,t.settle,t.init,t.i,
                         dict(t.rt,timing=cfg),extra,packet_path,threshold)
    for j in ("support","geometry","gaps","progress","near","samples"):
        tables[j].extend(extra[j])
    if pulse:
        assert not req[:62].any(), "Not an isolated intervention"
    j=int(p[60:].argmax())+60
    row.update(case=r.case,mode=r.mode,network=r.network,path=str(t.path),trace=t.key,prefix=True,
               n=len(x),requests=req.sum(),request_events=len(rising),first_request_s=a.onset(req),
               received_s=events[0]["monotonic_s"] if events else None,blocked=blocked.sum(),
               revoked_s=(rising[0]+1)/20 if task and len(rising) else None,
               wait_over=(p[:60]>.5).sum(),peak_p=p[j] if network else None,peak_s=j/20 if network else None,
               first_positive_after_pulse=a.onset((d.t>3.05+1e-8)&(d.velocity>0)) if pulse else None,
               first_block_s=a.onset(blocked),base_front_s=b.front,base_rear_s=b.rear,
               **failures(x),**reactions(t,b))
    if pd.isna(row.get("confirm_s")):
        row["hold_breaks"]=None
    assert row["contact_ok"]==contact_gate(x)
    if network:
        # For the two timing cases compare to the same physical trajectory with nominal reception.
        variation(t,r,frames,cfg,tables,row)
    if k is not None:
        lost=np.flatnonzero(~expected[k:])
        count=int(lost[0]) if len(lost) else len(d)-k
        re=k+count
        row.update(first_packets=count,first_zero_duration=count/20,
            first_redrive_s=re/20 if re<len(d) else None,first_release_s=a.onset((np.arange(len(d))>=k)&~req),
            release_margin_mm=(.30-t.x[re*100-1,5:7].max())*1000 if re<len(d) else None,
            rear_upstream=bool((t.z[k*100,2:,0]>.01).all()),response_lag_s=None if row["slower_s"] is None else row["slower_s"]-k/20)
        if not pulse:
            rx=a.vec(d,"receive_time_s")[k-1]
            row.update(decision_delay_s=(k-1)/20-t.front if t.front is not None else None,
                       base_lead_s=b.rear-k/20 if b.rear is not None else None,
                       last_rx_s=np.nanmax(rx),last_sample_s=np.nanmax(a.vec(d,"sample_time_s")[k-1]),
                       rx_to_decision_s=(k-1)/20-np.nanmax(rx),decision_to_send_s=.05)
    for j in range(len(d)):
        z=min((j+1)*100,len(x))-1
        tables["decisions"].append(dict(id=t.key,tick=j,t=j/20,p=p[j] if network else None,
              request=req[j],queue=queued[j],actual_queue=d.queued[j] if network else None,
              block=blocked[j],forced=pulse_at[j],applied=expected[j],v=d.velocity[j],nav=d.nav[j],
              endpoint=(z+1)*a.DT,speed=x[z,7:10]@a.TANGENT,margin_mm=1000*(.30-float(x[z,5:7].max())),
              **{key:d[key][j] for key in a.IDS}))
    windows(t,r,row,req,queued,blocked,tables)
    return row


def variation(t,r,frames,cfg,tables,row):
    # Counterfactual reception of the EXACT same movement, not a new closed loop.
    if r.case in ("R1","R2"):
        rx=a.Receiver(t.rt["timing"])
        changed=[]
        for j,v in enumerate(frames[:,-1]):
            w=a.sensors([t.d.imu_ax.values[j],t.d.imu_yaw.values[j]],rx.row,j*.05)
            changed.append((np.any(w[2:]!=v[2:]),np.any(w[2:22:5]!=v[2:22:5])))
            block=t.x[j*100:(j+1)*100]
            rx.update(j,block[:,11:15],block[:,35:39])
        row["changed_frames"],row["changed_speed_frames"]=np.sum(changed,0)
        assert row["changed_frames"]>0


def windows(t,r,row,req,queue,blocked,tables):
    if r.material!="O070" or r.network=="B1":
        return
    for label in ("short","long"):
        k=t.k
        z=dict(id=t.key,window=label,status="no_send",behavior=False)
        if k is not None:
            goal=a.deadline(k,label=="long")
            end=min(row["n"],goal*100)
            seq=slice(k,end//100)
            stop=a.stopping(t.key,t.x,t.y,t.pos,k/20,end,tables["breaks"],label)
            if not stop:
                z["status"]="truncated"
                tables["windows"].append(z)
                continue
            c=stop["confirm_s"]
            if c is None:
                stop["hold_breaks"]=None
            else:
                j=round(c/a.DT)
                s=t.pos[j:end+1]
                delta=t.x[j-1:end,11:15]
                peak=abs(delta).max(0)
                stop.update(confirmed_net_mm=(s[-1]-s[0])*1000,confirmed_advance_mm=(s.max()-s[0])*1000,
                       confirmed_recoil_mm=(np.maximum.accumulate(s)-s).max()*1000,
                       min_speed_margin=.20-max(peak),
                       **{w+"_peak":v for w,v in zip(("FL","FR","RL","RR"),peak)})
            z.update(stop,send_s=k/20,decision_lo=k-1,decision_hi=seq.stop-2,packet_hi=seq.stop-1,
                     complete=end==goal*100,expected_end=goal/20,end_s=end*a.DT,
                     actor_packets=queue[seq].sum(),blocked=blocked[seq].sum(),
                     sent=t.d.applied.values[seq].sum(),pending_outside=bool(req[seq.stop-1]),
                     required=goal-k,zero_chain=bool(t.d.applied.values[seq].all()),
                     rear_strip=bool((t.z[:end,2:,1]>.01).any()),before_rear=row["timely"])
            for j,w in enumerate(("RL","RR")):
                up=t.z[k*100:end,j+2,0]>.01
                central=t.z[k*100:end,j+2,1]>.01
                z.update({w+"_up":up.mean(),w+"_patch_ms":.5*central.sum(),w+"_mixed_ms":.5*(central&up).sum()})
            errors=[]
            def issue(test,cause,time):
                if test and time is not None and time<=end*a.DT+1.e-10:
                    errors.append((time,cause))
            issue(not row["timely"],"untimely",row["first_request_s"])
            issue(not row["rear_upstream"],"rear_support_at_send",k/20)
            issue(not z["zero_chain"],"redrive",row.get("first_redrive_s"))
            issue(stop["hold_exit_s"] is not None,"lost_hold",stop["hold_exit_s"])
            issue(z["dmin_mm"]<=0,"rear_crossed",t.rear)
            issue(z["rear_strip"],"rear_strip_support",row["rear_support_s"])
            issue(row["route_lost"],"route_lost",row["end_s"])
            issue(z["complete"] and not z["strict_hold"],"stop_or_duration",end*a.DT)
            z["behavior"]=bool(not errors and z["complete"] and row["received_s"] is not None and
                               z["zero_chain"] and z["strict_hold"] and not z["rear_strip"] and z["dmin_mm"]>0)
            z["status"]="pass" if z["behavior"] else "failed" if errors or z["complete"] else "truncated"
            if errors:
                z["failure_s"],z["failure"]=min(errors)
        else:
            z.update(failure_s=t.rear,failure="no_protection")
        row[label]=z["status"]
        row[label+"_cause"]=z.get("failure")
        row[label+"_failure_s"]=z.get("failure_s")
        tables["windows"].append(z)


def check_implementation(folder,tables):
    import json
    from cobra_flex.settled_plan import timing
    cfg=read(folder/"runtime.json")
    initial=read(folder/"initial.json")
    pose=read(folder/"reset_pose.json")
    settle=np.load(folder/"settling.npy",mmap_mode="r")
    assert len(settle)==2000
    timings=read(folder/"timings.json")
    routes=[Route(**r) for r in read(folder/"registered.json")]
    df=pd.read_csv(folder/"polls.csv",float_precision="round_trip")
    zero=read(stage(root,"points")/"reset_pose.json")
    for i,r in enumerate(routes):
        offset=CHANGES[r.case][2]
        before,actual=np.array(pose["before"][i]),np.array(pose["actual"][i])
        m=MEDIA.index(r.material)
        np.testing.assert_allclose(before,zero["before"][m],rtol=0,atol=1e-8)
        np.testing.assert_array_equal(pose["joints"][i],zero["joints"][m])
        delta=actual[:3]-zero["actual"][m][:3]
        np.testing.assert_allclose(delta,a.TANGENT*offset,atol=2e-7,rtol=0)
        np.testing.assert_allclose(actual[3:],zero["actual"][m][3:],atol=2e-7,rtol=0)
        assert not offset or i in pose["explicit"]
        q=df[df.slot==i]
        tm=timing(cfg["timing"],r.case)
        assert timings[i]==tm
        seq=np.arange(len(q))
        np.testing.assert_array_equal(q.sequence,seq)
        poll=tm["phase_offset_s"]+(seq+1)*tm["slot_s"]
        sample=np.floor(poll/a.DT+1e-8)*a.DT
        rx=poll+tm["receive_latency_s"]
        for arr,values in ((q.scheduled_poll_s,poll),(q.sample_time_s,sample),(q.receive_time_s,rx),
                           (q.decision_tick,np.ceil(rx/.05-1.e-9))):
            np.testing.assert_allclose(arr,values,atol=1.e-10,rtol=0)
        np.testing.assert_array_equal(q.wheel,np.array(tm["wire_order"])[seq%4])
        assert not q.iq_valid.any() and (sample<=poll+1e-10).all()
        picked=q[(q.sequence<8)|((poll>=5.5)&(poll<=7.6))]
        tables["polls"].extend(picked[["vehicle","slot","sequence","wheel","scheduled_poll_s",
            "sample_time_s","receive_time_s","decision_tick","encoder_speed_rad_s"]].to_dict("records"))
        tables["initial"].append(dict(id=r.key,folder=str(folder),slot=i,polls=len(q),explicit=i in pose["explicit"],
            along=delta@a.TANGENT,phase_ms=tm["phase_offset_s"]*1000,rx_ms=tm["receive_latency_s"]*1000,
            initial=initial["origin"][i],**{label+c:float(v) for label,xyz in (("before_",before),("after_",actual),
                ("firstCOM_",settle[0,i]),("originCOM_",settle[-1,i])) for c,v in zip("xyz",xyz)}))


def contrasts(t,r,nominal,b,pure,row,tables):
    # Each difference has its own physical stream and time anchor.
    centers={}
    d=t.d
    if nominal is not None:
        n=min(len(d),len(nominal.d))
        change=np.flatnonzero((d.request.to_numpy()[:n]!=nominal.d.request.to_numpy()[:n]))
        changed=np.any(receiver_history(t)[:n,-1]!=receiver_history(nominal)[:n,-1],axis=1)
        row["first_frame_change_s"]=a.onset(changed)
        row["different_frames_vs_R0"]=changed.sum()
        row["compared_frames"]=n
        if len(change):
            first=change[0]
            row["first_request_difference_s"]=first/20
            centers["first_decision_vs_R0"]=first/20
            x0,u0=old.inputs(nominal)
            x1,u1=old.inputs(t)
            net=load(r.network,source,stage(root,"fit"))
            h0,h1=(net.inputs(f[first:first+1],u[first:first+1]).numpy()[0] for f,u in ((x0,u0),(x1,u1)))
            depth=(first+1)*100
            tables["matched_prefix"].append(dict(id=t.key,reference=nominal.key,decision=first,time=first/20,
                p0=nominal.d.prob[first],p1=d.prob[first],through_step=depth,
                physical_equal=np.array_equal(t.x[:depth],nominal.x[:depth]),
                yaw_equal=np.array_equal(t.y[:depth],nominal.y[:depth]),tiles_equal=np.array_equal(t.z[:depth],nominal.z[:depth]),
                commands_equal=np.array_equal(old.packet_trace(t)[:first+1],old.packet_trace(nominal)[:first+1]),
                imu_equal=np.array_equal(x0[first,:,:2],x1[first,:,:2]),u_equal=np.array_equal(u0[first],u1[first]),
                sensor_cols_changed=(h0[:135]!=h1[:135]).sum(),command_cols_changed=(h0[135:]!=h1[135:]).sum(),
                changed_encoder_frames=(x0[first,:,2:22:5]!=x1[first,:,2:22:5]).any(1).sum(),
                current_speeds_equal=np.array_equal(x0[first,-1,2:22:5],x1[first,-1,2:22:5])))
            for j in range(175):
                tables["feature_changes"].append(dict(id=t.key,reference=nominal.key,decision=first,
                   col=j,feature0=h0[j],feature1=h1[j],difference=h1[j]-h0[j]))
        if nominal.k is not None and t.k is not None:
            row["timing_change_ticks"]=t.k-nominal.k
    if row.get("first_redrive_s") is not None:
        centers["first_redrive"]=row["first_redrive_s"]
    if row.get("first_block_s") is not None:
        centers["first_denial"]=row["first_block_s"]
    if row.get("hold_exit_s") is not None:
        centers["lost_hold"]=row["hold_exit_s"]
    if t.k and r.material!="O070":
        centers["normal_request"]=(t.k-1)/20
    if row.get("long_failure_s") is not None:
        centers["long_window"]=row["long_failure_s"]
    if t.rear is not None and r.material=="O070" and r.network!="B1":
        centers["rear_crossing"]=t.rear
    for label,center in centers.items():
        for other in (t,nominal,pure,b):
            if other is None:
                continue
            for j in range(max(0,int(np.ceil((center-.5)*20-1e-8))),min(len(other.d),int((center+.5)*20+1.0000001))):
                record=other.d.iloc[j]
                end=(j+1)*100-1
                tables["context"].append(dict(subject=t.key,event=label,center_s=center,vehicle=other.key,tick=j,
                   offset_s=j/20-center,clearance_mm=1000*(.30-float(other.x[end,5:7].max())),
                   max_motor_speed=abs(other.x[end,11:15]).max(),com_velocity=other.x[end,7:10]@a.TANGENT,
                   **{field:record[field] for field in other.d if field in ("prob","request","applied","nav","velocity",
                     "imu_ax","imu_yaw","queued","t","M1","M2","M3","M4") or field.endswith(
                     ("_fresh","_age_s","_encoder_rad_s","_feedback_valid","_receive_time_s","_sample_time_s"))}))


def session_meta(folder):
    acks=folder/"ack.json"
    return dict(events=read(folder/"reports.json") if (folder/"reports.json").exists() else {},
                ack=read(acks) if acks.exists() else None,
                permissions=pd.read_csv(folder/"permissions.csv").groupby("vehicle") if acks.exists() else None)


def routes_and_traces(which):
    if which=="baseline":
        for m in MEDIA:
            yield Route("R0",m,"B1"),baseline(m)
    elif which in ("play","counter"):
        for x in old.registry(prev,which):
            yield (Route("R0",x.material,x.network[3:]+"-200",
                   "Z" if x.latch else "pulse" if which=="counter" else "pure"),Trace(stage(prev,which),x.key))
    else:
        for r in registry(root,which):
            yield r,Trace(stage(root,which),r.key)


def compare_baseline(t,ref,tables,r):
    n=min(len(t.x),len(ref.x))
    match=True
    for key in ("x","y","z","settle","origin"):
        lhs,rhs=np.asarray(getattr(t,key)),np.asarray(getattr(ref,key))
        delta=float(np.max(abs(lhs[:n]-rhs[:n]))) if lhs.ndim else float(abs(lhs-rhs))
        match &= delta==0 and lhs.shape==rhs.shape
        tables["baseline_checks"].append(dict(id=t.key,path=str(t.path),field=key,old=ref.key,identical=
            delta==0 and lhs.shape==rhs.shape,max_diff=delta,common_steps=n))
    for col in ("error","goal","nav","imu_ax","imu_yaw","M1","M2","M3","M4"):
        l,h=t.d[col].to_numpy(),ref.d[col].to_numpy()
        delta=abs(l[:n//100]-h[:n//100]).max()
        match &= delta<1.e-9 and l.shape==h.shape
        tables["baseline_checks"].append(dict(id=t.key,path=str(t.path),field=col,old=ref.key,
            identical=delta==0 and l.shape==h.shape,max_diff=delta,common_steps=n))
    return bool(match)


def audit():
    from collections import defaultdict
    torch.set_num_threads(1)
    tables=defaultdict(list)
    references()
    original={m:baseline(m) for m in MEDIA}
    bases={};actual={}; nominal={}; summaries=[]; equivalents=[]
    for which in ("baseline","play","counter","nominal","stress","points"):
        print("Auditing",which,flush=True)
        meta=None
        for r,t in routes_and_traces(which):
            if meta is None:
                meta=session_meta(t.path)
                if (t.path/"polls.csv").exists():
                    check_implementation(t.path,tables)
                saved=t.path/"history.npz"
                cache=np.load(saved)["packets"] if saved.exists() else None
            road=r.material
            pair=r.case,road
            meta["original"]=original[road]
            base=r.network=="B1"
            if base and which!="points":
                bases[pair]=t
            b=t if base else bases[pair]
            name=r.network,road
            observation=nominal.get(name) if r.case!="R0" else None
            common=(r.case,*name)
            pure=actual.get(common) if r.mode in ("task","Z") else None
            row=condition(t,r,b,pure,cache,tables,meta)
            if base and which!="baseline":
                row["original_equal"]=compare_baseline(t,original[road],tables,r)
                if r.case in ("R1","R2"):
                    assert row["original_equal"]
                    variation(t,r,receiver_history(t),None,tables,row)
            if r.mode=="pure":
                actual[common]=t
                if r.case=="R0" and which!="points":
                    nominal[name]=t
            if not base:
                contrasts(t,r,observation,b,pure,row,tables)
            row.update(stage=which,baseline=b.key,evidence="diagnostic" if which=="points" else
               "previous" if which in ("baseline","play","counter") else "physical")
            summaries.append(row)
            if r.mode=="task" and r.material=="O070" and t.k and row["timely"]:
                equivalents.append(dict(case=r.case,network=r.network,id=t.key,kind="same-send Z",
                   path=str(t.path),slot=t.i,through=len(t.d),send=t.k/20,
                   command_equal=True,physical_consequence=row["long"],basis="independent accumulated request, all ticks"))
            print(which,t.key,len(t.d),row.get("long"),flush=True)
        if which=="stress":
            actual={};bases={}
    # The nominal task controller ran on verified existing trajectories. No new independent observations.
    for st in ("primary","select"):
        for f in ("task","authority","ack"):
            tables[f].extend(pd.read_csv(stage(root,st)/(f+".csv")).to_dict("records"))
        for rec in finished(root,st)["summary"]:
            assert rec["equal"]
            orig=next(x for x in summaries if x["id"]==rec["reference"])
            row={**orig,"id":rec["id"],"mode":"task","evidence":"packet-equal replay",
                 "method":rec["id"].split("-",1)[1],"revoked_s":rec["revoked"],"blocked":rec["blocked"],
                 "first_block_s":rec["denied_at"],"stage":st}
            summaries.append(row)
            for w in list(tables["windows"]):
                if w["id"]==orig["id"]:
                    t=pd.read_csv(stage(root,st)/"authority.csv")
                    q=t[(t.vehicle==rec["id"]) & (t.tick>=round(w["send_s"]*20)) & (t.tick<=w["packet_hi"])]
                    assert q.applied_by_actor.sum()+q.blocked.sum()==w["sent"]
                    tables["windows"].append({**w,"id":rec["id"],"blocked":q.blocked.sum(),
                                              "actor_packets":q.applied_by_actor.sum()})
    df=pd.DataFrame(summaries)
    assert df.id.is_unique
    base_rows=df[(df.network=="B1")&(df.stage!="points")].set_index(["case","medium"])
    results=[]
    for v in summaries:
        b=base_rows.loc[(v["case"],v["medium"])]
        dry=base_rows.loc[(v["case"],"D")]
        own=df[(df.case==v["case"]) & (df.medium=="D") & (df.network==v["network"]) &
               (df["mode"]==("pure" if v["mode"]=="Z" else v["mode"])) & (df.stage==v["stage"])]
        parent=base_rows.loc[("R0",v["medium"])]
        assert len(own)==1,(v["id"],len(own))
        dry_ok=bool(own.iloc[0].dry_ok)
        base_ok=bool(b.contact_ok and not b.route_lost and dry.dry_ok)
        row=dict(**v,own_dry_ok=dry_ok,base_contact=b.contact_ok,base_dry_ok=bool(dry.dry_ok),
            base_qualified=base_ok,base_exit=b.exit_s,base_fail_s=b.fail_confirm_s,
            baseline_changed=bool(parent.all_exited!=b.all_exited or (parent.failure_count>0)!=(b.failure_count>0)),
            qualified=bool(dry_ok and v["contact_ok"] and not v["route_lost"]),
            paired=bool(base_ok and dry_ok and v["contact_ok"] and not v["route_lost"]))
        if v["medium"]!="O070":
            row["normal_pass"]=bool(v["all_exited"] and not v["requests"] and
                v["zero_ticks"]==int(v["mode"]=="pulse") and pd.isna(v["revoked_s"])
                and v["near_count"]<=b.near_count and not v["route_lost"])
            if v["mode"]=="pulse":
                row["pulse_eligible"]=v["first_request_s"] is None or v["first_request_s"]>3.05+1e-9
            if v["requests"]:
                row.update(first_failure_s=v["first_request_s"],cause="normal_false_request")
            elif not row["normal_pass"]:
                row.update(first_failure_s=v["end_s"],cause="passage_failed")
        else:
            row.update(first_failure_s=v.get("long_failure_s"),cause=v.get("long_cause"))
        results.append(row)
    df=pd.DataFrame(results)
    csv(df,"conditions")
    def summary(name,view,fields):
        csv(view[fields.split()],name)
    summary("roles",df,"id trace case network mode medium stage evidence path slot baseline controls n end_s "
       "normal_pass short long first_failure_s cause first_contact_failure_s fail_cause contact_ok base_contact "
       "own_dry_ok base_dry_ok qualified paired")
    summary("perturbations",df[df["mode"].isin(["pure","task"]) & (df.network!="B1")],
       "id case network mode medium wait_over requests request_events first_request_s received_s revoked_s "
       "send_s slower_s timing_change_ticks base_front_s base_rear_s base_lead_s rear_center_s first_packets "
       "first_redrive_s blocked first_block_s full_dmin_mm exit_s short long normal_pass first_failure_s cause "
       "first_frame_change_s changed_frames changed_speed_frames first_request_difference_s "
       "base_exit base_fail_s baseline_changed contact_ok base_contact paired")
    summary("pulse",df[df["mode"]=="pulse"],"id network medium requests request_events first_request_s "
       "zero_ticks first_positive_after_pulse peak_p peak_s near_count exit_s pulse_eligible contact_ok paired")
    summary("b1",df[df.network=="B1"],"id path stage medium case original_equal first_center_s "
       "rear_center_s fail_confirm_s sustained_s exit_s end_s baseline_changed "
       "contact_ok dry_ok route_lost changed_frames changed_speed_frames")
    csv(equivalents,"stress_Z")
    for name,rows in tables.items():
        if rows:
            csv(rows,name)
    score=pd.DataFrame(tables["reconstruction"])
    worst=score.loc[score.peak_error.idxmax()]
    seal(traces=len(score),ticks=int(score.ticks.sum()),id=worst.id,tick=int(worst.peak_tick),
         peak_error=float(worst.peak_error),qualified_pairs=int(df.paired.sum()),old=3+12,
         evidence=sorted(df.evidence.unique()),independent=0)


def evidence():
    from collections import defaultdict
    from cobra_flex.settled_review import synthetic_checks
    from diagnose_cobra_settled import inspect
    from diagnose_cobra_coherent import contact
    tables=defaultdict(list)
    prior=pd.read_csv(BAG/"physics/contacts.csv")
    for v in prior.drop_duplicates(["source","id"]).itertuples():
        t=Trace(Path(v.source),v.id)
        contact(t,tables["historical"],tables["historical_gaps"])
    current=pd.DataFrame(tables["historical"])
    assert len(current)==116 and current.n.sum()==7841200 and current.threshold_disagreements.sum()==0
    for col in ("n","load_frac","first_axis_fail","max_gap_ms","fraction_fail","first_gap_fail"):
        np.testing.assert_allclose(current[col],prior[col],equal_nan=True)
    result=inspect(stage(root,"points"),[t for r,t in routes_and_traces("points")],tables)
    windows=pd.read_csv(stage(root,"audit")/"windows.csv")
    for t in [Trace(stage(prev,"play"),"O070-R5-H-Z"),hu("O070","-Z"),old.prior.long_ref(138)]:
        k=int(t.k)
        limit=(k+600)*100
        assert len(t.x)>=limit and t.d.applied.iloc[k:k+600].all()
        res=a.stopping(t.key,t.x,t.y,t.pos,k/20,limit,[],"long")
        assert res["hold_breaks"]=={136:8,137:0,138:1}[k]
        i=round(res["confirm_s"]/a.DT)-1
        tables["neighbors"].append(dict(id=t.key,folder=str(t.path),slot=t.i,send=k/20,**res,
                       FL_peak=abs(t.x[i:limit,11]).max(),FL_margin=.20-abs(t.x[i:limit,11]).max()))
        if k!=137:
            continue
        for label,step in (("confirmation",i+1),("end",limit)):
            s=t.x[step-1,3:7].astype(float)
            z=t.z[step-1]
            tables["exit_geometry"].append(dict(id=t.key,event=label,step=step,time=step*a.DT,
                com_s=t.pos[step],post_net_mm=(t.pos[step]-t.pos[i+1])*1000,
                rear_reserve_mm=(.30-max(s[2:]))*1000,front_retreat_mm=(max(s[:2])-.30)*1000,
                **dict(zip(("FL","FR","RL","RR"),s)),fronts_on_strip=int((z[:2,1]>.01).sum()),
                upstream_all=bool((z[:,0]>.01).all()),rear_up=bool((z[2:,0]>.01).all()),
                strip_N=float(z[:,1].sum()),actual_packet="zero",negative_sent=False))
        np.testing.assert_allclose(
            windows.loc[(windows.id=="O070-R0_HU-200_task")&(windows.window=="long"),"drift_mm"],res["drift_mm"])
    tables["synthetic"]=synthetic_checks()
    for table,data in tables.items():
        if len(data):
            csv(data,table)
    seal(**result,historical=len(current),wheel_samples=int(current.n.sum()),checks=len(tables["synthetic"]))


def figures():
    from plot_cobra_settled import plot
    plot(root,out)


if __name__ == "__main__":
    setup(Path(sys.argv[1]),Path(sys.argv[3]))
    globals()[sys.argv[2]]()
