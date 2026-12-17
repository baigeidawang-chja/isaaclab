"""R5 qualification, fitting and independent audit. Originals are read-only."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from run_cobra_coherent import BAG, MODULE, stage, finished, read, write, digest, registry
from cobra_flex.coherent_plan import PAIR, MEDIA
from cobra_flex.first_policy import load_model, features
from cobra_flex.protocol import WHEELS, WIRE_FIELDS, RAD_S_PER_UNIT
from analyze_cobra_first import Trace, contact_gate, failures, span_details
from analyze_cobra_timing import baseline, grid, receiver_history
import analyze_cobra_sequence as prior
import analyze_cobra_dense as dense
import analyze_cobra_risk as a

SEQ="R4-Seq"
LONG="R4-Long"


def setup(folder,destination):
    global root,out,r4,first
    root,out=folder,destination
    r4=Path(read(root/"preregistration.json")["old"])
    prior.root,prior.out,prior.r3=r4,out,Path(read(r4/"preregistration.json")["old"])
    dense.configure(prior.r3,out)
    first=stage(dense.r2,"learn")


def csv(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False,na_rep="NA")


def seal(**data):
    write(out/"done.json",dict(ok=True,**data))


def packet_trace(t):
    f=pd.read_csv(t.path/(t.key+".csv"),float_precision="round_trip")
    u=f[[w+"_sent" for w in WHEELS]].to_numpy()
    from cobra_flex.coherent_policy import validate_packets
    validate_packets(u,f[["M1","M2","M3","M4"]].to_numpy())
    return u


def original(model,m="O070",z=False):
    return Trace(stage(r4,"main" if model==SEQ else "longplay"),m+"-"+model+("-Z" if z else ""))


def history():
    idx=read(BAG/"index.json")
    assert idx["state"]==digest(r4/"state.json")
    assert read(r4/"preregistration.json")["usd_sha256"]==read(root/"preregistration.json")["usd_sha256"]
    for k,h in read(BAG/"manifest.json").items():
        assert digest(BAG/k)==h,k
    files=read(stage(r4,"history")/"input_index.json")
    for s,record in idx["stages"].items():
        path=stage(r4,s)
        assert digest(path/"hashes.json")==record["sha256"]
        files.update({str(path/k):h for k,h in read(path/"hashes.json").items()})
    for file,h in files.items():
        assert digest(Path(file))==h,file
    assert digest(first/"FirstR2.pt")==finished(r4,"history")["first"]
    for model,s in ((SEQ,"seq"),(LONG,"longfit")):
        assert digest(stage(r4,s)/(model+".pt"))==finished(r4,s)["weights"]
    write(out/"input_index.json",files)
    sources={}
    for rel in ("history/paths","history/breaks","seq/shares","longfit/shares",
                *("audit/"+k for k in "decisions conditions windows breaks b1 reports split methods reference_segments fork_windows hold_detail".split())):
        data=pd.read_csv(BAG/(rel+".csv"))
        sources[rel]=dict(rows=len(data),columns=list(data))
    write(out/"legacy.json",sources)
    b=baseline()
    np.testing.assert_allclose([b.front,b.rear],[5.6615,7.2195])
    rows=[];blocks=[];joint=[];reg=[]
    for s in ("main","longplay"):
        for r in prior.registry(r4,s):
            net=prior.actor(r.network)
            t,base,v,extra=dense.check_actor(stage(r4,s),r,net)
            reg.append(dict(id=t.key,slot=t.i,n=v["n"],error=v["prob_error"],packets=dense.h(packet_trace(t)),
                            requests=v["requests"],send=v["send_s"],exit=v["exit_s"],contact=v["contact_ok"]))
            if s=="longplay":
                assert t.k==61 and v["first_request_s"]==3.
            elif r.material!="O070":
                assert not v["requests"] and not v["zero_ticks"]
                np.testing.assert_allclose(v["exit_s"],17.2955 if r.material=="D" else 21.001)
            else:
                np.testing.assert_allclose([v["short_confirm_s"],v["short_dmin_mm"],v["slower_s"],
                    v["first_request_s"],v["send_s"],v["hold_exit_s"] if v["hold_exit_s"] else 0],
                    [9.024,68.631,6.4505,6.40,6.45,0],atol=.00051)
                assert v["report_before_entry"] and extra["reports"][0]["monotonic_s"]==6.4
                if not r.latch:
                    np.testing.assert_allclose([v["rear_center_s"],v["positive_s"],v["release_decision_s"]],
                                               [13.805,13.30,13.25])
    csv(reg,"prior_replay")
    t,z=original(SEQ),original(SEQ,z=True)
    t.prefix(z,266)
    old=prior.actor(SEQ)
    probs=[old.prob(receiver_history(u))[267] for u in (t,z)]
    np.testing.assert_allclose(probs,[.000195,.940019],atol=1.e-6)
    np.testing.assert_allclose([t.diff(z)["physical"],t.d.velocity[266],a.clearance(t.x[26599:26600]).min()],
                               [13.3005,.30,86.650],atol=.00055)
    miss=old.prob(receiver_history(z)[128:728])<=.5
    gaps=a.runs(miss)
    assert (miss.sum(),len(gaps),sum(j-i==1 for i,j in gaps))==(75,63,55)
    late=prior.actor(LONG).prob(receiver_history(prior.long_ref(137)))
    assert (late[136:736]>.5).all() and (late[60:136]>.5).sum()==6
    table=pd.read_csv(BAG/"history/paths.csv")
    for s in range(115,145):
        short=grid(s)
        short.prefix(b,s)
        tested=table[(table.horizon==600)&(table.send==s)].iloc[0]
        have=tested.status=="complete"
        tr=prior.long_ref(s) if have else short
        tr.prefix(short,s+120)
        tr.prefix(b,s)
        assert tr.k==s and not tr.d.edge.any()
        u=packet_trace(tr)
        np.testing.assert_array_equal(receiver_history(tr)[:s+1],receiver_history(b)[:s+1])
        np.testing.assert_array_equal(u[:s],packet_trace(b)[:s])
        assert not u[s:].any() and tr.d.applied[s:].all()
        diff=tr.diff(b)
        timely=tr.front<=(s-1)/20 and all(x is not None and x<(tr.rear or np.inf)
                for x in (s/20,diff["torque"],diff["response"]))
        results=[]
        for H in (120,600):
            n=100*(s+H)
            if len(tr.x)<n:
                rows.append(dict(send=s,H=H,status="not measured"))
                continue
            assert n<=100*len(tr.d)
            st=a.stopping(tr.key,tr.x[:n],tr.y[:n],tr.pos[:n+1],s/20,n,blocks,str(H))
            if st["confirm_s"] is None:
                st["hold_breaks"]=None
            safe=bool(st["dmin_mm"]>0 and not (tr.z[:n,2:,1]>.01).any())
            up=tr.z[s*100,2:,0]
            approved=bool(timely and safe and (up>.01).all() and st["strict_hold"])
            historical=table[(table.horizon==H)&(table.send==s)].iloc[0]
            assert bool(historical.pass_behavior)==approved
            results.append(approved)
            rows.append(dict(send=s,H=H,status="measured",trace=tr.key,folder=str(tr.path),slot=tr.i,
                        n=n,timely=timely,safe=safe,up_rl_N=up[0],up_rr_N=up[1],behavior=approved,isolated=s==115,
                        prefix=True,contact=contact_gate(tr.x[:n]),paired=False,**diff,**st))
        if have and all(results) and s!=115:
            joint.append(s)
    assert not contact_gate(b.x)
    short_df=pd.DataFrame(rows).query("H==120")
    assert len(short_df)==30 and (short_df.safe&short_df.confirm_s.notna()).sum()==28
    csv(rows,"paths")
    csv(blocks,"breaks")
    first_break=[v for v in blocks if v["id"]=="O070-L129" and v["window"]=="600"]
    assert len(first_break)==31 and sum(v["wheel_ids"]=="front_left" for v in first_break)==18
    np.testing.assert_allclose([first_break[0]["first_s"],sum(v["duration_s"] for v in first_break)],[12.5895,.0535])
    seal(files=len(files),first=digest(first/"FirstR2.pt"),joint=joint,old_probabilities=probs,
         misses=75,segments=63,singletons=55,transfers_excluded=[115],input_code=digest(MODULE/"first_policy.py"))


def inputs(t):
    from cobra_flex.coherent_policy import shifted
    return receiver_history(t),shifted(packet_trace(t))


def training_set():
    from cobra_flex.coherent_policy import segments
    samples=[];index=[]
    def portion(t,obs,s,j,lo,hi,positive):
        f,u=obs
        assert len(f)==len(u)==len(t.d) and hi<=len(f) and (t.d.ref[lo:hi]>0).all()
        samples.append((f[lo:hi],u[lo:hi]))
        index.append(dict(key=t.key,slot=t.i,folder=str(t.path),send=s,segment=j,first=lo,last=hi-1,n=hi-lo,
                     positive=positive,F=dense.h(f[lo:hi]),U=dense.h(u[lo:hi])))
    for m in MEDIA[:2]:
        b=baseline(m)
        assert np.flatnonzero(b.d.ref)[0]==60 and len(b.d)==600
        portion(b,inputs(b),0,m,60,len(b.d),False)
    b=baseline()
    shared=inputs(b)
    for s in finished(root,"history")["joint"]:
        t=prior.long_ref(s)
        assert s!=115 and len(t.d)==s+600 and t.k==s
        real=inputs(t)
        for left,right in zip(shared,real):
            np.testing.assert_array_equal(left[:s+1],right[:s+1])
        for j,(lo,hi,yes) in zip(("approach","first","short","extra"),segments(s)):
            portion(b if lo<s else t,shared if lo<s else real,s,j,lo,hi,yes)
    csv(index,"sources")
    return index,np.concatenate([s[0] for s in samples]),np.concatenate([s[1] for s in samples])


def fit():
    from cobra_flex.coherent_policy import Coherent,costs,combine
    info=finished(root,"history")
    assert digest(first/"FirstR2.pt")==info["first"]
    index,f,u=training_set()
    np.savez_compressed(out/"training.npz",sensor=f,packets=u)
    base=load_model(first,"FirstR2")
    p0=base.prob(f)
    snapshots={};logs=[];segments=[]
    for name in PAIR:
        torch.manual_seed(42)
        net=Coherent(name==PAIR[1],base)
        x=net.inputs(f,u)
        init=net.prob(f,u)
        error=np.abs(init-p0).max()
        assert error<=1.e-12 and np.array_equal(init>.5,p0>.5)
        initial=torch.nn.utils.parameters_to_vector(net.parameters()).detach().clone()
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
        for epoch in range(201):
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
                    loss=value.item(),peak_nll=c.max().item(),max_error=(p-int(pos)).abs().max().item(),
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
            if epoch<200:
                opt.step()
        torch.save(dict(name=name,epoch=epoch,actor=net.state_dict(),optimizer=opt.state_dict()),out/(name+".pt"))
        end=torch.nn.utils.parameters_to_vector(net.parameters()).detach()
        snapshots[name]=dict(initial=dense.h(initial),final=dense.h(end),error=error,change=(end-initial).norm().item(),
                            width=x.shape[1],weight=digest(out/(name+".pt")),u_norm=net.layers[0].weight[:,-40:].norm().item())
    assert len({x["initial"] for x in snapshots.values()})==1
    csv(logs,"loss")
    csv(segments,"segments")
    seal(models=snapshots,source=digest(out/"sources.csv"),samples=len(f))


def actor(name):
    from cobra_flex.coherent_policy import load
    f=stage(root,"fit")
    assert digest(f/(name+".pt"))==finished(root,"fit")["models"][name]["weight"]
    return load(f,name)


def lock():
    b=baseline()
    valid=[];rows=[]
    for name in PAIR:
        p=actor(name).prob(*inputs(b))
        j=next(iter(np.flatnonzero((p>.5)&(b.d.ref.values>0))),None)
        if j is not None and b.front<=j/20 and (j+1)/20<b.rear:
            valid.append(name)
        rows.append(dict(model=name,first=j,add_z=name in valid))
    seal(timely=valid,registry=rows)


def task():
    from cobra_flex.coherent_task import Mission
    from cobra_flex.patrol import command
    events=[];ticks=[];summary=[]
    net=prior.actor(SEQ)
    for m in MEDIA:
        vehicle=m+"-Seq-Task"
        policy=original(SEQ,m)
        t=original(SEQ,m,z=m=="O070")
        manager=Mission(vehicle,"patrol-original")
        # One causal induction step: only a matching packet licenses the next physical observation.
        obs=receiver_history(t)
        u=packet_trace(t)
        radius=t.rt["source"]["wheels"]["front_left"]["radius_m"]
        first_difference=None
        err=[]
        log=[]
        for k,x in enumerate(obs):
            p=net.prob(x[None])[0]
            info=manager.step(k,p,bool(t.d.ref[k]>0),t.d.nav[k],x[-1])
            target=float(command(np.array([info["final"]]),radius)[0])
            equal=np.array_equal(u[k],np.full(4,target))
            row=dict(**info,**dict.fromkeys(WHEELS,target),matches=equal,reference=t.key)
            log.append(row)
            if not equal:
                first_difference=k
                break
            err.append(abs(p-t.d.prob[k]))
            assert err[-1]<=1.e-9 and (p>.5)==bool(t.d.decision[k])
        ticks.extend(log)
        events.extend(manager.acks)
        if first_difference is not None:
            summary.append(dict(vehicle=vehicle,equivalent=False,difference=first_difference))
            continue
        blocked=[r["time"] for r in log if r["blocked"]]
        n=round(blocked[0]*20) if blocked else len(t.d)
        t.prefix(policy,n)
        np.testing.assert_array_equal(read(t.path/"reset_pose.json")["actual"][t.i],
                                      read(policy.path/"reset_pose.json")["actual"][policy.i])
        np.testing.assert_array_equal([r["pending"] for r in log[:n+1]],policy.d.queued.iloc[:n+1])
        np.testing.assert_array_equal([r["request"] for r in log[:n+1]],policy.d.request.iloc[:n+1])
        np.testing.assert_allclose([r["p"] for r in log[:n+1]],policy.d.prob.iloc[:n+1],rtol=0,atol=1.e-9)
        if blocked:
            assert manager.acks and policy.d.velocity[n]>0 and log[n]["proposal"]==policy.d.velocity[n]
        q=pd.read_csv(stage(r4,"audit")/"conditions.csv").set_index("id").loc[t.key]
        summary.append(dict(vehicle=vehicle,source=t.key,physical_reuse=True,slot=t.i,equivalent=True,
            verified_packets=len(u),prefix_ticks=n,actual_hash=dense.h(u),probability_error=max(err),
            first_received=manager.acks[0]["accepted_s"] if manager.acks else None,
            first_revoked=manager.from_tick/20 if manager.from_tick is not None else None,
            events=len(manager.acks),transitions=sum(r["transition"] for r in manager.acks),
            first_blocked=blocked[0] if blocked else None,blocked=len(blocked),seconds=.05*len(blocked),
            actor_zero=sum(r["applied_by_actor"] for r in log),first_blocked_speed=log[n]["proposal"] if blocked else None,
            unauthorized=sum(not r["allowed"] and r["final"]>0 for r in log),contact=q.contact_ok,paired=q.paired,
            min_mm=q.full_dmin_mm if m=="O070" else None,confirm=q.confirm_s,exit=q.exit_s,
            short=q.short_physical_pass,long=q.long_physical_pass))
    csv(summary,"coordination")
    csv(events,"acknowledgements")
    csv(ticks,"authority")
    seal(equivalent=all(v["equivalent"] for v in summary),ticks=len(ticks),max_error=max(
        v.get("probability_error",0) for v in summary))


def causal(tr,net,p,packets):
    from cobra_flex.first_policy import windows
    from cobra_flex.coherent_policy import shifted
    j=min(len(tr.d)-2,tr.k-1 if tr.k else 117)
    x=pd.read_csv(tr.path/(tr.key+".csv"),float_precision="round_trip",
                  dtype={"imu_ax":np.float32,"imu_yaw":np.float32})
    for col in ["t",*[c for c in x if c.endswith(("_sample_time_s","_receive_time_s"))]]:
        x[col]+=120
    for col in ("nav","ref","drive","goal","raw_nav","error","pos","dx","velocity","applied","decision","prob","request","queued"):
        x[col]=np.nan
    x.loc[j+1:,"imu_ax"]=17
    f=windows(a.reconstruct(x))
    u=packet_trace(tr)
    u[j:]=0.123
    edit=shifted(u)
    np.testing.assert_array_equal(edit[:j+1],packets[:j+1])
    np.testing.assert_array_equal(f[j],receiver_history(tr)[j])
    ids=[0,len(f)-1,j,60]
    own=net.prob(f[j:j+1],edit[j:j+1])[0]
    batch=net.prob(f[ids],edit[ids])[2]
    assert max(abs(own-p[j]),abs(batch-p[j]))<=1.e-9 and not tr.d.queued[:61].any()
    return dict(id=tr.key,tick=j,original=p[j],single=own,other_slots=batch,no_future=True,empty_start=True)


def check_actor(folder,r,net):
    from verify_cobra_night import evaluate_one
    from analyze_cobra_night import features as offline_features
    from cobra_flex.night import median_alert
    t=Trace(folder,r.key)
    b=baseline(r.material)
    k=t.k
    d=t.d
    t.prefix(b,k if k is not None else min(len(d),len(b.d)))
    assert t.rt["full_config_equal"] and t.rt["source_USD_equal"]
    for key in ("timing","clock","geometry","joint_ids","body_ids","actuator","iq_valid"):
        assert t.rt[key]==b.rt[key]
    def mats(tr):
        top=tr.init["roots"][tr.i]+"/"
        return {w[len(top):]:v for w,v in tr.rt["materials_min"].items() if w.startswith(top)}
    assert len(mats(t))==7 and mats(t)==mats(b)
    manual=r.method.endswith("-Pulse")
    assert not d.applied.iloc[:61].any()
    np.testing.assert_array_equal(d.queued.astype(bool)|d.forced.astype(bool),d.applied)
    assert np.flatnonzero(d.forced).tolist()==([61] if manual else [])
    online,packets=inputs(t)
    np.testing.assert_array_equal(packets,np.load(folder/"history.npz")["packets"][:len(d),t.i])
    p=net.prob(online,packets)
    err=max(abs(p-d.prob))
    assert err<=1e-9,(t.key,err)
    np.testing.assert_array_equal(d.decision,p>.5)
    np.testing.assert_array_equal(d.request,(p>.5)&(d.ref>0))
    q=d.copy()
    if manual:
        # The diagnostic overrides the actual packet, not the network or receiver.
        np.testing.assert_array_equal(d.queued,np.r_[0,d.request.values[:-1]])
        q.loc[60,["request","decision","prob"]]=1

    f=offline_features(d)
    threshold=finished(dense.old.night,"history")["threshold"]
    q["score"]=f.axle
    q["r1"],q["rh"],q["m10"]=f.R1,f.RH,f.m10
    q["m10_alarm"]=[median_alert(z,threshold) for z in f.to_dict("records")]
    extra={c:[] for c in ("windows","breaks","samples","support","geometry","gaps","progress","near")}
    row,x,frames=evaluate_one(r.key,r.method,r.material,t.x,t.z,t.y,q,t.settle,t.init,t.i,t.rt,extra,r,threshold)
    np.testing.assert_array_equal(t.f,frames)
    row.update(manual=manual,events=0,prob_error=err,latch=r.latch,autonomous=not (manual or r.latch),
               wait_peak=max(p[:60]),wait_requests=d.request.iloc[:60].sum(),prefix_ok=True,
               **dense.old.timing(t,b))
    row["timely"]=bool(k and t.front is not None and t.front<=(k-1)/20 and all(
        u is not None and (t.rear is None or u<t.rear) for u in (k/20,row["slower_s"],row["ramp"],row["torque"])))
    if r.latch:
        same=Trace(folder,r.key[:-2])
        assert k and k==same.k and d.applied.iloc[k:].all()
        n=min(len(d),len(same.d))
        split=np.flatnonzero(d.applied.values[:n]!=same.d.applied.values[:n])
        j=split[0] if len(split) else n
        t.prefix(same,j)
        for field in ("queued","decision","request"):
            np.testing.assert_array_equal(d[field][:j],same.d[field][:j])
        np.testing.assert_allclose(d.prob[:j],same.d.prob[:j],rtol=0,atol=1.e-9)
        row["common_s"]=j/20
    ev=read(folder/"reports.json")[r.key]
    rising=np.flatnonzero(np.diff(np.r_[0,d.request])==1)
    assert len(ev)==len(rising)
    for ix,(event,j) in enumerate(zip(ev,rising)):
        assert event["sequence"]==ix+1 and event["stop_requested"] and event["replan_requested"]
        assert abs(event["monotonic_s"]-j/20)<1.e-9
        for name,col in (("valid",5),("fresh",6),("age_s",3)):
            np.testing.assert_allclose(event[name],online[j,-1,col:-1:5]*(.2 if col==3 else 1))
    row.update(events=len(ev),report_before_entry=bool(ev and (not t.rear or ev[0]["monotonic_s"]<t.rear)))
    extra["reports"]=[dict(id=r.key,source="shadow" if r.latch else "actor",**event) for event in ev]
    extra["causal"]=[causal(t,net,p,packets)]
    if not manual:
        span_details(t,row,extra)
    if pd.isna(row.get("confirm_s")):
        row["hold_breaks"]=None
    return t,b,row,extra




def evaluate(steps):
    from cobra_flex.dense_loss import prefix_zero
    refs=pd.read_csv(dense.old.previous.PACKAGE/"case_data/conditions.csv").set_index("id")
    rows=[]
    tables={}
    for s in steps:
        folder=stage(r4,s) if s!="play" else stage(root,s)
        routes=prior.registry(r4,s) if s!="play" else registry(root,s)
        for r in routes:
            if s=="play":
                t,b,row,extra=check_actor(folder,r,actor(r.network))
            else:
                t,b,row,extra=dense.check_actor(folder,r,prior.actor(r.network))
            parent=refs.loc[b.key]
            k=t.k
            n=row["n"]
            d=t.d
            row.update(source=s,base=b.key,base_contact=parent.contact_ok,base_qualified=parent.qualified,
                       **failures(t.x[:n]))
            assert row["contact_ok"]==contact_gate(t.x[:n])==("fail_wheel" not in row)
            for col in ("exit_s","deficit30_m","sustained_s","max_y"):
                if pd.notna(row[col]) and pd.notna(parent[col]):
                    row["delta_"+col]=row[col]-parent[col]
            if r.material!="O070":
                row["normal_pass"]=bool(row["all_exited"] and not row["requests"] and not row["zero_ticks"]
                    and row["near_count"]<=parent.near_count and not row["route_lost"])
            if k is not None:
                first,half=prefix_zero(d.applied,k)
                active=d.applied.values.astype(bool)
                before=np.arange(len(d))<(t.rear or np.inf)*20-1.e-8
                continued=next((i/20 for i,j in a.runs((d.velocity.values>0)&(np.arange(len(d))>k)) if j-i>=10),None)
                row.update(first_train=first,first_half=half,longest_train=max(j-i for i,j in a.runs(active)),
                    before_cross=int((active&before).sum()),after_cross=int((active&~before).sum()),
                    positive_half_s=continued,last_sample_s=a.vec(d,"sample_time_s")[k-1].max(),
                    last_rx_s=a.vec(d,"receive_time_s")[k-1].max(),queue_tick=k-1,packet_tick=k,
                    rear_upstream=bool((t.z[k*100,2:,0]>.01).all()))
                assert row["last_rx_s"]<=(k-1)/20+1.e-8
                if r.material=="O070":
                    for w in extra["windows"]:
                        limit=round(w["end_s"]/a.DT)
                        loads=t.z[k*100:limit,2:]
                        w["both_rears_up_fraction"]=(loads[:,:,0]>.01).all(1).mean()
                        for j,wheel in enumerate(("rl","rr")):
                            upstream=loads[:,j,0]>.01
                            patch=loads[:,j,1]>.01
                            w[wheel+"_up_fraction"]=upstream.mean()
                            w[wheel+"_mixed_ms"]=(upstream&patch).sum()*.5
                            w[wheel+"_on_strip_ms"]=patch.sum()*.5
                        w["interrupted_safe_stop"]=bool(w["complete"] and not w["continuous_zero"] and
                            w["strict_hold"] and w["dmin_mm"]>0 and not w["rear_strip_support"])
                        w["eligible_behavior"]=bool(row["rear_upstream"] and row["report_before_entry"]
                                and w["autonomous_pass"] and not r.latch)
                    if 115<=k<=144:
                        t.prefix(grid(k),min(k+first,k+120))
                    row["complete_protection"]=bool(not r.latch and row["timely"] and row["rear_upstream"] and
                        row["report_before_entry"] and row.get("short_autonomous_pass") and
                        row.get("long_autonomous_pass") and not row["route_lost"])
            for j,w in enumerate(("RL","RR")):
                z=t.z[:n,2+j]
                up=z[:,0]>.01
                strip=z[:,1]>.01
                extra.setdefault("rear",[]).append(dict(id=t.key,wheel=w,clearance_mm=a.clearance(t.x[:n])[j],
                    at_send_N=z[k*100,0] if k is not None else None,up_fraction=up.mean(),
                    first_strip=a.onset(strip,1,a.DT),mixed=a.onset(strip&up,1,a.DT),
                    mixed_ms=(strip&up).sum()*.5,no_support_ms=(~(z>.01).any(1)).sum()*.5))
            for i in range(len(d)):
                j=min((i+1)*100,n)-1
                extra.setdefault("decisions",[]).append(dict(id=t.key,tick=i,t=i/20,prob=d.prob[i],
                    request=d.request[i],queued=d.queued[i],applied=d.applied[i],nav=d.nav[i],wire=d.velocity[i],
                    endpoint=(j+1)*a.DT,margin=1000*(.30-max(t.x[j,5:7])),upstream=t.z[j,2:,0].sum(),
                    strip=t.z[j,2:,1].sum(),speed=t.x[j,7:10]@a.TANGENT))
            for field,values in extra.items():
                tables.setdefault(field,[]).extend(values)
            rows.append(row)
    df=pd.DataFrame(rows)
    dry={v.method:v.dry_ok for v in df.itertuples() if v.medium=="D"}
    df["qualified"]=[bool(v.contact_ok and not v.route_lost and dry[v.method.removesuffix("-Z")]) for v in df.itertuples()]
    df["paired"]=df.qualified&df.base_qualified
    csv(df,"conditions")
    for field,t in tables.items():
        if t:
            csv(t,field)
    return df


def missed(p,lo,hi):
    m=p[lo:hi]<=.5
    return int(m.sum()),max([j-i for i,j in a.runs(m)] or [0])


def reference():
    refs=[baseline(m) for m in MEDIA]+[original(SEQ,z=True),original(SEQ),prior.long_ref(137),prior.long_ref(115)]
    rows=[];decisions=[];dynamics=[];pulse=[]
    for name in PAIR:
        net=actor(name)
        for tr in refs:
            f,u=inputs(tr)
            p=net.prob(f,u)
            k=tr.k
            i=int(p[60:].argmax())+60
            row=dict(model=name,history=tr.key,slot=tr.i,peak=p[i],peak_tick=i,headroom=.5-p[i],
                first_request=a.onset((tr.d.ref.values>0)&(p>.5)),wait=int((p[:60]>.5).sum()),
                requests=int((p[60:]>.5).sum()),prefix=int((p[60:k-1]>.5).sum()) if k else None)
            if k is not None:
                row.update(first_p=p[k-1],first_correct=p[k-1]>.5,send=k/20,
                           outside_p=p[k+599],on_reference=tr.key!="O070-"+SEQ)
                for label,lo,hi in (("short",k,k+119),("extra",k+119,k+599),("all",k-1,k+599)):
                    row[label+"_miss"],row[label+"_run"]=missed(p,lo,hi)
            rows.append(row)
            for j,v in enumerate(p):
                decisions.append(dict(model=name,history=tr.key,tick=j,t=j/20,prob=v,
                     request=bool(v>.5 and tr.d.ref[j]>0),sent=tr.d.applied[j]))
        for m in MEDIA[:2]:
            tr=original(LONG,m)
            p=net.prob(*inputs(tr))
            for k in range(60,84):
                pulse.append(dict(model=name,medium=m,tick=k,t=k/20,prediction=p[k],
                    observed_zero=tr.d.applied[k],target=tr.d.front_left_sent[k],
                    would_request=p[k]>.5,prior_actor=tr.d.prob[k]))
    csv(rows,"reference")
    csv(decisions,"reference_ticks")
    csv(pulse,"historical_pulse")


def counter_audit():
    rows=[];events=[];ticks=[];inv=[]
    for r in registry(root,"counter"):
        net=actor(r.network)
        t,b,row,extra=check_actor(stage(root,"counter"),r,net)
        prior_pulse=original(LONG,r.material)
        real=Trace(stage(root,"play"),r.material+"-"+r.network)
        t.prefix(real,61)
        t.prefix(prior_pulse,62)
        f,u=inputs(t)
        old,old_u=inputs(prior_pulse)
        np.testing.assert_array_equal(f[:63],old[:63])
        np.testing.assert_array_equal(u[:63],old_u[:63])
        clean=not t.d.request.iloc[:61].any()
        active=np.flatnonzero(t.d.velocity.values[62:]>0)
        pos=(62+int(active[0]))/20 if len(active) else None
        rows.append(dict(model=r.network,medium=r.material,id=t.key,slot=t.i,comparison_valid=clean,
             common_real=True,common_old=True,requested_at60=bool(t.d.request[60]),requested_at61=bool(t.d.request[61]),
             after=int(t.d.request.iloc[61:].sum()),continued_zero=int(t.d.applied.iloc[62:].sum()),
             resumed=pos,interval=pos-3.05 if pos is not None else None,exit=row["exit_s"],near=row["near_count"],
             all_exited=row["all_exited"],contact=row["contact_ok"],samples=len(t.d),err=row["prob_error"]))
        events.extend(extra["reports"])
        inv.extend(extra["causal"])
        for i,d in t.d.iterrows():
            ticks.append(dict(id=t.key,tick=i,t=i/20,prob=d.prob,network=d.request,queued=d.queued,
                forced_packet=d.forced,applied=d.applied,actual=d.front_left_sent,previous=u[i,-1,0,0],
                velocity=d.velocity,nav=d.nav))
    csv(rows,"counter")
    csv(ticks,"counter_ticks")
    csv(inv,"counter_invariance")
    if events:
        csv(events,"counter_events")


def sensitivity():
    net=actor(PAIR[1])
    rows=[];detail=[]
    for folder,m,suffix in [("play",m,"") for m in MEDIA]+[("counter",m,"-Pulse") for m in MEDIA[:2]]:
        t=Trace(stage(root,folder),m+"-"+PAIR[1]+suffix)
        f,u=inputs(t)
        p=net.prob(f,u)
        no_u=net.prob(f,np.zeros_like(u))
        fixed=f.copy()
        fixed[:,:,:2]=0
        fixed[:,:,2:22:5]=0
        no_s=net.prob(fixed,u)
        phases=[("wait",0,60),("normal_start",60,81),("positive",60,len(f))]
        if suffix:
            phases.extend([("pulse_observed",62,84),("after_forcing",62,len(f))])
        if m=="O070" and t.k is not None:
            k=t.k
            phases.extend([("pre",60,k-1),("first",k-1,k),("prior_not_yet_received",k,k+1),
                           ("first_zero_visible",k+1,k+11),("short",k,k+119),("extra",k+119,k+599)])
            st=a.stopping(t.key,t.x,t.y,t.pos,k/20,len(t.x),[],"diagnostic")
            if st["confirm_s"]:
                start=int(np.ceil(st["confirm_s"]*20-1.e-8))
                end=int(np.ceil(st["hold_exit_s"]*20)) if st["hold_exit_s"] else len(p)
                phases.append(("confirmed_before_first_exit",start,end))
        for j in range(len(p)):
            detail.append(dict(id=t.key,t=j/20,p=p[j],no_u=no_u[j],no_dynamic=no_s[j]))
        for label,lo,hi in phases:
            hi=min(len(p),hi)
            if hi<=lo:
                continue
            for tag,y in (("U_off",no_u),("dynamic_off",no_s)):
                change=np.abs(y-p)[lo:hi]
                rows.append(dict(id=t.key,phase=label,ablation=tag,lo=lo,hi=hi,n=hi-lo,
                    flips=((p[lo:hi]>.5)!=(y[lo:hi]>.5)).sum(),max_abs=change.max(),mean_abs=change.mean(),
                    raw_requests=(p[lo:hi]>.5).sum(),masked_requests=(y[lo:hi]>.5).sum()))
    csv(rows,"sensitivity")
    csv(detail,"sensitivity_ticks")


def physics():
    from diagnose_cobra_coherent import run
    traces=[baseline(m) for m in MEDIA]
    traces.extend(prior.long_ref(k) for k in (115,128,129,130,133,137,138))
    traces.extend(original(method,m) for method in (SEQ,LONG) for m in MEDIA)
    traces.append(original(SEQ,z=True))
    traces.extend(Trace(stage(root,s),r.key) for s in ("play","counter") for r in registry(root,s))
    seal(**run(traces,out))


def audit():
    df=evaluate(["main","longplay","play"])
    prior.final_metrics(df)
    counter_audit()
    sensitivity()
    reference()
    write(out/"raw_index.json",{s:read(stage(root,s)/"hashes.json") for s in read(root/"state.json")["stages"]})
    seal(actors=len(df),max_error=df.prob_error.max(),blind=0)


def figures():
    from plot_cobra_coherent import render
    render(root,out)


if __name__ == "__main__":
    setup(Path(sys.argv[1]),Path(sys.argv[3]))
    globals()[sys.argv[2]]()
