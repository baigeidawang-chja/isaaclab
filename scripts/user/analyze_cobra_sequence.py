"""4F-1R4. Offline data qualification, sealed fits and independent verification."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

from run_cobra_sequence import BAG, MODULE, read, write, stage, finished, digest, registry, EVAL, FITS
from cobra_flex.first_policy import features, load_model
from cobra_flex.sequence_brake import OLD, MAIN, LONG, CORR, WEIGHT, MEDIA, SWITCH, active_name, override
from analyze_cobra_first import Trace, contact_gate, failures, invariance, suffix_value
from analyze_cobra_timing import baseline, grid, receiver_history
import analyze_cobra_dense as d3
import analyze_cobra_risk as a


def csv(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False,na_rep="NA")


def seal(**data):
    write(out/"done.json",dict(ok=True,**data))


def actor(name):
    return load_model(stage(r3,"learn") if name==OLD else stage(root,FITS[name]),name)


def dense(z=False):
    return Trace(stage(r3,"main"),"O070-"+OLD+("-Z" if z else ""))


def long_ref(k):
    if k==115:
        return Trace(stage(d3.r2,"long"),"O070-Long115")
    return Trace(d3.old.start,f"O070-L{k}")


def input_check():
    index=read(BAG/"index.json")
    assert digest(r3/"state.json")==index["state"]
    files=read(stage(r3,"history")/"input_index.json")
    for bag,path in [(BAG,r3),(d3.BAG,d3.r2),(d3.old.BAG,d3.r1)]:
        idx=read(bag/"index.json")
        assert digest(path/"state.json")==idx["state"] and Path(idx["root"])==path
        for rel,h in read(bag/"manifest.json").items():
            assert digest(bag/rel)==h,rel
        for name,meta in idx["stages"].items():
            folder=stage(path,name)
            assert digest(folder/"hashes.json")==meta["sha256"]
            if path==r3:
                files.update({str(folder/k):v for k,v in read(folder/"hashes.json").items()})
    assert digest(stage(d3.r2,"learn")/"FirstR2.pt")==finished(r3,"history")["weights"]["FirstR2.pt"]
    assert digest(MODULE/"first_policy.py")==finished(r3,"history")["feature_code"]
    for f,h in files.items():
        assert digest(Path(f))==h,f
    write(out/"input_index.json",files)
    return len(files)


def history():
    count=input_check()
    net=actor(OLD)
    b=baseline()
    np.testing.assert_allclose([b.front,b.rear],[5.6615,7.2195])
    raw=[]
    for route in d3.registry(r3,"main"):
        t,_,row,extra=d3.check_actor(stage(r3,"main"),route,net)
        raw.append(dict(id=t.key,slot=t.i,ticks=len(t.d),front=t.front,rear=t.rear,
                        error=row["prob_error"],contact=row["contact_ok"],n=row["n"]))
    csv(raw,"regression")
    t=dense()
    z=dense(True)
    z.prefix(d3.ref(),729)
    p=t.d.applied.to_numpy()
    np.testing.assert_array_equal(p[129:147],[1,0]+[1]*13+[0,1,1])
    assert not p[147:276].any() and p[276] and p.sum()==99 and p[:156].sum()==16
    seg=a.stopping(t.key,t.x,t.y,t.pos,6.45,24900,[],"short")
    lo=a.stopping(z.key,z.x,z.y,z.pos,6.45,72900,[],"long")
    prob=[net.prob(receiver_history(v)[146:147])[0] for v in (t,z)]
    mm=a.clearance(t.x[14600:14700]).min()
    np.testing.assert_allclose(prob,[.000431,.995158],atol=1.e-6)
    np.testing.assert_allclose([t.rear,seg["dmin_mm"],mm,lo["confirm_s"],lo["hold_exit_s"],
            lo["hold_breaks"],lo["dmin_mm"]],[7.795,-312.709,65.195,9.024,12.5895,31,68.631],atol=.0006)
    two=Trace(stage(r3,"branches"),"O070-TwoPacket")
    assert np.flatnonzero(1-two.d.applied.values[129:]).tolist()==[6,7]
    assert abs(a.clearance(two.x[:24900]).min()-62.937)<.0006
    pairs,_=d3.measured_pairs()
    conflicts=d3.compare_inputs(load_model(stage(d3.r2,"learn"),"M11"),b,pairs)
    assert conflicts==[122,129,133]
    audit={}
    for name in ("conditions windows decisions vehicle_series reference_decisions reference_segments "
                 "gradient_balance groups rear reports methods").split():
        df=pd.read_csv(BAG/"audit"/(name+".csv"))
        audit[name]=[len(df),list(df.columns)]
    write(out/"legacy.json",audit)
    rows=[]; breaks=[]
    targets={120:[],600:[]}
    for k in range(115,145):
        q=grid(k)
        prev=q.value(b)
        for horizon in targets:
            tr=q
            if horizon==600:
                if k not in (115,128,129,130,133,137,138):
                    rows.append(dict(send=k,horizon=horizon,status="not measured"))
                    continue
                tr=long_ref(k)
                tr.prefix(q,k+120)
            n=100*(k+horizon)
            assert tr.k==k and len(tr.x)==n and not tr.d.edge.any()
            assert tr.d.applied.iloc[k:].all()
            np.testing.assert_array_equal(receiver_history(tr)[:k+1],receiver_history(b)[:k+1])
            st=a.stopping(tr.key,tr.x,tr.y,tr.pos,k/20,n,breaks,str(horizon))
            if not st["confirm_s"]:
                st["hold_breaks"]=None
            clear=not (tr.z[:,2:,1]>.01).any()
            passed=bool(prev["flat"]==1 and clear and st["dmin_mm"]>0 and st["strict_hold"])
            used=passed and k!=115
            if used:
                targets[horizon].append(k)
            rows.append(dict(send=k,horizon=horizon,status="complete",id=tr.key,folder=str(tr.path),slot=tr.i,n=n,
                prefix=True,contact=contact_gate(tr.x),paired=False,pass_behavior=passed,training=used,isolated=k==115,
                no_strip=clear,front=tr.front,rear=tr.rear,torque=prev["torque"],response=prev["response"],
                up_rl=tr.z[k*100,2,0],up_rr=tr.z[k*100,3,0],**failures(tr.x),**st))
    assert not contact_gate(b.x)
    csv(rows,"paths")
    csv(breaks,"breaks")
    seal(files=count,short=targets[120],long=targets[600],before=16,after=83,
         p_A=prob[0],p_Z=prob[1],margin=mm,first=digest(stage(d3.r2,"learn")/"FirstR2.pt"),
         dense=digest(stage(r3,"learn")/(OLD+".pt")),conflicts=conflicts)


def fork_check(t,r,ref):
    from verify_cobra_night import check
    from analyze_cobra_night import features as monitors
    from cobra_flex.night import median_alert

    tr=t.d
    t.prefix(ref,147)
    np.testing.assert_array_equal(read(t.path/"reset_pose.json")["actual"][t.i],
                                  read(ref.path/"reset_pose.json")["actual"][ref.i])
    W=receiver_history(t)
    np.testing.assert_array_equal(W[:148],receiver_history(ref)[:148])
    for col in ("queued","applied","nav","ref","drive","velocity"):
        np.testing.assert_array_equal(tr[col][:147],ref.d[col][:147])
    for col in ("decision","request"):
        np.testing.assert_array_equal(tr[col][:146],ref.d[col][:146])
    assert t.rt["full_config_equal"] and t.rt["source_USD_equal"]
    for f in ("timing","clock","geometry","joint_ids","body_ids","actuator","iq_valid"):
        assert t.rt[f]==ref.rt[f]
    routed=[active_name(r,i) for i in range(len(tr))]
    assert tr.source.tolist()==routed
    p=np.zeros(len(tr))
    for model in set(routed):
        mask=np.array(routed)==model
        p[mask]=actor(model).prob(W[mask])
    err=abs(p-tr.prob).max()
    assert err<=1.e-9
    forced=np.array([override(r.method,i) for i in range(len(tr))])
    np.testing.assert_array_equal(tr.forced,forced)
    np.testing.assert_array_equal(tr.decision,(p>.5)|forced)
    np.testing.assert_array_equal(tr.queued,tr.applied)
    assert tr.applied.iloc[146] and not tr.applied.iloc[[130,144]].any()
    assert read(t.path/"reports.json")[t.key]==[]
    # Independently check B1, quantization, PI envelope, and replay each packet using the physical block.
    # Its comparator checks the effective command; the raw probability and override are checked above.
    q=tr.copy()
    q["prob"]=np.where(forced,1.,p)
    f=monitors(q)
    q["score"],q["r1"],q["rh"],q["m10"]=f.axle,f.R1,f.RH,f.m10
    th=finished(d3.old.night,"history")["threshold"]
    q["m10_alarm"]=[median_alert(z,th) for z in f.to_dict("records")]
    check(q,t.x,t.settle,t.origin,r,t.rt,th)
    return err


def fork_window(t,name,ticks,breaks):
    from types import SimpleNamespace
    boundary=a.geometry_limit(t.x)
    n=min(ticks*100,len(t.x),boundary if boundary is not None else len(t.x))
    part=SimpleNamespace(x=t.x[:n],y=t.y[:n],pos=t.pos[:n+1],key=t.key,z=t.z[:n])
    st=a.stopping(t.key,part.x,part.y,part.pos,7.35,n,breaks,str(ticks))
    u=suffix_value(part,147,14700)
    full=n==ticks*100
    v=part.z[14700:,2:]
    safe=st["dmin_mm"]>0 and u["support"] is None
    if st["confirm_s"] is None:
        st["hold_breaks"]=None
    return dict(branch=name,window=ticks,stop_at=n*a.DT,available=n*a.DT-7.35,complete=full,
                rear=a.onset((part.x[:,5:7]>=.30).any(1),1,a.DT),strip=u["support"],
                both_up=(v[:,:,0]>.01).all(axis=1).mean(),mixed=((v[:,:,0]>.01)&(v[:,:,1]>.01)).any(),
                U=u["U"] if full else None,frac=u["frac"],rescued=bool(safe and st["strict_hold"]) if full else None,
                post_continuous=bool(t.d.applied.iloc[147:ticks].all()),contact=contact_gate(part.x),
                **failures(part.x),**st)


def collect_fork(include_d=False):
    ref=dense()
    obs=[]; rows=[]; breaks=[]; series=[]; manual=[]
    group=[("A",ref,0.)]
    for s in (["fork","correction"] if include_d else ["fork"]):
        for r in registry(root,s):
            if r.method not in ("B","C","DSeq","DCorr"):
                continue
            t=Trace(stage(root,s),r.key)
            err=fork_check(t,r,ref)
            group.append((r.method,t,err))
            for event in read(t.path/"manual_edges.json")[t.key]:
                manual.append(dict(branch=r.method,**event))
    for name,t,err in group:
        q=t.d
        obs.append(dict(branch=name,id=t.key,slot=t.i,trace=str(t.path),cpu_error=err,ticks=len(q),
            prefix_sha=d3.h(t.x[:14700]),frame_sha=d3.h(receiver_history(t)[:147]),
            queue_sha=d3.h(q.queued.values[:147]),p146=q.prob[146],request146=q.request[146],
            zero147=q.applied[147],zero148=q.applied[148],first_positive=a.onset((q.velocity>0)&(q.t>=7.35-1e-8)),
            upper_zeros=int(q.applied.iloc[147:249].sum()),**t.diff(ref)))
        for ticks in (249,729):
            rows.append(fork_window(t,name,ticks,breaks))
        end=min(len(t.x),a.geometry_limit(t.x) or len(t.x))
        for i in range(12099,end,100):
            k=i//100
            series.append(dict(branch=name,time=(i+1)*a.DT,decision=k/20,applied=q.applied[k],
                p=q.prob[k],requested=q.request[k],margin=1000*(.30-max(t.x[i,5:7])),
                upstream=t.z[i,2:,0].sum(),strip=t.z[i,2:,1].sum(),speed=t.x[i,7:10]@a.TANGENT))
    csv(obs,"prefix")
    csv(manual,"diagnostic_edges")
    csv(series,"fork_series")
    csv(rows,"fork_windows")
    csv(breaks,"fork_breaks")
    return {r["branch"]:r for r in rows if r["window"]==249},obs


def resolve():
    rows,obs=collect_fork()
    from cobra_flex.sequence_loss import choose
    assert [v["zero147"] for v in obs]==[0,1,1]
    mode,gap=choose(rows)
    seal(mode=mode,gap=gap,observed=obs,windows=rows)


def load_training(name):
    history=finished(root,"history")
    blocks={}; index=[]
    def add(key,tr,lo,hi):
        assert 0<=lo<hi<=len(tr.d)
        data=receiver_history(tr)[lo:hi]
        blocks[key]=features(data)
        index.append(dict(block=str(key),trace=tr.key,folder=str(tr.path),slot=tr.i,
                          first=lo,last=hi-1,count=len(data),received=d3.h(data),features=d3.h(blocks[key])))
    for m in MEDIA:
        b=baseline(m)
        assert (b.d.ref.values[:60]==0).all() and (b.d.ref.values[60:]>0).all()
        add(m,b,60,len(b.d) if m!="O070" else max(history["short"]+history["long"]))
    paths={120:history["short"]}
    if name==LONG:
        paths[600]=history["long"]
    for n,sends in paths.items():
        assert sends and 115 not in sends and len(set(sends))==len(sends)
        for s in sends:
            add((n,s),grid(s) if n==120 else long_ref(s),s,s+n-1)
    scale=0.
    if name==CORR:
        evidence=finished(root,"resolve")
        assert evidence["mode"] in ("single","suffix")
        scale=evidence["gap"]
        if evidence["mode"]=="single":
            add("correction",dense(),SWITCH,SWITCH+1)
        else:
            add("correction",Trace(stage(root,"fork"),"O070-B"),SWITCH,248)
    csv(index,"sources")
    return blocks,paths,scale


def sequence_fit(net,opt,name):
    from cobra_flex.sequence_loss import send_terms
    from torch.nn.functional import logsigmoid
    blocks,paths,scale=load_training(name)
    X=torch.cat(list(blocks.values()))
    sizes=[len(v) for v in blocks.values()]
    costs=[]; stats=[]
    for epoch in range(201):
        L=dict(zip(blocks,net(X).split(sizes)))
        row=dict(method=name,epoch=epoch)
        dry,normal=[-logsigmoid(-L[m]).mean() for m in MEDIA[:2]]
        hazard=[]
        for n,sends in paths.items():
            hazard_loss,terms=send_terms(L["O070"],{s:L[n,s] for s in sends},n)
            hazard.append(hazard_loss)
            row["danger_"+str(n)]=hazard_loss.item()
            with torch.no_grad():
                logp=terms.sum(1)
                for s,v,lp,rel in zip(sends,terms,logp,logp.softmax(0)):
                    prefix=L["O070"][:s-61]
                    chain=torch.cat((-prefix,L["O070"][s-61:s-60],L[n,s]))
                    assert len(chain)==s-61+n
                    probability=chain.sigmoid()
                    bad=torch.where(chain<=0)[0]
                    mistake=(int(bad[0]) if len(bad) else None)
                    stats.append(dict(model=name,epoch=epoch,H=n,send=s/20,
                        prefix=v[0].item(),first=v[1].item(),continuation=v[2].item(),logp=lp.item(),
                        first_request_p=probability[s-61].item(),share=rel.item(),weak_tick=60+int(chain.argmin()),
                        weakest=probability.min().item(),first_error=None if mistake is None else 60+mistake,
                        gap=None if mistake is None else probability[mistake].item()-.5,
                        first_missed_request=next((s-1+int(i) for i in torch.where(chain[s-61:]<=0)[0]),None)))
        danger=torch.stack(hazard).mean()
        loss=(dry+normal+danger)/3
        corr=-.5*scale*logsigmoid(L["correction"]).mean() if scale else loss.new_zeros(())
        row.update(D=dry.item(),O080=normal.item(),O070=danger.item(),correction=corr.item())
        update(net,opt,epoch,loss+corr,row)
        costs.append(row)
    csv(costs,"loss")
    csv(stats,"shares")


def update(net,opt,epoch,loss,row):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm=sum(p.grad.square().sum() for p in net.parameters()).sqrt()
    assert torch.isfinite(norm) and torch.isfinite(loss)
    row.update(loss=loss.item(),gradient=norm.item())
    if epoch<200:
        opt.step()


def weight_fit(net,opt):
    from cobra_flex.sequence_loss import weight_only
    from cobra_flex.dense_loss import first_loss,comparison,grouped
    samples=d3.training_data()
    X=torch.cat([features(x) for x,_ in samples.values()])
    sizes=[len(g) for _,g in samples.values()]
    meta,frames=historical_pairs()
    weights=weight_only(meta)
    pair_x=features(frames)
    delta=torch.tensor(meta.delta.values,dtype=torch.double)
    meta["effective"]=weights.numpy()*.5
    meta["input_sha"]=[d3.h(f) for f in frames]
    csv(meta,"pairs")
    trace=[]
    for epoch in range(201):
        losses=[];row=dict(epoch=epoch)
        for (m,(_,g)),logits in zip(samples.items(),net(X).split(sizes)):
            part,j,_,_,_,aux=first_loss(logits,g,-1 if m=="O070" else 1)
            losses.append(part)
            row.update({m+"_J":j.item(),m+"_aux":aux.item()})
        logits=10*torch.tanh(net.layers(pair_x).flatten()/10)
        costs=comparison(logits,delta)
        term=grouped(costs,weights)
        objective=torch.stack(losses).mean()+.5*term
        row.update(continuation=term.item())
        update(net,opt,epoch,objective,row)
        trace.append(row)
    csv(trace,"loss")


def historical_pairs():
    from cobra_flex.first_policy import windows
    meta,frames=d3.measured_pairs()
    early=pd.read_csv(stage(r3,"learn")/"early_pairs.csv")
    more=early[~early.reused & early.valid]
    fields=["send","offset","decision_s","effect_s","delta","valid"]
    meta=pd.concat([meta,more[fields]],ignore_index=True)
    prior=pd.read_csv(stage(r3,"learn")/"R3-Dense_contributions.csv")
    np.testing.assert_allclose(meta[["send","offset","delta"]],prior.iloc[:25][["send","offset","delta"]],rtol=0,atol=1.e-14)
    return meta,np.concatenate([frames,windows(grid(129).f)[more.tick.values.astype(int)]])


def fit(name):
    torch.manual_seed(42)
    seed=stage(d3.r2,"learn")
    assert digest(seed/"FirstR2.pt")==finished(root,"history")["first"]
    net=load_model(seed,"FirstR2").train()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    vector=lambda:torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
    start=vector()
    if name==WEIGHT:
        weight_fit(net,opt)
    else:
        sequence_fit(net,opt,name)
    end=vector()
    torch.save(dict(kind="H",epoch=200,actor=net.state_dict(),optimizer=opt.state_dict()),out/(name+".pt"))
    data=[]
    for m in MEDIA:
        tr=baseline(m)
        p=net.prob(receiver_history(tr))
        first=next(iter(np.flatnonzero((p>.5)&(tr.d.ref>0))),None)
        data.extend(dict(medium=m,tick=i,prob=v) for i,v in enumerate(p))
        if m=="O070":
            timely=bool(first is not None and tr.front<=first/20 and (first+1)/20<tr.rear)
    csv(data,"shadow_b1")
    seal(name=name,initial=d3.h(start),final=d3.h(end),change=float(np.linalg.norm(end-start)),
         weights=digest(out/(name+".pt")),timely=timely,first=first,
         p146=net.prob(receiver_history(dense())[146:147])[0])


def seq():
    fit(MAIN)


def corr():
    fit(CORR)


def weight():
    fit(WEIGHT)


def longfit():
    fit(LONG)


def evaluate(steps):
    from cobra_flex.dense_loss import prefix_zero
    refs=pd.read_csv(d3.old.previous.PACKAGE/"case_data/conditions.csv").set_index("id")
    rows=[]
    tables={}
    for s in steps:
        repo=r3 if s=="legacy" else root
        disk="main" if s=="legacy" else s
        folder=stage(repo,disk)
        routes=d3.registry(r3,disk) if repo==r3 else registry(root,s)
        for r in routes:
            if r.method in ("DSeq","DCorr"):
                continue
            model=r.network
            net=actor(model)
            t,b,row,extra=d3.check_actor(folder,r,net)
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


def verdict():
    df=evaluate(["main"])
    assert digest(stage(root,"seq")/(MAIN+".pt"))==finished(root,"seq")["weights"]
    p=actor(MAIN).prob(receiver_history(dense())[146:147])[0]
    np.testing.assert_allclose(p,finished(root,"seq")["p146"],atol=1.e-9,rtol=0)
    seal(evaluated=df.id.tolist(),p146=p,results=digest(out/"conditions.csv"))


def replay(paths):
    # This is post-freeze only: 115 is excluded from every fit and decision gate.
    references=[long_ref(115),d3.ref(),grid(133),long_ref(137),grid(138)]
    stats=[];points=[];keys=[];delays=[]
    for t in references:
        k=t.k
        frames=receiver_history(t)
        assert len(frames)-k in (120,600)
        for model,folder in paths.items():
            net=actor(model)
            p=net.prob(frames)
            for j in range(k-1,len(p)):
                points.append(dict(model=model,ref=t.key,send=k/20,decision=j/20,tick=j,
                    next_packet=(j+1)/20,prob=p[j],request=p[j]>.5,
                    in_short=j<k+119,in_record=j<len(p)-1,isolated=k==115))
            for n in sorted({120,len(p)-k}):
                q=p[k-1:k+n-1]
                bad=np.flatnonzero(q<=.5)
                u=p[k:k+n]
                old=np.flatnonzero(u<=.5)
                stats.append(dict(model=model,ref=t.key,send=k/20,H=n,isolated=k==115,
                    actual_misses=len(bad),first_request=p[k-1],minimum=q.min(),
                    missed_decision=(k-1+bad[0])/20 if len(bad) else None,
                    shadow_misses=len(old),first_shadow_miss=(k+old[0])/20 if len(old) else None,
                    prefix_false=(p[60:k-1]>.5).sum(),observed_inputs=len(p)))
            if k!=129:
                continue
            selfcar=Trace(folder,"O070-"+model)
            own=receiver_history(selfcar)
            q=net.prob(own)
            dense_obs=receiver_history(dense())
            before=min(len(p),len(q))
            for j in range(k-1,before):
                delays.append(dict(model=model,tick=j,decision=j/20,packet=(j+1)/20,
                    reference_p=p[j],autonomous_p=q[j],reference_request=p[j]>.5,
                    autonomous_request=q[j]>.5,same_input=np.array_equal(own[j],frames[j]),
                    max_abs_input_difference=np.max(abs(own[j]-frames[j])),
                    actual_next_zero=selfcar.d.applied.iloc[j+1] if j+1<len(q) else None))
            for step in (128,129,134,135,146):
                keys.append(dict(model=model,tick=step,t=step/20,z=p[step],
                    autonomous=q[step] if len(q)>step else None,
                    dense_history=net.prob(dense_obs[step:step+1])[0],
                    same_received=bool(np.array_equal(own[step],frames[step]))
                        if len(q)>step else None))
    csv(stats,"reference_segments")
    csv(points,"reference_decisions")
    csv(keys,"same_clock")
    csv(delays,"feedback_divergence")


def final_metrics(df):
    decisions=pd.read_csv(out/"decisions.csv")
    windows=pd.read_csv(out/"windows.csv").set_index(["id","window"])
    rows=[];requests=[]
    for v in df.itertuples():
        d=decisions[decisions.id==v.id]
        for q in d.itertuples():
            if q.request or (q.tick<60 and q.prob>.5):
                requests.append(dict(id=v.id,tick=q.tick,t=q.t,prob=q.prob,waiting=q.tick<60,
                           edge=bool(q.request and (q.tick==0 or not d.request.iloc[q.tick-1])),
                           effective_next=bool(q.request and q.tick+1<len(d))))
        if v.medium!="O070":
            continue
        row=dict(id=v.id,source="shadow/Z" if v.latch else "autonomous",send=v.send_s,
                 predecision=v.first_request_s,first_train=v.first_train,longest=v.longest_train,
                 total=v.zero_ticks,before_cross=v.before_cross,after_cross=v.after_cross,
                 resume=v.positive_s,rear=v.rear_center_s,dmin=v.full_dmin_mm,alerts=v.events,
                 timely=v.timely,full_contact=v.contact_ok,paired=v.paired)
        for win in ("short","long"):
            if (v.id,win) not in windows.index:
                continue
            w=windows.loc[(v.id,win)]
            row.update({win+"_"+f:w[f] for f in ("continuous_zero","complete","confirm_s","hold_breaks",
                "physical_pass","eligible_behavior","dmin_mm","interrupted_safe_stop")})
            if not w.complete and pd.notna(w.confirm_s):
                row[win+"_hold_censored"]=True
            upto=int(np.ceil(w.end_s*20-1e-9))
            if pd.notna(w.confirm_s):
                cancel=d[(d.t>=w.confirm_s)&(d.tick<upto-1)&(d.request==0)]
                row[win+"_first_cancel_after"]=cancel.t.iloc[0] if len(cancel) and not v.latch else None
                row[win+"_first_positive_after"]=d.t[(d.t>=w.confirm_s)&(d.tick<upto)&(d.wire>0)].min()
        rows.append(row)
    csv(requests,"requests")
    csv(rows,"methods")


def audit():
    state=read(root/"state.json")
    paths={OLD:stage(r3,"main")}
    steps=["legacy"]
    for s,name in EVAL.items():
        if FITS[name] in state["stages"]:
            fitrec=finished(root,FITS[name])
            assert digest(stage(root,FITS[name])/(name+".pt"))==fitrec["weights"]
            assert fitrec["initial"]==finished(root,"seq")["initial"]
            paths[name]=stage(root,s)
            steps.append(s)
    df=evaluate(steps)
    follow_up(df,paths)
    final_metrics(df)
    replay(paths)
    hist=[]
    for z in ("","-Z"):
        car=Trace(paths[MAIN],"O070-"+MAIN+z)
        for k in range(240,min(281,len(car.d))):
            x=car.x[100*k:100*(k+1)]
            hist.append(dict(id=car.key,time=k/20,applied=car.d.applied[k],
                             wheel_peak=abs(x[:,11:15]).max(),min_mm=a.clearance(x).min()))
    csv(hist,"hold_detail")
    branches,errors=collect_fork(True)
    assert [e["branch"] for e in errors][:4]==["A","B","C","DSeq"]
    for item in errors:
        if item["branch"].startswith("D"):
            name=MAIN if item["branch"]=="DSeq" else CORR
            assert abs(item["p146"]-finished(root,FITS[name])["p146"])<1.e-9
    for name in paths:
        if name!=OLD:
            sas=pd.read_csv(stage(root,FITS[name])/"loss.csv")
            assert len(sas)==201 and np.isfinite(sas.loss).all()
            auto=df[df.method==name]
            assert set(auto.medium)==set(MEDIA)
            assert len(df[df.method==name+"-Z"])==int(finished(root,FITS[name])["timely"])
    b1=[]
    for m in MEDIA:
        b=baseline(m)
        b1.append(dict(id=b.key,n=len(b.x),slot=b.i,contact=contact_gate(b.x),**failures(b.x),
                       **a.contact(b.x[:,19:23])))
    csv(b1,"b1")
    raw={}
    for s,r in state["stages"].items():
        p=stage(root,s)
        assert digest(p/"hashes.json")==r["seal"]
        raw[s]=read(p/"hashes.json")
    write(out/"raw_index.json",raw)
    seal(models=list(paths),autonomous=len(df[df.autonomous]),readouts=int(df.controls.sum()),
         err=max(df.prob_error.max(),max(e["cpu_error"] for e in errors)),
         decisions=int(df.controls.sum()+sum(e["ticks"] for e in errors[1:])),
         independent_blind=0,starts=list(s for s in ("fork",*EVAL) if s in state["stages"]))


def follow_up(df,paths):
    """Separate physical tolerance exits from command withdrawals and subsequent recovery."""
    rows=[];ordered=[];verifier=[]
    expected=read(stage(r3,"main")/"reset_pose.json")["actual"][2]
    for name,path in paths.items():
        for state in read(path/"reset_pose.json")["actual"]:
            np.testing.assert_array_equal(expected,state)
        vehicle=Trace(path,"O070-"+name)
        for material in MEDIA:
            tr=Trace(path,material+"-"+name)
            sample=receiver_history(tr)
            first=np.flatnonzero(tr.d.decision[:60])
            assert not tr.d.queued[:61].any()
            for key in ("sample_time_s","receive_time_s"):
                stamps=a.vec(tr.d,key)
                assert not (stamps>tr.d.t.to_numpy()[:,None]+1.e-8).any()
            verifier.append(dict(id=tr.key,wait_first=first[0]/20 if len(first) else None,
                wait_count=len(first),init_pose_equal=True,samples_causal=True,wait_carried=False,
                frame_hash=d3.h(sample),physical_hash=d3.h(tr.x),B1_equal=np.array_equal(tr.x,baseline(material).x)))
        if vehicle.key+"-Z" not in set(df.id):
            continue
        z=Trace(path,vehicle.key+"-Z")
        n=min(len(z.d),len(vehicle.d))
        first=a.onset(vehicle.d.applied.values[:n]!=z.d.applied.values[:n])
        dif=vehicle.diff(z)
        ordered.append(dict(method=name,first_wire_difference=first,**dif))
        for tr in (vehicle,z):
            start=tr.k*100
            end=min(a.geometry_limit(tr.x) or len(tr.x),len(tr.x))
            good=a.tolerance(tr.x[start:end],tr.y[start:end],a.TANGENT)
            groups=a.hold_runs(good)
            for j,(lo,hi,c) in enumerate(groups):
                if c is None:
                    continue
                rows.append(dict(id=tr.key,start=(start+lo+1)*a.DT,confirm=(start+c+1)*a.DT,
                    last=(start+hi)*a.DT,through_end=hi==len(good),observed_s=(hi-1-c)*a.DT,
                    early_rear=bool((tr.x[:start+c+1,5:7]>=.3).any()),
                    requalified=bool(hi==len(good) and (hi-1-c)*a.DT>=2
                        and a.clearance(tr.x[:end]).min()>0 and not (tr.z[:end,2:,1]>.01).any())))
    csv(rows,"reconfirmation")
    csv(ordered,"split")
    csv(verifier,"sensor_audit")


def figures():
    from plot_cobra_sequence import render
    render(root,out)


if __name__ == "__main__":
    root,step,out=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    r3=Path(read(root/"preregistration.json")["old"])
    d3.configure(r3,out)
    globals()[step]()
