"""4F-1R3: raw evidence, action consequences, frozen fitting and closed-loop audit."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
import torch

from run_cobra_dense import read, write, digest, stage, finished, registry, BAG, MODULE, MAIN, BASE, OPTION
from cobra_flex.dense_brake import MEDIA, LATE, select_extra
from cobra_flex.first_brake import RELEASE
from cobra_flex.first_policy import features, windows, load_model
from cobra_flex.timing_loss import comparison, route_loss
from analyze_cobra_first import Trace, span_details, suffix_value, invariance, failures, contact_gate
from analyze_cobra_timing import baseline, grid, receiver_history, measured_pairs, training_data, mechanics
import analyze_cobra_timing as old
import analyze_cobra_risk as a


def configure(folder,dest):
    global root,out,r2,r1
    root,out=folder,dest
    r2=old.root=Path(read(root/"preregistration.json")["old"])
    r1=old.r1=Path(read(r2/"preregistration.json")["old"])
    info=read(r1/"preregistration.json")
    old.night=Path(info["old"])
    old.start=stage(old.night,"start")
    old.grid_dir=Path(info["prior_path"])/"grid"
    torch.set_num_threads(1)


def csv(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False,na_rep="NA")


def table(step,name):
    return pd.read_csv(stage(root,step)/(name+".csv"))


def h(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def ref():
    return Trace(stage(r2,"main"),"O070-M11-Z")


def replay_segments(tr,net,model,offsets):
    k=tr.k
    y=net.prob(receiver_history(tr))
    rows=[]; ticks=[]
    for label,lo,hi in offsets:
        part=y[k+lo:k+hi]
        assert len(part)==hi-lo
        misses=np.flatnonzero(part<=.5)
        runs=a.runs(part>.5)
        longest=max([j-i for i,j in runs] or [0])
        rows.append(dict(model=model,send=k/20,segment=label,n=len(part),misses=len(misses),
             first_false=(lo+int(misses[0]))/20 if len(misses) else None,longest=longest,
             initial=int(misses[0]) if len(misses) else len(part),p_min=min(part),p_max=max(part)))
        ticks.extend(dict(model=model,send=k/20,segment=label,offset=(lo+j)/20,decision=(k+lo+j)/20,
                          effect=(k+lo+j+1)/20,p=v,request=v>.5) for j,v in enumerate(part))
    return rows,ticks


def reference_replay(models):
    rows=[]; ticks=[]
    for t in [ref(),Trace(stage(r2,"long"),"O070-Long115")]:
        stop=a.stopping(t.key,t.x,t.y,t.pos,t.k/20,len(t.x),[],"long")
        n=int(np.ceil(stop["confirm_s"]*20-1e-9))-t.k
        for name,net in models.items():
            r,d=replay_segments(t,net,name,[("before",0,n),("after",n,120),("tail",120,600)])
            rows.extend(r);ticks.extend(d)
            if t.k==129 and name=="M11":
                np.testing.assert_allclose(t.d.prob.values[129:],[x["p"] for x in d],atol=1e-9,rtol=0)
                assert [(u["n"],u["misses"]) for u in r]==[(52,2),(68,14),(480,366)]
                assert [x["offset"] for x in d[:52] if not x["request"]]==[.25,.30]
                assert all(x["request"] for x in d[7:57]) and r[1]["first_false"]==2.85
    csv(rows,"reference_segments")
    csv(ticks,"reference_decisions")
    return pd.DataFrame(ticks)


def compare_inputs(net,b,pairs):
    seq=windows(b.f)
    online=receiver_history(b)
    dist=pd.read_csv(stage(r2,"learn")/"M11_distribution.csv")
    dist=dist[(dist.epoch==200)&(dist.medium=="O070")].set_index("tick")
    n=len(dist)
    rows=[]; near=[]
    names=["ax","yaw"]+[w+"_"+v for w in a.WHEELS for v in ("speed","age","rx_age","valid","fresh")]+["frame"]
    for k in RELEASE:
        z=grid(k)
        z.prefix(b,k)
        x=dist.loc[k]
        p=pairs[(pairs.send==k/20)&(pairs.offset==0)].iloc[0]
        A=online[k]
        B=receiver_history(z)[k]
        F=features(np.stack([A,B]))
        raw=net.layers(F).detach().numpy().ravel()
        prob=net.prob(np.stack([A,B]))
        diff=np.abs(A-B)
        # These signed derivatives are loss gradients with respect to the bounded logit.
        dj=-x.survival*x.p*(1-x.p)*x.delta/3
        da=.5*abs(x.delta)*(x.p-float(x.delta>0))/(3*n)
        dc=.5*abs(p.delta)*(x.p-float(p.delta>0))/16
        clip=1-np.tanh(raw[0]/10)**2
        pre=seq[k]
        post=windows(z.f)[k]
        exact=np.array_equal(pre,post) and np.array_equal(A,B) and torch.equal(F[0],F[1])
        fb=np.flatnonzero((online[:len(z.d)]!=receiver_history(z)).any((1,2)))
        fb_tick=int(fb[0])
        indices=np.flatnonzero((online[fb_tick,-1]!=receiver_history(z)[fb_tick,-1]))
        witness=Trace(stage(r1,"release"),f"O070-Release{k}_0")
        witness.prefix(z,k+1)
        queued=int(witness.d.queued.iat[k])
        first=int(b.d.request.iat[k-1])
        assert queued==z.d.applied.iat[k]==1 and first==b.d.applied.iat[k]==0 and fb_tick>k
        r=dict(tick=k,decision_s=k/20,next_s=(k+1)/20,raw_a=h(pre),raw_b=h(post),raw_diff=np.max(abs(pre-post)),
             online_a=h(A),online_b=h(B),online_diff=diff.max(),features_a=h(F[0]),features_b=h(F[1]),
             feature_diff=abs(F[0]-F[1]).max().item(),exact=exact,changed=",".join(names[i] for i in np.flatnonzero(diff.max(0))),
             raw_head_a=raw[0],raw_head_b=raw[1],p_first=prob[0],p_continue=prob[1],
             inferred_first_queue=first,queued_continue=queued,queue_source=witness.key,feedback_s=fb_tick/20,
             feedback_fields=",".join(names[i] for i in indices),**z.diff(b),
             G=x.G,V=x.V,delta_g=x.delta,delta_u=p.delta,survival=x.survival,
             dJ_loss=dj,dAux=da,dCont=dc,slope=clip,dJ_raw=dj*clip,dAux_raw=da*clip,dCont_raw=dc*clip,
             conflict=bool(exact and x.delta*p.delta<0))
        rows.append(r)
    csv(rows,"conflicts")
    targets=receiver_history(ref())
    for tick in (134,135):
        X=features(targets[tick:tick+1])
        for region,t,lo,hi in [(m+label,baseline(m),l,u) for m in MEDIA for label,l,u in
                  [("-idle",0,60),("-start",60,80),("-slow",80,114)]]+[
                  ("G"+str(k),grid(k),k,k+120) for k in RELEASE if k!=129]:
            frames=receiver_history(t)[lo:hi]
            sq=(features(frames)-X).square().mean(1)
            i=int(sq.argmin())
            near.append(dict(target=tick/20,candidate=region,time=(lo+i)/20,exact=bool(sq[i]==0),
                rmse=float(sq[i].sqrt()),p=net.prob(frames[i:i+1])[0]))
    csv(near,"closest")
    return [int(r["tick"]) for r in rows if r["conflict"]]


def history():
    files={}
    for bag,path in [(BAG,r2),(old.BAG,r1)]:
        index=read(bag/"index.json")
        assert digest(path/"state.json")==index["state"]
        assert Path(index["root"])==path
        for rel,sha in read(bag/"manifest.json").items():
            assert digest(bag/rel)==sha
        for name,meta in index["stages"].items():
            folder=stage(path,name)
            assert digest(folder/"hashes.json")==meta["sha256"]
            if path==r2 or name in ("fitB","release","fill","fitC"):
                files.update({str(folder/k):v for k,v in read(folder/"hashes.json").items()})
    files.update(read(stage(r2,"history")/"inputs.json"))
    for file,sha in files.items():
        assert digest(Path(file))==sha,file
    write(out/"input_index.json",files)
    weights=read(BAG/"index.json")["stages"]["learn"]["weights"]
    for name in ["FirstR2","M11"]:
        assert digest(stage(r2,"learn")/(name+".pt"))==weights[name+".pt"]
    net=load_model(stage(r2,"learn"),"M11")
    b=baseline()
    np.testing.assert_allclose([b.front,b.rear],[5.6615,7.2195])
    data=[]
    for route in old.registry(r2,"main"):
        t,base,row,extra=old.replay("main",route)
        row.update(old.timing(t,base),autonomous=not route.latch)
        span_details(t,row,extra)
        err=max(abs(net.prob(receiver_history(t))-t.d.prob))
        assert err<=1e-9
        row.update(cpu_error=err)
        data.append(row)
        if route.material!="O070":
            assert row["requests"]==row["zero_ticks"]==0
            np.testing.assert_allclose(row["exit_s"],17.2955 if route.material=="D" else 21.0010)
        elif route.latch:
            t.prefix(Trace(stage(r2,"main"),"O070-M11"),135)
            np.testing.assert_allclose([row["full_dmin_mm"],row["short_confirm_s"],row["short_hold_breaks"],
                row["long_hold_breaks"]],[68.631,9.024,0,31],atol=.0005)
            np.testing.assert_allclose([extra["windows"][1]["hold_exit_s"],extra["windows"][1]["drift_mm"]],
                                       [12.5895,-14.804],atol=.0005)
        else:
            np.testing.assert_allclose([row[k] for k in ("first_request_s","send_s","slower_s","release_decision_s",
                  "positive_s","zero_ticks","rear_center_s")],[6.4,6.45,6.4505,6.70,6.75,9,7.6035])
            assert t.d.applied.iloc[129:135].all()
    csv(data,"regression")
    f=reference_replay({"M11":net})
    csv(f[(f.send==6.45)&(f.offset<=.5)],"sealed_11")
    pairs,_=measured_pairs()
    conflicts=compare_inputs(net,b,pairs)
    sample=training_data()["O070"][0]
    write(out/"done.json",dict(ok=True,conflicts=conflicts,input_files=len(files),weights=weights,
         feature_code=digest(MODULE/"first_policy.py"),fit_X=h(features(sample)),input_shape=[40,23]))

def branch_trace(step,r):
    # R2's manual branch checker replays the receiver and navigation from raw endpoints.
    old.root=root
    try:
        t,_,_,_=old.replay(step,r)
    finally:
        old.root=r2
    want=np.array([r.decision(k-1,None) for k in range(len(t.d))])
    np.testing.assert_array_equal(t.d.applied,want)
    np.testing.assert_array_equal(t.d.request,want.tolist()[1:]+[r.decision(len(t.d)-1,None)])
    assert not read(t.path/"reports.json")[r.key]
    return t


def consequence(t,j):
    u=suffix_value(t,129,j)
    v=a.stopping(t.key,t.x,t.y,t.pos,6.45,len(t.x),[],"short")
    # The post-decision contribution is separate from confirmation already earned.
    post=a.stopping(t.key,t.x,t.y,t.pos,j*a.DT,len(t.x),[],"suffix")
    up=t.z[j:,2:,0]>.01
    strip=t.z[j:,2:,1]>.01
    return dict(U=u["U"],dist_mm=u["margin"],confirm=u["confirm"],back=u["rollback"],
            longest_s=u["seconds"],frac=u["frac"],rear=t.rear,drift=v["drift_mm"],
            fresh_confirm=post["confirm_s"],already_confirmed=u["confirm"] is not None and u["confirm"]<=j*a.DT,
            nominal_hold=v["strict_hold"],support=u["support"],both_up=up.all(1).mean(),
            mixed=(up&strip).any(1).mean(),rl_up=up[:,0].mean(),rr_up=up[:,1].mean(),
            rl_strip=strip[:,0].mean(),rr_strip=strip[:,1].mean(),contact=contact_gate(t.x))


def branch_pairs(step):
    keep=grid(129)
    keep.prefix(ref(),249)
    new={r.release-130:r for r in registry(root,step) if r.method!="TwoPacket"}
    offsets=range(11) if step=="branches" else LATE
    models=table("history","sealed_11") if step=="branches" else table("verdict","late_predictions")
    data=[]; retained=[]
    for off in offsets:
        k=129+off
        ix=(k+1)*100
        pred=models.iloc[np.flatnonzero(np.isclose(models.offset,off/20))[0]]
        row=dict(offset=off/20,send=6.45,tick=k,decision_s=k/20,effect_s=(k+1)/20,
                 prefix_end=(k+1)/20,reused=off not in new,frozen_p=pred.p,available_s=(24900-ix)*a.DT)
        try:
            release=branch_trace(step,new[off]) if off in new else Trace(stage(r1,"release"),f"O070-Release129_{off}")
            row["id"]=release.key
            assert len(release.d)==249 and not release.d.edge.any(),"truncated"
            release.prefix(keep,k+1)
            np.testing.assert_array_equal(release.d.applied,np.arange(249).clip(129,k)==np.arange(249))
            assert not release.d.request[k] and not release.d.queued[k+1]
            assert release.d.queued[k] and keep.d.applied[k+1]
            assert np.all(release.x[:ix,5:7]<.3) and not (release.z[:ix,2:,1]>.01).any()
            A=consequence(keep,ix)
            B=consequence(release,ix)
            delta=A["U"]-B["U"]
            row.update(valid=True,delta=delta,correct=bool((pred.p>.5)==(delta>0)) if delta else None,
                       **{"keep_"+n:v for n,v in A.items()},**{"open_"+n:v for n,v in B.items()})
            retained.append((k,windows(keep.f)[k]))
        except (AssertionError,ValueError) as e:
            row.update(valid=False,reason=str(e)[:400] or "prefix, support or queue")
        data.append(row)
    csv(data,"early_pairs" if step=="branches" else "late_pairs")
    return data


def pulse():
    r=next(r for r in registry(root,"branches") if r.method=="TwoPacket")
    t=branch_trace("branches",r)
    assert len(t.d)==729 and not t.d.edge.any()
    idx=np.arange(729)
    np.testing.assert_array_equal(t.d.applied,(idx>=129)&~np.isin(idx,[135,136]))
    m=Trace(stage(r2,"main"),"O070-M11")
    permanent=Trace(t.path,"O070-Early5")
    t.prefix(m,137)
    t.prefix(permanent,137)
    t.prefix(ref(),135)
    events=[]; stats=[]; detail=[]
    for name,z in [("Z",ref()),("M11",m),("TwoPacket",t),("Open",permanent)]:
        edge=a.geometry_limit(z.x)
        n=min(len(z.x),edge or len(z.x))
        for label,length in [("short",24900),("long",72900)]:
            if name=="Open" and label=="long":
                continue
            limit=min(n,length)
            v=a.stopping(z.key,z.x,z.y,z.pos,6.45,limit,events,label)
            if v["confirm_s"] is None:
                v["hold_breaks"]=None
            stats.append(dict(method=name,window=label,complete=limit==length,end_s=limit*a.DT,
                              rear=z.rear,continuous=bool(z.d.applied[129:(limit+99)//100].all()),
                              contact=contact_gate(z.x[:limit]),**v))
        for k in range(129,min(n//100,len(z.d))):
            x=z.x[k*100:(k+1)*100]
            detail.append(dict(method=name,packet=k/20,end_s=(k+1)/20,wire=z.d.velocity[k],
                nav=z.d.nav[k],min_mm=a.clearance(x).min(),v=z.d.dx[k]/.05,
                torque=abs(x[:,35:39]).max(),omega=abs(x[:,11:15]).max(),
                pi=abs(x[:,39:43]).max(),s_mm=(z.pos[100*(k+1)]-z.pos[12900])*1000))
    csv(stats,"pulse")
    csv(events,"pulse_breaks")
    csv(detail,"pulse_series")


def pairs(late=False):
    meta,seq=measured_pairs()
    early=table("learn","early_pairs") if late else pd.read_csv(out/"early_pairs.csv")
    tables=[early[~early.reused]]
    if late:
        tables.append(pd.read_csv(out/"late_pairs.csv"))
    signals=windows(grid(129).f)
    for g in tables:
        valid=g[g.valid]
        more=valid[["send","offset","decision_s","effect_s","delta","valid"]].copy()
        meta=pd.concat([meta,more],ignore_index=True)
        seq=np.concatenate([seq,signals[valid.tick.values.astype(int)]])
    assert len(meta)==len(seq) and not meta.duplicated(["send","offset"]).any()
    return meta,seq


def fit(name,pair,mask=()):
    from cobra_flex.dense_loss import first_loss,group_weights,grouped
    torch.manual_seed(42)
    net=load_model(stage(r2,"learn"),"FirstR2").train()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    samples=training_data()
    X=torch.cat([features(x) for x,g in samples.values()])
    sizes=[len(g) for x,g in samples.values()]
    meta,frames=pair
    weights=group_weights(meta.send)
    pair_x=features(frames)
    delta=torch.tensor(meta.delta.values,dtype=torch.double)
    trace=[];dist=[];contrib=[];groups=[]
    for epoch in range(201):
        losses=[];record={"epoch":epoch}
        for (m,(_,g)),logits in zip(samples.items(),net(X).split(sizes)):
            mute=[k-60 for k in mask] if m=="O070" else []
            loss,J,q,mass,d,aux=first_loss(logits,g,-1 if m=="O070" else 1,mute)
            losses.append(loss)
            record.update({m+"_J":J.item(),m+"_aux":aux.item()})
            if epoch in (0,200):
                p=logits.detach().sigmoid().numpy()
                for i,v in enumerate(p):
                    dist.append(dict(method=name,epoch=epoch,medium=m,tick=i+60,send=(61+i)/20,
                        G=g[i].item(),V=(g[i]-d[i]).item(),delta=d[i].item(),masked=i in mute,
                        p=v,survival=q[i].item(),mass=mass[i].item(),empty=q[-1].item()))
        raw=net.layers(pair_x).flatten()
        logits=10*torch.tanh(raw/10)
        costs=comparison(logits,delta)
        term=grouped(costs,weights)
        objective=torch.stack(losses).mean()+.5*term
        if epoch in (0,200):
            for send,idx in meta.groupby("send").groups.items():
                js=list(idx)
                grad=old.gradient(net,.5*(weights[js]@costs[js]))
                groups.append(dict(method=name,epoch=epoch,send=send,n=len(js),weight=float(weights[js].sum()),
                    combined_weight=float(weights[js].sum()*.5),delta_sum=float(delta[js].sum()),
                    contribution=float((weights[js]@costs[js]).detach()*.5),norm=grad.norm().item()))
            for j,v in enumerate(meta.itertuples()):
                grad=old.gradient(net,.5*weights[j]*costs[j])
                p=logits[j].sigmoid().item()
                dl=(p-int(v.delta>0))*abs(v.delta)*.5*weights[j].item()
                contrib.append(dict(method=name,epoch=epoch,send=v.send,offset=v.offset,
                    weight=weights[j].item(),delta=v.delta,p=p,correct=bool((p>.5)==(v.delta>0)) if v.delta else None,
                    loss=costs[j].item(),weighted_dlogit=dl,weighted_draw=dl*(1-(logits[j].item()/10)**2),
                    grad_norm=grad.norm().item()))
        opt.zero_grad(set_to_none=True)
        objective.backward()
        norm=sum(p.grad.square().sum() for p in net.parameters()).sqrt()
        assert torch.isfinite(norm) and torch.isfinite(objective)
        trace.append(dict(**record,loss=objective.item(),pair_cost=term.item(),grad=norm.item()))
        if epoch<200:
            opt.step()
    torch.save(dict(kind="H",epoch=200,actor=net.state_dict(),optimizer=opt.state_dict()),out/(name+".pt"))
    for key,rows in [("loss",trace),("distribution",dist),("contributions",contrib),("groups",groups)]:
        csv(rows,name+"_"+key)
    print(name,pd.DataFrame(groups).tail(4).to_string(index=False),flush=True)
    return net.eval()


def predictions(models):
    tim=[];rows=[];part=[]
    for m in MEDIA:
        b=baseline(m)
        x=receiver_history(b)
        for name,net in models.items():
            p=net.prob(x)
            first=next(iter(np.flatnonzero((p>.5)&(b.d.ref.values>0))),None)
            valid=bool(m=="O070" and first is not None and b.front<=first/20 and (first+1)/20<b.rear)
            if valid:
                tim.append(name)
            for phase,low,high in (("wait",0,60),("startup",60,80),("task",60,len(p))):
                rows.append(dict(method=name,medium=m,phase=phase,n=high-low,max_p=p[low:high].max(),
                     count=int((p[low:high]>.5).sum()),first_send=(first+1)/20 if first is not None else None,timely=valid))
    csv(rows,"b1")
    data=reference_replay(models)
    csv(data[(data.send==6.45)&((data.offset<=.50)|data.offset.isin([2.,4.]))],"points")
    return tim


def learn():
    early=branch_pairs("branches")
    pulse()
    original=measured_pairs()
    for i in (0,10):
        r=early[i]
        np.testing.assert_allclose(r["delta"],original[0].loc[(original[0].send==6.45)&(original[0].offset==i/20),"delta"].iat[0])
    base=fit(BASE,original)
    prior=load_model(stage(r2,"learn"),"M11")
    err=max(abs(u-v).max().item() for u,v in zip(base.parameters(),prior.parameters()))
    same=True; checks=[]
    for r in old.registry(r2,"main"):
        tr=Trace(stage(r2,"main"),r.key)
        p=base.prob(receiver_history(tr))
        num=int(np.count_nonzero((p>.5)!=tr.d.decision))
        checks.append(dict(id=r.key,error=max(abs(p-tr.d.prob)),mismatch=num))
        same &= num==0 and checks[-1]["error"]<=1e-9
    csv(checks,"baseline_probability")
    dense=pairs()
    main=fit(MAIN,dense)
    models={BASE:base,MAIN:main,"FirstR2":load_model(stage(r2,"learn"),"FirstR2")}
    timely=predictions(models)
    reuse=bool(same and err==0.)
    write(out/"done.json",dict(ok=True,models=[MAIN] if reuse else [MAIN,BASE],timely=timely,
        n_pairs=len(dense[0]),early_ok=sum(int(v["valid"]) for v in early),baseline_error=err,reuse=reuse))


def refit():
    choice=finished(root,"verdict")["choice"]
    mask=finished(root,"history")["conflicts"] if choice=="conflict" else []
    meta=table("learn","early_pairs")
    early=windows(grid(129).f)
    f,x=measured_pairs()
    blocks=[meta[(~meta.reused)&meta.valid]]
    if choice=="late":
        late=pd.DataFrame(branch_pairs("late"))
        blocks.append(late[late.valid])
    for block in blocks:
        f=pd.concat([f,block[f.columns.intersection(block.columns)]],ignore_index=True)
        x=np.concatenate([x,early[block.tick.values.astype(int)]])
    name=OPTION[choice]
    model=fit(name,(f,x),mask)
    timely=predictions({name:model})
    write(out/"done.json",dict(ok=True,models=[name],timely=timely,mask=mask,n_pairs=len(f)))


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
    np.testing.assert_array_equal(d.queued,d.applied)
    assert not d.forced.any() and not d.applied.iloc[:61].any()
    online=receiver_history(t)
    p=net.prob(online)
    err=max(abs(p-d.prob))
    assert err<=1e-9,(t.key,err)
    np.testing.assert_array_equal(d.decision,p>.5)
    q=d.copy()
    f=offline_features(d)
    threshold=finished(old.night,"history")["threshold"]
    q["score"]=f.axle
    q["r1"],q["rh"],q["m10"]=f.R1,f.RH,f.m10
    q["m10_alarm"]=[median_alert(z,threshold) for z in f.to_dict("records")]
    extra={c:[] for c in ("windows","breaks","samples","support","geometry","gaps","progress","near")}
    row,x,frames=evaluate_one(r.key,r.method,r.material,t.x,t.z,t.y,q,t.settle,t.init,t.i,t.rt,extra,r,threshold)
    np.testing.assert_array_equal(t.f,frames)
    row.update(manual=False,events=0,prob_error=err,latch=r.latch,autonomous=not r.latch,
               wait_peak=max(p[:60]),wait_requests=d.request.iloc[:60].sum(),prefix_ok=True,
               **old.timing(t,b))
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
    extra["causal"]=[invariance(t,net)]
    span_details(t,row,extra)
    if pd.isna(row.get("confirm_s")):
        row["hold_breaks"]=None
    return t,b,row,extra


def assess(steps):
    from cobra_flex.dense_loss import prefix_zero
    rows=[];tables={}
    refs=pd.read_csv(old.previous.PACKAGE/"case_data/conditions.csv").set_index("id")
    for s in steps:
        if s=="reuse":
            if not finished(root,"learn")["reuse"]:
                continue
            folder=stage(r2,"main")
            routes=old.registry(r2,"main")
        else:
            folder=stage(root,s)
            routes=registry(root,s)
        for r in routes:
            method=BASE+("-Z" if r.latch else "") if s=="reuse" else r.method
            model=method.removesuffix("-Z")
            net=load_model(stage(root,"refit" if s=="candidate" else "learn"),model)
            t,b,row,extra=check_actor(folder,r,net)
            k=t.k
            refrow=refs.loc[b.key]
            n=row["n"]
            row.update(method=method,source=s,base=b.key,base_contact=refrow.contact_ok,
                base_qualified=refrow.qualified,base_failure=failures(b.x[:int(refrow.n)]).get("first_contact_failure_s"),
                **failures(t.x[:n]))
            assert row["contact_ok"]==contact_gate(t.x[:n])==("fail_wheel" not in row)
            for col in ("exit_s","deficit30_m","sustained_s","max_y"):
                if pd.notna(row[col]) and pd.notna(refrow[col]):
                    row["delta_"+col]=row[col]-refrow[col]
            if r.material!="O070":
                row["normal_pass"]=bool(row["all_exited"] and not row["requests"] and not row["zero_ticks"]
                    and row["near_count"]<=refrow.near_count and not row["route_lost"])
            if k is not None:
                first,half=prefix_zero(t.d.applied,k)
                row.update(first_train=first,first_half=half,baseline_lead_s=b.rear-k/20 if b.rear else None,
                    hold_missing_after=(t.d.request.iloc[k:]==0).sum(),
                    last_sample_s=a.vec(t.d,"sample_time_s")[k-1].max(),last_rx_s=a.vec(t.d,"receive_time_s")[k-1].max())
                row["rear_upstream"]=bool((t.z[k*100,2:,0]>.01).all())
                for j,w in enumerate(["rl","rr"]):
                    row[w+"_up_N"]=t.z[k*100,2+j,0]
                if r.material=="O070":
                    confirm=row.get("long_confirm_s") or row.get("short_confirm_s")
                    valid=bool(confirm and (t.rear is None or confirm<t.rear))
                    off=row["positive_s"]
                    release=row["release_decision_s"]
                    row["valid_confirm_s"]=confirm if valid else None
                    row["cancel_before"]=bool(not r.latch and release is not None and (not confirm or release<confirm))
                    row["before_continuous"]=bool(valid and (off is None or off>confirm))
                    row["cancel_after"]=bool(not r.latch and any(
                        j/20>=confirm for j in np.flatnonzero(np.diff(t.d.request.values)<0)+1)) if valid else None
                    row["after_held"]=bool(row.get("long_complete") and row.get("long_hold_status")=="held"
                        and not row["cancel_after"] and not r.latch and not t.rear) if valid else None
                    row["complete_protection"]=bool(row["timely"] and row["rear_upstream"] and
                        row.get("short_autonomous_pass") and row.get("long_autonomous_pass") and not row["route_lost"])
                    for j in range(k-1,len(t.d)):
                        tables.setdefault("decisions",[]).append(dict(id=t.key,method=method,t=j/20,
                            offset=(j-k)/20,prob=t.d.prob[j],request=t.d.request[j],applied=t.d.applied[j],
                            nav=t.d.nav[j],wire=t.d.velocity[j],after_valid_confirm=valid and j/20>=confirm))
                    if 115<=k<=144:
                        z=grid(k)
                        t.prefix(z,min(k+first,len(z.d)))
            for field,values in extra.items():
                tables.setdefault(field,[]).extend(values)
            rows.append(row)
    frame=pd.DataFrame(rows).set_index("method",drop=False)
    dry={r.method:r.dry_ok for r in frame.itertuples() if r.medium=="D"}
    frame["qualified"]=[bool(v.contact_ok and not v.route_lost and dry.get(v.method,False)) for v in frame.itertuples()]
    frame["paired"]=frame.qualified&frame.base_qualified
    for key,values in tables.items():
        if values:
            csv(values,key)
    csv(frame,"conditions")
    return frame


def verdict():
    frame=assess(["main","reuse"])
    g=frame[frame.method==MAIN]
    q=g[g.medium=="O070"].iloc[0]
    z=frame[frame.method==MAIN+"-Z"]
    normal=bool(g[g.medium!="O070"].normal_pass.all())
    broken=bool(q.get("unbroken_packets")==True and q.get("long_hold_status")=="broken" and
        len(z)==1 and z.long_hold_status.iat[0]=="broken")
    def num(key):
        return q.get(key) if pd.notna(q.get(key)) else None
    choice=select_extra(continuous_break=broken,normal=normal,timely=q.timely,
        conflict=bool(finished(root,"history")["conflicts"]),send=num("send_s"),
        release=num("release_decision_s"),confirm=num("valid_confirm_s"),rear=num("rear_center_s"))
    if choice=="late":
        p=load_model(stage(root,"learn"),MAIN).prob(receiver_history(ref()))
        csv([dict(offset=i/20,p=p[129+i]) for i in LATE],"late_predictions")
    write(out/"done.json",dict(ok=True,choice=choice,normal=normal,first=q.get("send_s"),
        timely=q.timely,release=num("release_decision_s"),confirmed=num("valid_confirm_s")))


def check_training():
    from cobra_flex.dense_loss import group_weights
    cases=[("learn",BASE),("learn",MAIN)]
    if "refit" in read(root/"state.json")["stages"]:
        cases.append(("refit",finished(root,"refit")["models"][0]))
    groups=[]; first=[]; detail=[]
    models={}
    for stage_name,name in cases:
        models[name]=load_model(stage(root,stage_name),name)
        samples=table(stage_name,name+"_contributions")
        last=samples[samples.epoch==200]
        weight=group_weights(last.send)
        np.testing.assert_allclose(last.weight,weight,atol=1.e-14)
        np.testing.assert_allclose(last.groupby("send").weight.sum(),.25)
        groups.append(table(stage_name,name+"_groups"))
        dist=table(stage_name,name+"_distribution")
        for (epoch,medium),q in dist.groupby(["epoch","medium"]):
            total=q.mass.sum()+q["empty"].iat[0]
            assert abs(total-1.)<1.e-10 and q["empty"].nunique()==1
            pick=q[q.p>.5]
            first.append(dict(method=name,medium=medium,epoch=epoch,total=total,
                empty=q["empty"].iat[0],first_send=pick.send.min(),peak_mass=q.mass.max(),
                modal_send=q.loc[q.mass.idxmax(),"send"],positive_mass=q.loc[q.G==1,"mass"].sum()))
        for k in RELEASE:
            pair=last[(last.send==k/20)&(last.offset==0)].iloc[0]
            q=dist[(dist.epoch==200)&(dist.medium=="O070")]
            f=q[q.tick==k].iloc[0]
            assert abs(pair.p-f.p)<1e-12
            dj=-f.survival*f.p*(1-f.p)*f.delta/3
            da=0. if f.masked else .5*abs(f.delta)*(f.p-float(f.delta>0))/(3*len(q))
            detail.append(dict(model=name,tick=k,send=k/20,p=f.p,G_V=f.delta,
                delta_u=pair.delta,masked=f.masked,continue_weight=pair.weight*.5,first_j=dj,
                first_aux=da,continuation=pair.weighted_dlogit,total=dj+da+pair.weighted_dlogit))
    csv(pd.concat(groups),"groups")
    csv(first,"first_mass")
    csv(detail,"gradient_balance")
    reference_replay(models)


def diagnose(frame):
    # Compare commands/receivers at each vehicle's own decision boundary, no teacher forcing.
    auto=[]; margins=[]; faults=[]; problems=[]; segments=[]
    for q in frame.itertuples():
        t=Trace(stage(r2,"main") if q.source=="reuse" else stage(root,q.source),q.id)
        d=t.d
        x=t.x[:q.n]
        for i,w in enumerate(("RL","RR")):
            loads=t.z[:q.n,i+2,:]
            up=(loads[:,0]>.01)
            oil=(loads[:,1]>.01)
            margins.append(dict(id=t.key,medium=q.medium,wheel=w,clearance_mm=a.clearance(x)[i],
                upstream_at_send=loads[100*t.k,0] if t.k else None,upstream_fraction=up.mean(),
                strip=a.onset(oil,1,a.DT),mixed=a.onset(oil&up,1,a.DT),strip_fraction=oil.mean(),
                mixed_ms=(up&oil).sum()*.5,no_support_ms=(loads.max(1)<=.01).sum()*.5))
        if q.medium!="O070" or not t.k:
            continue
        k=t.k
        # Confirmation belongs to this vehicle. The suffix after a crossing is not a valid hold.
        ref_time=q.valid_confirm_s
        edge=min(len(d),q.n//100)
        end=min(edge,k+120)
        j=int(np.ceil(ref_time*20-1e-10)) if pd.notna(ref_time) else end
        for label,start,limit in (("short_before",k,min(j,end)),("short_after",min(j,end),end),("tail",end,edge)):
            u=d.request.iloc[start:limit].to_numpy(bool)
            missing=np.flatnonzero(~u)
            segments.append(dict(id=t.key,model=q.method,phase=label,n=len(u),
                misses=len(missing) if len(u) else None,first_miss=(start+missing[0])/20 if len(missing) else None,
                longest=max([b-a0 for a0,b in a.runs(u)] or [0]) if len(u) else None,
                valid_confirm=ref_time,complete=q.long_complete))
        for i in range(k-3,edge):
            block=x[i*100:(i+1)*100]
            auto.append(dict(id=t.key,model=q.method,t=i/20,relative=(i-k)/20,decision=d.request[i],
                 sent_zero=d.applied[i],p=d.prob[i],wire=d.velocity[i],imu_ax=d.imu_ax[i],yaw=d.imu_yaw[i],
                 speed=d.dx[i]/.05,min_mm=a.clearance(block).min(),peak_rad_s=abs(block[:,11:15]).max(),
                 **{w:d[w+"_encoder_rad_s"][i] for w in a.WHEELS}))
        if pd.notna(q.release_decision_s):
            j=round(q.release_decision_s*20)
            for i in range(max(j-3,0),min(j+4,len(d))):
                faults.append(dict(id=t.key,shadow=q.latch,delta_tick=i-j,**d.iloc[i].to_dict()))
        if q.latch and pd.notna(q.long_confirm_s):
            _,_,local,_=mechanics(t,q.n,"long")
            problems.extend(local)
    csv(auto,"vehicle_series")
    csv(margins,"rear")
    csv(faults,"around_release")
    csv(problems,"local_contact")
    csv(segments,"vehicle_segments")


def audit():
    state=read(root/"state.json")
    files={}
    for name,r in state["stages"].items():
        directory=stage(root,name)
        assert digest(directory/"hashes.json")==r["seal"]
        for path,sha in read(directory/"hashes.json").items():
            assert digest(directory/path)==sha
            files[str(directory/path)]=sha
    write(out/"raw_index.json",files)
    steps=["main","reuse"]
    if "candidate" in state["stages"]:
        steps.append("candidate")
    f=assess(steps)
    frozen=table("verdict","conditions").set_index("id")
    for key in ("send_s","rear_center_s","full_dmin_mm","zero_ticks","positive_s","events","end_s"):
        np.testing.assert_allclose(f.set_index("id").loc[frozen.index,key].to_numpy(float),frozen[key],equal_nan=True)
    check_training()
    diagnose(f)
    support_trace()
    if "candidate" in steps:
        identical=[]
        for route in registry(root,"candidate"):
            label=route.material+"-"+MAIN+("-Z" if route.latch else "")
            left=Trace(stage(root,"main"),label)
            right=Trace(stage(root,"candidate"),route.key)
            n=min(len(left.d),len(right.d))
            diff=np.flatnonzero(left.d.applied.values[:n]!=right.d.applied.values[:n])
            common=int(diff[0]) if len(diff) else n
            left.prefix(right,common)
            identical.append(dict(id=route.key,reference=label,common_s=common/20,
                same_execution=common==len(left.d)==len(right.d),
                max_prob_diff=abs(left.d.prob.values[:n]-right.d.prob.values[:n]).max(),
                physical_sha=h(right.x),reference_sha=h(left.x)))
        csv(identical,"matched_execution")
    manual=[]
    for step in ("branches","late"):
        if step not in state["stages"]:
            continue
        for r in registry(root,step):
            t=branch_trace(step,r)
            manual.append(dict(id=t.key,n=len(t.x),contact=contact_gate(t.x),rear=t.rear,
                upstream=(t.z[:,2:,0]>.01).all(1).mean(),strip=a.onset((t.z[:,2:,1]>.01).any(1),1,a.DT),
                **failures(t.x),**a.contact(t.x[:,19:23])))
    csv(manual,"manual")
    order=["method","first_request_s","send_s","slower_s","first_train","zero_ticks","release_decision_s","positive_s",
        "rear_center_s","full_dmin_mm","valid_confirm_s","first_half","before_continuous","cancel_before",
        "cancel_after","after_held","short_physical_pass","long_physical_pass","short_autonomous_pass",
        "long_autonomous_pass","short_hold_breaks","long_hold_breaks","end_s","route_lost","events","contact_ok","paired"]
    csv(f[f.medium=="O070"].reindex(columns=order),"methods")
    write(out/"done.json",dict(ok=True,blind=0,models=list(f.method.unique()),primary=MAIN,
        contact=int(f[f.method==MAIN].contact_ok.sum()),paired=int(f[f.method==MAIN].paired.sum()),
        cpu_error=f.prob_error.max(),choice=finished(root,"verdict")["choice"],
        probabilities=int(f.controls.sum()),physical_starts=len(set(state["stages"])&{"branches","main","late","candidate"})))


def figures():
    from plot_cobra_dense import render
    render(root,out)


def support_trace():
    t=Trace(stage(root,"branches"),"O070-TwoPacket")
    z=ref()
    episodes=[t,z,Trace(stage(r2,"main"),"O070-M11"),Trace(t.path,"O070-Early5")]
    rows=[]; checks=[]
    for tr in episodes:
        x=tr.x
        for i in range(133,142):
            j=i*100
            d=tr.d.iloc[i]
            for w,name in enumerate(a.WHEELS):
                rows.append(dict(id=tr.key,t=i/20,wheel=name,command=d.velocity,sent=d[name+"_sent"],
                    response=(j+1)*a.DT,ramp=x[j,w+23],omega=x[j,w+11],pi=x[j,w+39],
                    request=x[j,w+27],limited=x[j,w+31],applied=x[j,w+35],
                    load=x[j,w+19],position=tr.pos[j+1],yaw=tr.y[j]))
        for j in (129,135,136,137):
            step=j*100
            checks.append(dict(id=tr.key,t=j/20,applied=tr.d.applied[j],
                prev_decision=tr.d.decision[j-1],request=tr.d.request[j],pending=tr.d.queued[j],
                raw_prefix=h(x[:step]),rx=h(receiver_history(tr)[j]),
                wire_prefix=h(a.vec(tr.d,"sent")[:j])))
    csv(rows,"packet_response")
    csv(checks,"packet_prefix")
    data=[]
    for tr in (t,z):
        _,_,local,_=mechanics(tr,len(tr.x),"long")
        data.extend(local)
    csv(data,"pulse_contact")
    b1=[]
    for m in MEDIA:
        b=baseline(m)
        n=(a.geometry_limit(b.x) or len(b.x))
        b1.append(dict(id=b.key,front=b.front,rear=b.rear,contact=contact_gate(b.x[:n]),
                       **a.contact(b.x[:n,19:23]),**failures(b.x[:n])))
    csv(b1,"b1_contact")


if __name__=="__main__":
    configure(Path(sys.argv[1]),Path(sys.argv[3]))
    globals()[sys.argv[2]]()
