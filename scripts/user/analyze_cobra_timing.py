"""4F-1R2 analysis from the original receiver and physics records, never interpolated labels."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from run_cobra_timing import BAG, stage, read, digest, finished, write, registry
from cobra_flex.timing import MEDIA, EXTRA
from cobra_flex.first_brake import routes as previous_routes
from cobra_flex.first_policy import Net, features, windows, load_model
from analyze_cobra_first import Trace, failures, span_details, timing, invariance, suffix_value
import analyze_cobra_first as previous
import analyze_cobra_risk as a


def csv(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False,na_rep="NA")


def baseline(m="O070"):
    return Trace(start,m+"-B1")


def grid(k):
    if k==115:
        return Trace(stage(r1,"fill"),"O070-Ref115")
    return Trace(grid_dir,f"O070-G{k}")


def history():
    idx=read(BAG/"index.json")
    assert digest(r1/"state.json")==idx["state"]
    files={}
    for f,h in read(BAG/"manifest.json").items():
        assert digest(BAG/f)==h
    for k,r in idx["stages"].items():
        p=stage(r1,k)
        assert digest(p/"hashes.json")==r["sha256"]
        for f,h in read(p/"hashes.json").items():
            if k in ("fitB","fitC","playB","playC","release","fill","audit","prior"):
                files[str(p/f)]=h
    for f,h in read(stage(r1,"prior")/"inputs.json").items():
        if Path(f).parent in (grid_dir,start):
            files[f]=h
    for f,h in files.items():
        assert digest(Path(f))==h,f
    write(out/"inputs.json",files)
    b=baseline()
    np.testing.assert_allclose([b.front,b.rear],[5.6615,7.2195])
    previous.root,previous.prev,previous.cfg,previous.start=r1,night,read(r1/"preregistration.json"),start
    result=[]
    old=pd.read_csv(stage(r1,"audit")/"conditions.csv").set_index("id")
    for s,name in (("playB","CF-H"),("playC","CF-HC")):
        for r in previous_routes(s):
            if r.method not in (name,name+"-Z"):
                continue
            t,ref,row,extra=previous.replay(s,r)
            row.update(timing(t,ref),autonomous=not r.latch)
            span_details(t,row,extra)
            for key in ("first_request_s","send_s","full_dmin_mm","rear_center_s","confirm_s",
                        "release_decision_s","positive_s","short_hold_breaks","long_hold_breaks"):
                val=row.get(key)
                np.testing.assert_allclose(np.nan if val is None else val,old.at[r.key,key],atol=1.e-8,equal_nan=True)
            if r.material!="O070":
                assert row["requests"]==0 and row["zero_ticks"]==0
            row["pair_ok"]=bool(old.at[r.key,"pair_ok"])
            result.append(row)
    frame=pd.DataFrame(result).set_index("id",drop=False)
    auto=frame.loc["O070-CF-HC"]
    z=frame.loc["O070-CF-HC-Z"]
    np.testing.assert_allclose([auto.first_request_s,auto.send_s,auto.release_decision_s,auto.positive_s,
        auto.rear_center_s,z.full_dmin_mm,z.confirm_s,z.short_hold_breaks,z.long_hold_breaks],
        [5.95,6.,8.25,8.30,8.9555,112.466,9.0215,10,47],atol=.0005)
    assert round((auto.positive_s-auto.send_s)*20)==46
    assert not frame[frame.method=="CF-HC"][["pair_ok","contact_ok"]].any().any()
    csv(frame,"previous")
    ref=grid(115)
    v=ref.value(b)
    assert v["strict_hold"] and v["confirm_s"]==8.8535
    write(out/"done.json",dict(ok=True,verified=len(files),front=b.front,rear=b.rear,weight=idx["stages"]["fitC"]["weights"]))


def mechanics(t,limit,tag):
    k=int(t.k)
    x=t.x[:limit]
    pos=t.pos[:limit+1]
    exits=[]
    result=a.stopping(t.key,x,t.y,pos,k/20,limit,exits,tag)
    assert result["confirm_s"] is not None
    j=round(result["confirm_s"]/a.DT)-1
    post=x[j:]
    indices=np.unravel_index(abs(post[:,11:15]).argmax(),post[:,11:15].shape)
    peak=j+indices[0]
    stamp=exits[0]["first_s"] if exits else (peak+1)*a.DT
    near=round(stamp/a.DT)-1
    summary=dict(id=t.key,window=tag,send_s=k/20,end_s=limit*a.DT,**result,
        peak_wheel=a.WHEELS[indices[1]],post_peak=abs(x[peak,11+indices[1]]),
        post_wheel_peak_s=(peak+1)*a.DT,post_break_ms=1000*sum(v["duration_s"] for v in exits),
        post_max_speed=np.hypot(post[:,7:10]@a.TANGENT,post[:,8]).max(),
        post_max_yaw=abs(t.y[j:limit]).max(),post_saturated=(abs(post[:,27:31]-post[:,31:35])>1e-7).any(1).sum(),
        post_min_load=post[:,19:23].min(),upstream_initial=t.z[k*100,2:,0].min(),
        **a.contact(x[:,19:23]))
    per_wheel=[]
    for i,name in enumerate(a.WHEELS):
        per_wheel.append(dict(id=t.key,window=tag,send_s=k/20,wheel=name,peak_omega=abs(post[:,11+i]).max(),
            first_zero_pi=x[k*100,39+i],first_zero_torque=x[k*100,35+i],confirm_pi=x[j,39+i],
            min_load=post[:,19+i].min(),peak_request=abs(post[:,27+i]).max(),
            peak_torque=abs(post[:,35+i]).max(),pi_min=post[:,39+i].min(),pi_max=post[:,39+i].max(),
            sat_samples=(abs(post[:,27+i]-post[:,31+i])>1e-7).sum()))
    detail=[]
    for i in range(max(0,near-50),min(near+51,limit)):
        detail.append(dict(id=t.key,time=(i+1)*a.DT,window=tag,offset_ms=(i-near)*.5,
            anchor="first_break" if exits else "peak",speed=x[i,7:10]@a.TANGENT,
            yaw=t.y[i],pos=pos[i+1],**{f"{c}_{w}":x[i,start+j] for j,w in enumerate(a.WHEELS)
            for c,start in [("omega",11),("load",19),("request",27),("limited",31),("torque",35),("pi",39)]}))
    return summary,per_wheel,detail,exits


def rank_features(hist,kind):
    if kind!="filtered":
        return features(hist,kind)
    vals,keys=features(hist,"H","names")
    keep=[not k.startswith(("age","rxage","fresh","valid")) and not any(
        marker in k for marker in ("count","updates_min","span_min")) for k in keys]
    return vals[:,keep]


def rank_diagnosis(b,values):
    from torch import nn
    hist=windows(b.f)[114:144]
    ids=np.arange(len(hist))
    measured=np.asarray(values)
    pairs=[]; held=[]; neighbors=[]; summary=[]
    for kind in ("S","H","filtered","quality"):
        X=rank_features(hist,kind)
        distance=torch.cdist(X,X)/X.shape[1]**.5
        distance.fill_diagonal_(torch.inf)
        for i,j in enumerate(distance.argmin(1).tolist()):
            neighbors.append(dict(feature=kind,send=(i+115)/20,nearest=(j+115)/20,G=values[i],
                other=values[j],rmse=distance[i,j].item(),conflict=values[i]!=values[j]))
        for group in [-1,0,1,2,3,4,5]:
            test=ids if group<0 else ids[ids//5==group]
            train=ids if group<0 else ids[ids//5!=group]
            purged=train[np.min(abs(train[:,None]-test),axis=1)>=40] if group>=0 else []
            select=np.isin(ids[:-1],train)&np.isin(ids[1:],train)&(np.diff(measured)!=0)
            sign=torch.as_tensor(np.sign(np.diff(measured)[select]))
            torch.manual_seed(42)
            net=nn.Sequential(nn.Linear(X.shape[1],64),nn.Tanh(),nn.Linear(64,64),
                              nn.Tanh(),nn.Linear(64,1)).double()
            opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
            for _ in range(300):
                score=net(X).flatten()
                loss=torch.nn.functional.softplus(-sign*score.diff()[select]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            pred=net(X).detach().numpy().ravel()
            torch.save(net.state_dict(),out/f"rank_{kind}_{group}.pt")
            check=[]
            for i in test[:-1]:
                delta=values[i+1]-values[i]
                correct=bool(delta*(pred[i+1]-pred[i])>0) if delta else None
                if delta:
                    check.append(correct)
                pairs.append(dict(feature=kind,fold=group,send=(115+i)/20,next_send=(116+i)/20,
                    left=values[i],right=values[i+1],left_score=pred[i],right_score=pred[i+1],
                    correct=correct,rmse=distance[i,i+1].item()))
            held.append(dict(feature=kind,fold=group,n_train=len(train),n_train_pairs=len(sign),
                  n_test=len(test),n_after_purge=len(purged) if group>=0 else None,
                  untied=len(check),correct=sum(check)))
        for label,is_fit in [("fit",True),("blocked",False)]:
            used=[r for r in held if r["feature"]==kind and (r["fold"]<0)==is_fit]
            summary.append(dict(feature=kind,scope=label,correct=sum(z["correct"] for z in used),
                           n=sum(z["untied"] for z in used),independent=0,
                           conflicts=sum(z["conflict"] for z in neighbors if z["feature"]==kind)))
    csv(pairs,"ranking")
    csv(held,"folds")
    csv(neighbors,"neighbors")
    csv(summary,"rank_summary")


def signals():
    base=baseline()
    lt=Trace(stage(root,"long"),"O070-Long115")
    ref=grid(115)
    assert lt.k==115 and len(lt.x)==71500 and lt.d.applied.iloc[115:].all()
    lt.prefix(ref,len(ref.d))
    for field in ("queued","request","decision","velocity"):
        np.testing.assert_array_equal(ref.d[field],lt.d[field][:len(ref.d)])
    assert len(lt.f)==715 and lt.d.decision.idxmax()==114
    short=lt.value(base)
    np.testing.assert_allclose([short["confirm_s"],short["dmin_mm"]],[8.8535,136.533],atol=.0005)
    reference=pd.read_csv(stage(r1,"fitB")/"consequences.csv")
    cases=[]; wheels=[]; near=[]; breaks=[]
    for k in range(115,146):
        t=lt if k==145 else grid(k)
        if k!=145:
            value=t.value(base)
            assert value["G"]==reference.G.iat[k-115]
            np.testing.assert_allclose(value["dmin_mm"],reference.dmin_mm.iat[k-115])
        r,w,z,e=mechanics(t,len(t.x),"long" if k==145 else "short")
        if k!=145:
            r.update(G=value["G"],decision_s=(k-1)/20)
        cases.append(r)
        wheels.extend(w)
        near.extend(z)
        breaks.extend(e)
    table=pd.DataFrame(cases[:30])
    assert (table.dmin_mm>0).sum()==28
    assert table[table.strict_hold].send_s.tolist()==[5.75,6.45,6.65,6.85,6.9]
    csv(cases,"mechanics")
    csv(wheels,"wheel_summary")
    csv(near,"local")
    csv(breaks,"interruptions")
    csv([dict(success=t,neighbor=t+offset/20,valid=115<=round(t*20)+offset<=144,
        neighbor_pass=table.strict_hold.iloc[round(t*20)-115+offset] if 115<=round(t*20)+offset<=144 else None)
        for t in table[table.strict_hold].send_s for offset in (-1,1)],"adjacent")
    data=[]
    for m in MEDIA:
        b=baseline(m)
        for i in range(100,146):
            d=b.d.iloc[i]
            for w in a.WHEELS:
                data.append(dict(medium=m,wheel=w,t=i/20,front=b.front,imu_ax=d.imu_ax,imu_yaw=d.imu_yaw,
                    w=d[w+"_encoder_rad_s"],sample=d[w+"_sample_time_s"],received=d[w+"_receive_time_s"],
                    fresh=d[w+"_fresh"],after=d[w+"_sample_time_s"]>b.front,age=d[w+"_age_s"],
                    equal_to_oil=bool(np.array_equal(b.f[i],base.f[i])),
                    window_equal=np.array_equal(b.f[i-39:i+1],base.f[i-39:i+1])))
    csv(data,"available")
    rank_diagnosis(base,reference.G.values)
    write(out/"done.json",dict(ok=True,short_identical=True,hold_long=cases[-1]))


def training_data():
    rows=pd.read_csv(stage(r1,"fitB")/"consequences.csv")
    assert rows.tick.tolist()==list(range(114,144))
    samples={}
    for m in MEDIA:
        b=baseline(m)
        limit=int(np.ceil(b.rear*20)) if m=="O070" else len(b.f)
        g=np.full(limit,-1.)
        if m=="O070":
            g[rows.tick]=rows.G
        samples[m]=(windows(b.f[:limit])[60:],torch.tensor(g[60:]))
    return samples


def measured_pairs(extra=False):
    from cobra_flex.first_brake import RELEASE,LAGS
    from cobra_flex.timing_loss import retained
    records=[]; signals=[]
    for send in ((120,) if extra else RELEASE):
        z=grid(send)
        for delay in (EXTRA if extra else LAGS):
            k=send+delay
            p=stage(root if extra else r1,"release")
            name=f"Open{delay}" if extra else f"Release{send}_{delay}"
            r=Trace(p,"O070-"+name)
            assert len(r.x)==len(z.x)==(send+120)*100 and not r.d.edge.any()
            np.testing.assert_array_equal(np.flatnonzero(r.d.applied),np.arange(send,k+1))
            r.prefix(z,k+1)
            j=(k+1)*100
            keep=suffix_value(z,send,j)
            release=suffix_value(r,send,j)
            valid=retained(z.x[:j,5:7]) and not (z.z[:j,2:,1]>.01).any()
            signals.append(windows(z.f)[k])
            records.append(dict(send=send/20,offset=delay/20,decision_s=k/20,effect_s=(k+1)/20,
                keep=keep["U"],release=release["U"],delta=keep["U"]-release["U"],valid=valid,
                keep_margin=keep["margin"],release_margin=release["margin"],
                keep_confirm=keep["confirm"],release_confirm=release["confirm"],
                keep_back=keep["rollback"],release_back=release["rollback"]))
    frame=pd.DataFrame(records)
    if not extra:
        old=pd.read_csv(stage(r1,"fitC")/"pair_response.csv")
        np.testing.assert_allclose(frame.delta,old.delta,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(np.stack(signals),np.load(stage(r1,"fitC")/"pair_windows.npy"))
        assert frame.valid.all()
    return frame,np.stack(signals)


def gradient(net,loss):
    v=torch.autograd.grad(loss,list(net.parameters()),retain_graph=True)
    return torch.cat([q.flatten() for q in v])


def pair_diagnostics(net,normal,raw,logits,delta,costs,metadata,name,epoch):
    from cobra_flex.timing_loss import comparison,pair_cost
    normal_grad=gradient(net,normal)
    rows=[]
    for i,meta in enumerate(metadata.to_dict("records")):
        term=costs[i]
        dl,du=torch.autograd.grad(term,(logits,raw),retain_graph=True)
        grad=gradient(net,.5*term/len(costs))
        cosine=torch.nn.functional.cosine_similarity(grad,normal_grad,dim=0)
        prob=logits[i].sigmoid()
        v=dict(**meta,method=name,epoch=epoch,p=prob.item(),loss=term.item(),
               bounded=logits[i].item(),raw=raw[i].item(),slope_clip=1-(logits[i].item()/10)**2,
               slope_sigmoid=(prob*(1-prob)).item(),d_bounded=dl[i].item(),d_raw=du[i].item(),
               weighted_gradient_norm=grad.norm().item(),normal_gradient_norm=normal_grad.norm().item(),
               dot_normal=(grad@normal_grad).item(),cos_normal=cosine.item(),
               log_gradient=(prob-int(delta[i]>0)).item()*abs(delta[i].item()),
               probability_gradient=-delta[i].item()*(prob*(1-prob)).item())
        rows.append(v)
        print(name,epoch,meta["send"],meta["offset"],"p,delta,L,dL/dz,dL/du",
              *(round(v[k],9) for k in ("p","delta","loss","d_bounded","d_raw")))
    return rows


def optimize(name,kind,samples,aux,logpref,init=None,pair=None):
    from cobra_flex.timing_loss import route_loss,pair_cost
    torch.manual_seed(42)
    net=Net(kind) if init is None else load_model(*init).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.003 if init is None else .001,weight_decay=.001)
    rounds=300 if init is None else 200
    X=torch.cat([features(x,kind) for x,g in samples.values()])
    sizes=[len(g) for x,g in samples.values()]
    if pair is not None:
        meta,hist=pair
        delta=torch.tensor(meta.delta.values,dtype=torch.double)
        px=features(hist,kind)
    logs=[]; dist=[]; details=[]
    for epoch in range(rounds+1):
        losses=[]; metrics={}
        for (m,(_,g)),logits in zip(samples.items(),net(X).split(sizes)):
            empty=-1 if m=="O070" else 1
            loss,j,surv,mass,diff,extra=route_loss(logits,g,empty,aux)
            losses.append(loss)
            metrics[m+"_J"]=j.item()
            metrics[m+"_aux"]=extra.item()
            if epoch in (0,rounds):
                p=logits.detach().sigmoid().numpy()
                for i,v in enumerate(p):
                    k=i+60
                    dist.append(dict(method=name,epoch=epoch,medium=m,tick=k,decide=k/20,send=(k+1)/20,
                        source="measured" if m=="O070" and 114<=k<=143 else "logical",
                        G=g[i].item(),V=(g[i]-diff[i]).item(),delta=diff[i].item(),
                        aux_weight=abs(diff[i].item()) if aux else 0.,p=v,survival=surv[i].item(),
                        mass=mass[i].item(),no_request=surv[-1].item(),terminal=empty))
        objective=torch.stack(losses).mean()
        if pair is not None:
            raw=net.layers(px).flatten()
            logit=10*torch.tanh(raw/10)
            costs=pair_cost(logit,delta,logpref)
            objective=objective+.5*costs.mean()
            metrics["pair_cost"]=costs.mean().item()
            if epoch in (0,rounds):
                details+=pair_diagnostics(net,(losses[0]+losses[1])/3,raw,logit,delta,costs,meta,name,epoch)
        opt.zero_grad(set_to_none=True)
        objective.backward()
        norm=sum(p.grad.square().sum() for p in net.parameters()).sqrt()
        assert torch.isfinite(norm) and torch.isfinite(objective)
        logs.append(dict(epoch=epoch,objective=objective.item(),grad=norm.item(),**metrics))
        if epoch<rounds:
            opt.step()
    torch.save(dict(kind=kind,actor=net.state_dict(),epoch=rounds,optimizer=opt.state_dict()),out/(name+".pt"))
    csv(dist,name+"_distribution")
    csv(logs,name+"_learning")
    return net.eval(),details


def trajectory_predictions(models):
    from cobra_flex.timing_loss import eligible
    summary=[]; longrows=[]
    for m in MEDIA:
        b=baseline(m)
        for name,net in models.items():
            p=net.prob(windows(b.f))
            k=next(iter(np.flatnonzero((p>.5)&(b.d.ref.values>0))),None)
            summary.append(dict(method=name,medium=m,first_decision=k/20 if k is not None else None,
                first_send=(k+1)/20 if k is not None else None,timely=m=="O070" and eligible(b.front,b.rear,k),
                wait_peak=max(p[:60]),startup_peak=max(p[60:80]),peak=max(p[60:]),before_front=max(p[60:114])))
    for tick in (115,128,129,130,133,137,138):
        z=Trace(stage(root,"long"),"O070-Long115") if tick==115 else Trace(start,f"O070-L{tick}")
        block=windows(z.f)[tick:]
        data=pd.DataFrame(dict(ref_send=tick/20,offset=np.arange(len(block))/20))
        for name,net in models.items():
            data[name]=net.prob(block)
        longrows.append(data)
    csv(pd.concat(longrows,ignore_index=True),"reference_prob")
    csv(summary,"b1_decisions")
    return [r["method"] for r in summary if r["timely"]]


def learn():
    samples=training_data()
    pair=measured_pairs()
    csv(pair[0].assign(always_continue=True,always_correct=pair[0].delta>0),"pairs")
    models={}; details=[]
    for name,aux,lp,kind,init in [
        ("M00",False,False,"H",(stage(r1,"fitB"),"CF-H")),
        ("M01",False,True,"H",(stage(r1,"fitB"),"CF-H")),
        ("FirstR2",True,False,"H",None),
        ("M10-R2",True,False,"H",(out,"FirstR2")),
        ("M11",True,True,"H",(out,"FirstR2")),
        ("FirstS",True,False,"S",None),
        ("S11",True,True,"S",(out,"FirstS"))]:
        model,decision=optimize(name,kind,samples,aux,lp,init,pair if init else None)
        models[name]=model
        details+=decision
    old=load_model(stage(r1,"fitC"),"CF-HC")
    error=max((a-b).abs().max().item() for a,b in zip(models["M00"].parameters(),old.parameters()))
    assert error<1e-10,error
    csv(details,"gradients")
    timely=trajectory_predictions(models)
    write(out/"done.json",dict(ok=True,timely=timely,m00_error=error))


def replay(s,r):
    import verify_cobra_night as verify
    from cobra_flex.first_policy import windows,load_model
    from cobra_flex.night import median_alert
    from analyze_cobra_night import features
    p=stage(root,s)
    tr=Trace(p,r.key)
    d=tr.d
    base=baseline(r.material)
    tr.prefix(base,tr.k if tr.k is not None else min(len(base.d),len(d)))
    assert tr.rt["full_config_equal"] and tr.rt["source"]["usd_sha256"]==read(root/"preregistration.json")["usd_sha256"]
    for key in ("timing","clock","geometry","joint_ids","body_ids","actuator","iq_valid"):
        assert tr.rt[key]==base.rt[key]
    def mats(t):
        top=t.init["roots"][t.i]+"/"
        return {k[len(top):]:v for k,v in t.rt["materials_min"].items() if k.startswith(top)}
    assert len(mats(tr))==7 and mats(tr)==mats(base)
    assert np.isfinite(tr.settle).all() and tr.settle.shape==(2000,43)
    np.testing.assert_array_equal(d.queued,d.applied)
    assert d.forced.sum()==int(r.force>=0)
    assert not d.applied.iloc[:61].any()
    err=None
    if r.network:
        src="refit" if r.network=="M11plus" else "learn"
        net=load_model(stage(root,src),r.network)
        probs=net.prob(windows(tr.f))
        err=max(abs(d.prob-probs))
        assert err<2e-5
        assert np.array_equal(d.decision,[r.decision(i,v) for i,v in enumerate(probs)])
    else:
        assert np.array_equal(d.decision,[r.decision(i,None) for i in range(len(d))])
    # Reconstruct old descriptive fields strictly offline for the common audited evaluator.
    q=d.copy()
    f=features(d)
    threshold=finished(night,"history")["threshold"]
    q["score"]=f.axle
    q["r1"],q["rh"]=f.R1,f.RH
    q["m10"]=f.m10
    q["m10_alarm"]=[median_alert(z,threshold) for z in f.to_dict("records")]
    extra={k:[] for k in ("windows","breaks","samples","support","geometry","gaps","progress","near")}
    if r.force>=0 or r.begin>=0:
        # These rows are not threshold decisions. Audit the actual wire and previous request directly.
        a.check(q,tr.x,tr.settle,tr.origin,r.method,tr.rt)
        assert np.isfinite(tr.x).all() and np.isfinite(tr.z).all() and np.isfinite(tr.y).all()
        return tr,base,dict(id=r.key,n=len(tr.x),prob_error=err,manual=True),extra
    summary,x,frames=verify.evaluate_one(r.key,r.method,r.material,tr.x,tr.z,tr.y,q,tr.settle,tr.init,
                                         tr.i,tr.rt,extra,r,threshold)
    assert np.array_equal(frames,tr.f)
    reports=read(p/"reports.json")[r.key]
    rising=np.flatnonzero(np.diff(np.r_[0,d.request])==1)
    assert len(reports)==len(rising)
    for ev,j in zip(reports,rising):
        assert ev["replan_requested"] and ev["stop_requested"] and abs(ev["monotonic_s"]-j/20)<1.e-9
        np.testing.assert_allclose(ev["age_s"],tr.f[j,3:-1:5]*.2)
    summary.update(prob_error=err,manual=False,events=len(reports))
    return tr,base,summary,extra


def assess(steps):
    from analyze_cobra_first import PACKAGE,contact_gate
    state=read(root/"state.json")
    raw_manifest={}
    for name,v in state["stages"].items():
        folder=stage(root,name)
        assert digest(folder/"hashes.json")==v["seal"]
        for rel,h in read(folder/"hashes.json").items():
            assert digest(folder/rel)==h
            raw_manifest[str(folder/rel)]=h
    write(out/"raw_index.json",raw_manifest)
    oldrows=pd.read_csv(PACKAGE/"case_data/conditions.csv").set_index("id")
    rows=[]; all_extra={}; reports=[]; tests=[]
    for s in steps:
        if s not in state["stages"]:
            continue
        for r in registry(root,s):
            tr,b,row,extra=replay(s,r)
            if r.network:
                from cobra_flex.first_policy import load_model
                source="refit" if r.network=="M11plus" else "learn"
                tests.append(invariance(tr,load_model(stage(root,source),r.network)))
            d=tr.d
            key=r.key
            ref=oldrows.loc[b.key]
            row.update(timing(tr,b))
            row["timely"]=bool(tr.k and tr.front is not None and tr.front<=(tr.k-1)/20
                and all(v is not None and (tr.rear is None or v<tr.rear)
                        for v in (tr.k/20,row["ramp"],row["torque"],row["slower_s"])))
            row.update(stage=s,method=r.method,medium=r.material,base=b.key,latch=r.latch,
                autonomous=not r.latch and not row["manual"],base_qualified=bool(ref.qualified),
                base_contact=bool(ref.contact_ok),end_s=row["n"]*a.DT,raw_prefix=True,
                prefix_ticks=tr.k if tr.k is not None else min(len(d),len(b.d)),
                first_request_s=a.onset(d.request>0),send_s=tr.k/20 if tr.k else None,
                first_center_s=tr.front,rear_center_s=tr.rear,wait_peak=d.prob.iloc[:60].max(),
                peak=d.prob.iloc[60:].max(),first_height_m=tr.settle[0,2],
                initial_z_m=tr.settle[-1,2],initial_pi_max=abs(tr.settle[-1,39:43]).max(),
                forced_packets=d.forced.sum(),first_packet_code=d.M1.iloc[tr.k] if tr.k else None)
            n=row["n"]
            if row["manual"]:
                edge=a.geometry_limit(tr.x)
                if edge:
                    row["n"]=n=min(edge,n)
                row.update(route_lost=bool(d.edge.any()),end_s=n*a.DT,requests=d.request.sum(),
                        contact_ok=contact_gate(tr.x[:n]),full_dmin_mm=a.clearance(tr.x[:n]).min(),
                        zero_ticks=int(d.applied.sum()),**a.contact_stats(key,tr.x[:n],extra["gaps"]))
            else:
                for key0 in ("exit_s","deficit30_m","sustained_s","max_y"):
                    if pd.notna(row[key0]) and pd.notna(ref[key0]):
                        row["delta_"+key0]=row[key0]-ref[key0]
                if r.material in ("D","O080"):
                    row["normal_pass"]=bool(row["all_exited"] and not row["route_lost"] and not row["requests"]
                        and not row["zero_ticks"] and row["near_count"]<=ref.near_count)
            row.update(failures(tr.x[:n]))
            assert row["contact_ok"]==contact_gate(tr.x[:n])==("fail_wheel" not in row)
            if r.latch:
                same=Trace(stage(root,s),key[:-2])
                assert tr.k==same.k
                end=min(len(d),len(same.d))
                split=np.flatnonzero(d.applied.values[:end]!=same.d.applied.values[:end])
                common=int(split[0]) if len(split) else end
                tr.prefix(same,common)
                for field in ("queued","request","decision"):
                    np.testing.assert_array_equal(d[field][:common],same.d[field][:common])
                np.testing.assert_allclose(d.prob[:common],same.d.prob[:common],atol=1e-12)
                row["Z_common_s"]=common/20
                if tr.k:
                    assert d.applied.iloc[tr.k:].all()
            events=read(tr.path/"reports.json")[key]
            row["events"]=len(events)
            for event in events:
                reports.append(dict(id=key,**event))
            span_details(tr,row,extra)
            if pd.isna(row.get("confirm_s")):
                row["hold_breaks"]=None
            for kind,data in extra.items():
                all_extra.setdefault(kind,[]).extend(data)
            if tr.k:
                row["prior_rear_lead_s"]=b.rear-tr.k/20 if b.rear else None
                row["sensor_cutoff_s"]=(tr.k-1)/20
                row["last_sample_s"]=a.vec(d,"sample_time_s")[tr.k-1].max()
                row["last_rx_s"]=a.vec(d,"receive_time_s")[tr.k-1].max()
                row["rear_mixed_s"]=a.onset(((tr.z[:n,2:,1]>.01)&(tr.z[:n,2:,0]>.01)).any(1),1,a.DT)
                # The timed G series has B1 history. B0 is checked against O070-B0 by replay().
                if r.material=="O070" and not r.direct:
                    if 115<=tr.k<=144:
                        same=grid(tr.k)
                        end=min(len(same.d),len(d),round(row["zero_end_s"]*20) if row["zero_end_s"] else 9999)
                        tr.prefix(same,end)
                        row["reference_same_until_s"]=end/20
                j=tr.k*100
                row["positive_before_brake"]=int((d.velocity.iloc[:tr.k]>0).sum())
                row["front_after_send_mm"]=1000*(tr.pos[j:n+1].max()-tr.pos[j])
                row["rear_upstream_first"]=bool((tr.z[j,2:,0]>.01).all())
                for label,when in (("decide",(tr.k-1)/20),("send",tr.k/20),("effect",row["slower_s"])):
                    if when is not None:
                        ix=round(when/a.DT)-1
                        row[label+"_margin_mm"]=1000*(.30-float(tr.x[ix,5:7].max()))
                        for wi,w in enumerate(("RL","RR")):
                            row[label+"_"+w+"_up_N"]=tr.z[ix,wi+2,0]
                if tr.rear is not None:
                    row["own_rear_lead_s"]=tr.rear-tr.k/20
                row["first_train"]=round(20*(row["zero_end_s"] or len(d)/20))-tr.k
                row["report_before_rear"]=bool(events and (tr.rear is None or events[0]["monotonic_s"]<tr.rear))
            rows.append(row)
            print(key,row.get("send_s"),row.get("short_hold_status"),row["contact_ok"])

    for k,values in all_extra.items():
        if values:
            csv(values,k)
    csv(reports,"reports")
    csv(tests,"invariance")
    df=pd.DataFrame(rows).set_index("id",drop=False)
    df["qualified"]=[bool(r.contact_ok and not r.route_lost and "D-"+r.method in df.index
        and df.loc["D-"+r.method,"dry_ok"]==True) for r in df.itertuples()]
    df["pair_ok"]=df.qualified & df.base_qualified
    csv(df,"conditions")
    return df


def predict_extra():
    net=load_model(stage(root,"learn"),"M11")
    z=grid(120)
    p=net.prob(windows(z.f))
    return pd.DataFrame([dict(offset=k/20,decision_s=(120+k)/20,effect_s=(121+k)/20,
                             p=p[120+k],prefer_continue=p[120+k]>.5) for k in EXTRA])


def classify():
    from cobra_flex.timing_loss import supplement
    df=assess(["main"])
    m=df.loc["O070-M11"]
    clean=bool(df.loc[["D-M11","O080-M11"],"normal_pass"].all())
    release=m.get("release_decision_s")
    confirm=m.get("short_confirm_s")
    allow=supplement(clean,m.timely,None if pd.isna(release) else release,None if pd.isna(confirm) else confirm)
    if allow:
        csv(predict_extra(),"sealed")
    write(out/"done.json",dict(ok=True,supplement=allow,clean=clean,timely=bool(m.timely),
        frozen=digest(stage(root,"learn")/"M11.pt")))


def predict():
    frozen=stage(root,"classify")
    assert read(frozen/"done.json")["frozen"]==digest(stage(root,"learn")/"M11.pt")
    predictions=pd.read_csv(frozen/"sealed.csv")
    pd.testing.assert_frame_equal(predictions,predict_extra())
    f,_=measured_pairs(True)
    assert f.effect_s.iat[1]==8.30
    frame=f.merge(predictions,on=["offset","decision_s","effect_s"],validate="one_to_one")
    assert len(frame)==len(EXTRA)
    frame["correct"]=(frame.prefer_continue==(frame.delta>0)).where(frame.delta!=0)
    csv(frame,"extra_pairs")
    write(out/"done.json",dict(ok=True,valid=int(frame.valid.sum())))


def refit():
    f,x=measured_pairs()
    g,y=measured_pairs(True)
    pairs=pd.concat([f,g[g.valid]],ignore_index=True),np.concatenate([x,y[g.valid]])
    assert len(pairs[0])==16+finished(root,"predict")["valid"]
    model,details=optimize("M11plus","H",training_data(),True,True,(stage(root,"learn"),"FirstR2"),pairs)
    csv(details,"gradients")
    csv(pairs[0],"pairs")
    timely=trajectory_predictions({"M11plus":model})
    write(out/"done.json",dict(ok=True,timely=timely))


def distribution_audit(stages):
    rows=[]; fit=[]; tails=[]
    for s in stages:
        folder=stage(root,s)
        for path in sorted(folder.glob("*_distribution.csv")):
            for (name,epoch,medium),g in pd.read_csv(path).groupby(["method","epoch","medium"]):
                mass=g.mass.sum()+g.no_request.iat[0]
                assert abs(mass-1)<1.e-10 and g.no_request.nunique()==1
                choose=g[g.p>.5]
                q=choose.iloc[0] if len(choose) else None
                rows.append(dict(method=name,epoch=epoch,medium=medium,total=mass,empty=g.no_request.iat[0],
                    deterministic_s=q.send if q is not None else None,chosen_G=q.G if q is not None else None,
                    peak_s=g.loc[g.mass.idxmax(),"send"],max_mass=g.mass.max(),
                    graded_mass=(g.mass*g.G).sum(),J=(g.mass*g.G).sum()+g.terminal.iat[0]*g.no_request.iat[0],
                    mass_6=g.loc[g.send==6,"mass"].sum(),strict_mass=g.loc[g.G==1,"mass"].sum()))
        f=pd.read_csv(folder/"gradients.csv")
        for (name,epoch,offset),g in f.groupby(["method","epoch","offset"]):
            fit.append(dict(method=name,epoch=epoch,offset=offset,n=len(g),correct=((g.p>.5)==(g.delta>0)).sum(),
                min_p=g.p.min(),max_p=g.p.max(),min_clip=g.slope_clip.min(),mean_abs_d=g.d_raw.abs().mean(),
                mean_cos=g.cos_normal.mean(),normal_conflicts=(g.cos_normal<0).sum()))
        h=pd.read_csv(folder/"reference_prob.csv")
        for name in h.columns[2:]:
            for send,g in h.groupby("ref_send"):
                for start_s in (0.,2.,6.):
                    portion=g[g.offset>=start_s]
                    wrong=portion[portion[name]<=.5]
                    tails.append(dict(method=name,send=send,from_offset=start_s,available=len(portion),
                        minimum=portion[name].min(),max_p=portion[name].max(),release_ticks=len(wrong),
                        first_false_s=send+wrong.offset.min(),continue_fraction=1-len(wrong)/len(portion)))
    csv(rows,"survival")
    csv(fit,"pair_fit")
    csv(tails,"forced_replay")


def receiver_history(tr):
    # The CSV writer serializes float32 IMU scalars before the per-frame SI scaling.
    d=pd.read_csv(tr.path/(tr.key+".csv"),float_precision="round_trip",
                  dtype={"imu_ax":np.float32,"imu_yaw":np.float32})
    return windows(a.reconstruct(d))


def closest_checks(frame):
    # Comparisons only, never used for inference, training, thresholds or model selection.
    base=[(m,windows(baseline(m).f)) for m in ("D","O080")]
    near=[]; releases=[]; feedback=[]; checks=[]
    for r in frame.itertuples():
        if r.manual:
            continue
        model=r.method.removesuffix("-Z")
        old=model=="M00"
        tr=Trace(stage(r1 if old else root,r.stage),r.id)
        net=load_model(stage(root,"refit" if model=="M11plus" else "learn"),model)
        p=net.prob(receiver_history(tr))
        err=abs(p-tr.d.prob).max()
        assert err<1.e-9,(tr.key,err)
        np.testing.assert_array_equal(p>.5,tr.d.decision)
        checks.append(dict(id=tr.key,frames=len(p),error=err,legacy_csv_error=abs(net.prob(windows(tr.f))-tr.d.prob).max(),
                           changed_decisions=0))
        if not r.autonomous or r.medium!="O070" or pd.isna(r.send_s):
            continue
        k=tr.k
        j0=k+39
        for j in range(k-1,min(k+122,len(p))):
            feedback.append(dict(method=r.method,t=j/20,relative=(j-k)/20,p=p[j],request=tr.d.request[j],
                applied=tr.d.applied[j],v=tr.d.velocity[j],history_first=(j-39)/20))
        for j in np.flatnonzero(np.diff(tr.d.request.values)<0)+1:
            releases.append(dict(method=r.method,t=j/20,offset=(j-k)/20,p=p[j],last_p=p[j-1],
                oldest=(j-39)/20,first_decision_gone_s=j0/20,first_out=bool(j>=j0),
                next_positive=bool(j+1<len(p) and tr.d.velocity[j+1]>0)))
        targets=[("first_release",tr,k0) for k0 in np.flatnonzero(np.diff(tr.d.request.values)<0)[:1]+1]
        targets += [("pair_"+str(s0),grid(s0),s0+80) for s0 in (122,129,133,137)]
        for label,t,j in targets:
            h=windows(t.f)[j:j+1]
            x=features(h,net.kind)
            for m,y in base:
                for l,lo,hi in (("wait",0,60),("start",60,80),("slow",80,149),("fast",149,len(y))):
                    cand=y[lo:hi]
                    rmse=(features(cand,net.kind)-x).square().mean(dim=1).sqrt()
                    i=rmse.argmin().item()
                    near.append(dict(method=r.method,label=label,t=j/20,p=net.prob(h)[0],normal=m,phase=l,
                        nearest_s=(i+lo)/20,rmse=rmse[i].item(),normal_p=net.prob(cand[i:i+1])[0]))
    csv(checks,"precision")
    csv(near,"closest")
    csv(releases,"releases")
    csv(feedback,"response")


def compare_methods(new):
    base_rows=pd.read_csv(previous.PACKAGE/"case_data/conditions.csv")
    base_rows=base_rows[(base_rows.method=="B1") & base_rows.medium.isin(MEDIA)].copy()
    old=pd.read_csv(stage(r1,"audit")/"conditions.csv")
    old=old[(old.stage=="playC") & old.method.isin(["CF-HC","CF-HC-Z"])].copy()
    assert len(old)==4 and len(base_rows)==3
    old["method"]=old.method.str.replace("CF-HC","M00")
    old["first_train"]=((old.zero_end_s.fillna(old.end_s)-old.send_s)*20).round()
    old["report_before_rear"]=(old.events>0)&(old.rear_center_s.isna()|(old.first_request_s<old.rear_center_s))
    frame=pd.concat([old,new.reset_index(drop=True)],ignore_index=True)
    closest_checks(frame)
    contact_b={}
    for m in MEDIA:
        b=baseline(m)
        f=failures(b.x[:int(base_rows.loc[base_rows.medium==m,"n"].iat[0])])
        contact_b[m]=f.get("first_contact_failure_s")
        assert bool(f)!=bool(base_rows.loc[base_rows.medium==m,"contact_ok"].iat[0])
    frame["b1_contact_failure_s"]=frame.medium.map(contact_b)
    for h in ("short","long"):
        frame.loc[frame[h+"_confirm_s"].isna(),h+"_hold_breaks"]=np.nan
    cols=("id stage method medium autonomous latch first_center_s first_request_s send_s ramp torque slower_s "
          "rear_center_s own_rear_lead_s prior_rear_lead_s full_dmin_mm margin_rl_mm margin_rr_mm "
          "first_train zero_ticks release_decision_s positive_s Z_common_s "
          "short_confirm_s short_complete short_hold_status short_hold_breaks short_physical_pass short_autonomous_pass "
          "long_confirm_s long_complete long_hold_status long_hold_breaks long_physical_pass long_autonomous_pass "
          "events report_before_rear requests waiting_alerts wait_peak timely route_lost end_s normal_pass "
          "near_count exit_s deficit30_m sustained_s delta_exit_s delta_deficit30_m contact_ok first_contact_failure_s "
          "base_contact b1_contact_failure_s qualified base_qualified pair_ok").split()
    table=frame[cols].copy()
    base_rows["first_contact_failure_s"]=base_rows.medium.map(contact_b)
    csv(pd.concat([table,base_rows.reindex(columns=cols)],ignore_index=True),"comparison")
    reasons=[]
    for r in frame.itertuples():
        reasons.append(dict(id=r.id,normal_pass=r.normal_pass,source="diagnostic" if r.latch or r.manual else "policy",
            normal_false_request=r.medium!="O070" and r.requests>0,
            premature_release=r.medium=="O070" and pd.notna(r.release_decision_s) and not r.latch and (
                pd.isna(r.short_confirm_s) or r.release_decision_s<r.short_confirm_s),
            rear_crossing=r.medium=="O070" and r.full_dmin_mm<=0,
            truncated=bool(r.route_lost),no_confirmation=r.medium=="O070" and pd.isna(r.short_confirm_s),
            broken_long=r.long_hold_status=="broken",bad_contact=not r.contact_ok,bad_base=not r.base_contact,
            paired=r.pair_ok,blind=False))
    csv(reasons,"reasons")
    summary=[]
    for name,g in frame[frame.autonomous].groupby("method"):
        assert set(g.medium)==set(MEDIA)
        q=g[g.medium=="O070"].iloc[0]
        z=frame[(frame.method==name+"-Z") & (frame.medium=="O070")]
        summary.append(dict(method=name,pass_normal=g[g.medium!="O070"].normal_pass.sum(),
            first_s=q.send_s,first_train=q.first_train,first_resume_s=q.positive_s,
            rear_s=q.rear_center_s,margin_mm=q.full_dmin_mm,short=q.short_autonomous_pass,
            long=q.long_autonomous_pass,contact=g.contact_ok.sum(),paired=g.pair_ok.sum(),
            z_margin_mm=z.full_dmin_mm.iat[0] if len(z) else None,z_short=z.short_physical_pass.iat[0] if len(z) else None,
            z_long=z.long_physical_pass.iat[0] if len(z) else None,blind=0))
    csv(summary,"methods")


def audit():
    df=assess(["long","main","comparisons","release","enhanced"])
    state=read(root/"state.json")
    distribution_audit([s for s in ("learn","refit") if s in state["stages"]])
    compare_methods(df)
    sensitivity()
    confirm=pd.read_csv(stage(root,"classify")/"conditions.csv").set_index("id")
    for col in ("full_dmin_mm","send_s","long_hold_breaks","zero_ticks","end_s"):
        np.testing.assert_allclose(df.loc[confirm.index,col].to_numpy(float),confirm[col],equal_nan=True)
    support=[]; clocks=[]; details=[]; spans=[]
    for row in df.itertuples():
        tr=Trace(stage(root,row.stage),row.id)
        reports=read(tr.path/"reports.json")[row.id]
        if row.autonomous or row.latch:
            for i,event in enumerate(reports):
                j=round(event["monotonic_s"]*20)
                assert event["sequence"]==i+1 and event["action"]=="stop"
                np.testing.assert_array_equal(event["valid"],tr.f[j,5:-1:5])
                np.testing.assert_array_equal(event["fresh"],tr.f[j,6:-1:5])
        for ix,w in enumerate(("RL","RR")):
            z=tr.z[:row.n,2+ix]>.01
            support.append(dict(id=row.id,wheel=w,margin=1000*(.30-tr.x[:row.n,5+ix].astype(float).max()),
                touch_s=a.onset(z[:,1],1,a.DT),mixed_s=a.onset(z[:,0]&z[:,1],1,a.DT),
                no_load_fraction=(~z.any(axis=1)).mean(),upstream_fraction=z[:,0].mean(),
                min_up_at_send=tr.z[tr.k*100,2+ix,0] if tr.k else None))
        if row.medium=="O070" and tr.k:
            start_tick=tr.k*100
            for phase,limit in (("pre_crossing",round(tr.rear/a.DT)-1 if tr.rear else row.n),
                                ("observed",row.n)):
                ok=a.tolerance(tr.x[start_tick:limit],tr.y[start_tick:limit],a.TANGENT)
                runs=a.hold_runs(ok)
                count=max((end-begin for begin,end,c in runs),default=0)
                spans.append(dict(id=row.id,phase=phase,end_s=limit*a.DT,
                    first=a.onset(ok,start_tick+1,a.DT),max_endpoints=count,
                    max_span_ms=max(count-1,0)*.5,
                    confirm_s=next(((start_tick+c+1)*a.DT for begin,end,c in runs if c is not None),None)))
        if row.medium=="O070" and row.latch and pd.notna(row.long_confirm_s):
            stat,wheels,data,events=mechanics(tr,row.n,"long")
            clocks.append(stat)
            details.extend(data)
    csv(support,"rear_support")
    csv(spans,"tolerance")
    csv(clocks,"z_mechanics")
    csv(details,"z_detail")
    write(out/"done.json",dict(ok=True,rows=len(df),primary="M11",blind=0,normal_pass=int(
        df.loc[["D-M11","O080-M11"],"normal_pass"].sum()),probability_error=pd.read_csv(out/"precision.csv").error.max(),
        historical_reader_error=df.prob_error.max(),
        contact_main=int(df[df.method=="M11"].contact_ok.sum()),qualified_main=int(df[df.method=="M11"].pair_ok.sum())))


def figures():
    from plot_cobra_timing import render
    render(root,out)


def sensitivity():
    # Do not replace G: immediate support is evaluated on the original first post-send endpoint.
    support=[]
    base=baseline()
    for k in range(115,145):
        t=grid(k)
        j=k*100
        r=t.value(base)
        for off in (-1,0,1):
            loads=t.z[j+off,2:,0]
            present=(loads>.01).all()
            support.append(dict(send=k/20,offset_ms=(off+1)*.5,rl=loads[0],rr=loads[1],
                         both=present,original_G=r["G"],margin=r["dmin_mm"],strict=r["strict_hold"]))
    csv(support,"support_endpoints")
    anchor=grid(128)
    assert anchor.z[12800,2,0]==0 and np.all(anchor.z[[12799,12801],2,0]>.01)
    for ss in ("learn","refit"):
        if ss not in read(root/"state.json")["stages"]:
            continue
        for p in stage(root,ss).glob("*.pt"):
            checkpoint=torch.load(p,map_location="cpu",weights_only=True)
            assert checkpoint["epoch"]==(300 if p.stem.startswith("First") else 200)
    ref=grid(120)
    ref.prefix(base,120)
    r0=Trace(stage(r1,"playC"),"O070-CF-HC-Z")
    ref.prefix(r0,len(ref.d))
    if "release" in read(root/"state.json")["stages"]:
        auto=Trace(stage(r1,"playC"),"O070-CF-HC")
        again=Trace(stage(root,"release"),"O070-Open45")
        # The first released packet is identical; later policy decisions need not be.
        auto.prefix(again,167)
        assert not auto.d.applied.iat[166] and not again.d.applied.iat[166]
    names=["D","O080","O070"]
    csv([dict(medium=m,from_b1=baseline(m).key,imu_pre_equal=np.array_equal(baseline(m).f[:114],base.f[:114]),
          current_wheels_equal=np.array_equal(baseline(m).f[114,2::5],base.f[114,2::5]),
          imu_now_equal=np.array_equal(baseline(m).f[114,:2],base.f[114,:2])) for m in names],"frame_check")


if __name__=="__main__":
    root,step,out=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    r1=Path(read(root/"preregistration.json")["old"])
    info=read(r1/"preregistration.json")
    night=Path(info["old"])
    start=stage(night,"start")
    grid_dir=Path(info["prior_path"])/"grid"
    globals()[step]()
