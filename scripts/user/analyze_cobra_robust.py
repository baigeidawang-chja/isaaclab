"""Offline 4F-1R7 audit, packet-time augmentation and single supervised fit."""
from pathlib import Path
import resource
import sys
import time
from copy import deepcopy

import numpy as np
import pandas as pd
import torch

from run_cobra_robust import BAG, read, write, stage, digest, finished
import analyze_cobra_settled as s
from analyze_cobra_settled import old, Trace, baseline, csv, seal
from cobra_flex.first_policy import features, windows
from cobra_flex.robust_actor import (Coherent, BASE, INITIAL, ARCHIVE, optimizer_check, objective,
                                    columns, vector, fingerprint, load)
from cobra_flex.robust_plan import (Route, MEDIA, KNOWN, VIEWS, LENGTHS, WEIGHTS, REFERENCE, MODEL,
                                   shifted_timing)
from cobra_flex.protocol import WHEELS
from cobra_flex.timed_feedback import TimedWheelFeedback
from cobra_flex.patrol import Receiver
from cobra_flex.risk_stop import sensors

h=old.dense.h


def setup(folder,destination):
    global root,out,previous
    root,out=folder,destination
    previous=Path(read(root/"preregistration.json")["old"])
    s.setup(previous,out)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)


def historical(case,medium,network=REFERENCE,mode="pure"):
    if case=="R0" and network=="B1":
        return baseline(medium)
    assert case in KNOWN
    return Trace(stage(previous,"nominal" if case=="R0" else "stress"),
                 Route(case,medium,network,mode).key)


def history():
    index=read(BAG/"index.json")
    assert digest(previous/"state.json")==index["state"]
    files=read(stage(previous,"history")/"input_index.json")
    for folder in (BAG,s.BAG):
        files.update({str(folder/k):v for k,v in read(folder/"manifest.json").items()})
    for campaign in (s.prev,previous):
        for st,r in read(campaign/"state.json")["stages"].items():
            p=stage(campaign,st)
            assert r["exit"]==0 and digest(p/"hashes.json")==r["seal"]
            files.update({str(p/k):v for k,v in read(p/"hashes.json").items()})
        for key,v in read(campaign/"preregistration.json")["source_sha256"].items():
            files[str(campaign/"snapshot"/key)]=v
    for key,v in read(BAG/"hashes.json").items():
        files[str(previous/key)]=v
    for path,value in files.items():
        assert digest(Path(path))==value,path
    write(out/"input_index.json",files)
    assert digest(old.first/"FirstR2.pt")==BASE and digest(s.source/"training.npz")==ARCHIVE
    model=load(REFERENCE,previous,None)
    rows=[]
    orig=pd.read_csv(BAG/"audit/conditions.csv",float_precision="round_trip").set_index("id")
    for i,c in enumerate(KNOWN):
        for m in MEDIA:
            b=historical(c,m,"B1")
            t=historical(c,m)
            t.prefix(b,t.k if t.k is not None else len(t.d))
            error=abs(model.prob(*old.inputs(t))-t.d.prob.to_numpy())
            assert error.max()<1e-9
            if m=="O070":
                n=next(iter(np.flatnonzero(~t.d.applied.to_numpy(bool)[t.k:])),len(t.d)-t.k)
                margin=(.30-float(t.x[:,5:7].max()))*1000
                np.testing.assert_allclose([t.k,n,margin],[[137,600,28.716],[136,21,-266.668],
                    [137,22,-284.413],[138,600,3.836],[139,600,38.488]][i],atol=.005)
                assert abs(margin-orig.loc[t.key,"full_dmin_mm"])<1e-8
            else:
                assert not t.d.request.sum() and orig.loc[t.key,"normal_pass"]==True
            rows.append(dict(id=t.key,slot=t.i,path=str(t.path),ticks=len(t.d),max_error=error.max(),
                       front=t.front,rear=t.rear,B1_rear=b.rear,send=t.k))
    pulse=pd.read_csv(BAG/"audit/pulse.csv")
    for name,count in [("H-300",15),(REFERENCE,0)]:
        t=historical("R0","O080",name,"pulse")
        assert t.d.request.sum()==count==pulse.set_index("id").loc[t.key,"requests"]
    csv(rows,"reference")
    csv([dict(path=str(f),size=f.stat().st_size) for f in BAG.rglob("*") if f.is_file()],"inventory")
    seal(checked=len(files),base=str(old.first),source=str(s.source),old=str(previous),
         reference=fingerprint(model),cases=len(rows))


def recreate(t,cfg,view,examples):
    rx=Receiver(deepcopy(cfg))
    check=TimedWheelFeedback(deepcopy(cfg))
    d=pd.read_csv(t.path/(t.key+".csv"),float_precision="round_trip",
                  dtype={"imu_ax":np.float32,"imu_yaw":np.float32})
    seq=[]
    assert t.x.shape==(len(d)*100,43)
    for k,r in enumerate(d.to_dict("records")):
        assert r["t"]==k*.05 and check.observe(k*.05)==rx.row,(t.key,k,view)
        seq.append(sensors((r["imu_ax"],r["imu_yaw"]),rx.row,r["t"]))
        block=t.x[k*100:(k+1)*100]
        rx.update(k,block[:,11:15],block[:,35:39])
        seen=[]
        for p,x in enumerate(block,k*100+1):
            seen.extend(check.advance(p*.0005,dict(zip(WHEELS,x[11:15].tolist())),
                              dict(zip(WHEELS,(x[35:39].astype(float)/.30).tolist()))))
        assert seen==rx.packets,(t.key,k,view)
        for item in seen:
            sched=item["scheduled_poll_s"]
            assert item["sample_time_s"]<=sched+1e-10 and sched-item["sample_time_s"]<.000500001
            examples.append(dict(view=view,vehicle=t.key,slot=t.i,
                  visible=int(np.ceil(item["receive_time_s"]*20-1e-9)),**item))
    assert rx.row==check.observe(len(d)*.05)
    return windows(seq)


def views():
    index,f,u=old.training_set()
    pd.testing.assert_frame_equal(pd.read_csv(out/"sources.csv"),pd.read_csv(BAG/"fit/sources.csv"))
    raw=np.load(s.source/"training.npz")
    np.testing.assert_array_equal(raw["sensor"],f)
    np.testing.assert_array_equal(raw["packets"],u)
    assert tuple(r["n"] for r in index)==LENGTHS
    cars=[baseline(m) for m in MEDIA]+[old.prior.long_ref(137)]
    assert [t.i for t in cars]==[0,2,4,10]
    cfg=cars[0].rt["timing"]
    assert cfg["wire_order"]==["front_left","front_right","rear_right","rear_left"]
    assert (cfg["slot_s"],cfg["receive_latency_s"],cfg["max_valid_age_s"])==(.02275,.02275,.2)
    assert all(t.rt["timing"]==cfg for t in cars)
    histories={t.key:old.inputs(t) for t in cars}
    X=[];rows=[];polls=[];maps=[];sample=[]
    model=Coherent(True)
    for v,(phase,delay) in enumerate(VIEWS):
        timing=shifted_timing(cfg,phase,delay)
        observations={}
        for t in cars:
            frames=recreate(t,timing,v,polls)
            ref,packets=histories[t.key]
            np.testing.assert_array_equal(frames[:,:,:2],ref[:,:,:2])
            if not v:
                np.testing.assert_array_equal(frames,ref,err_msg=t.key)
            observations[t.key]=(frames,packets)
        for a,b in zip(observations[cars[2].key],observations[cars[3].key]):
            np.testing.assert_array_equal(a[:138],b[:138])
        assert not np.array_equal(observations[cars[2].key][1][138],observations[cars[3].key][1][138])
        pieces=[]
        for r in index:
            a,b=(z[r["first"]:r["last"]+1] for z in observations[r["key"]])
            assert h(b)==r["U"] and (v or h(a)==r["F"])
            pieces.append((a,b))
            maps.append(dict(r,view=v,F=h(a),U=h(b),phase_s=phase*cfg["slot_s"],lag_s=delay))
            sample.extend(dict(view=v,segment=r["segment"],source=r["key"],slot=r["slot"],tick=k,
                   target=int(r["positive"])) for k in range(r["first"],r["last"]+1))
        fs,us=map(np.concatenate,zip(*pieces))
        x=model.inputs(fs,us).numpy()
        assert np.isfinite(x).all() and x.shape==(1756,175)
        if v==0:
            np.testing.assert_array_equal(x,model.inputs(raw["sensor"],raw["packets"]).numpy())
        X.append(x)
        delta=x-X[0]
        rows.append(dict(view=v,phase_s=phase*cfg["slot_s"],delay_s=delay,weight=WEIGHTS[v],
              n=len(fs),F=h(fs),U=h(us),X=h(x),frame_changed=np.any(fs[:,-1]!=f[:,-1],axis=1).sum(),
              windows_changed=np.any(fs!=f,axis=(1,2)).sum(),feature_changed=np.any(delta!=0,axis=1).sum(),
              max_abs=abs(delta).max(),mean_norm=np.linalg.norm(delta,axis=1).mean()))
        print(rows[-1],flush=True)
    assert all(r["feature_changed"] for r in rows[1:])
    X=np.stack(X)
    y=np.asarray([r["target"] for r in sample]).reshape(9,-1)
    _,inv=np.unique(X.reshape(-1,175),axis=0,return_inverse=True)
    df=pd.DataFrame(sample)
    df["identity"]=inv.ravel()
    conflicts=df.groupby("identity").target.nunique()
    np.savez(out/"training.npz",features=X,target=y)
    csv(rows,"views");csv(maps,"map");csv(polls,"polls");csv(df,"samples")
    csv([p for p in polls if p["sequence"]<6],"timing_examples")
    write(out/"columns.json",columns())
    seal(views=len(X),unique=len(conflicts),repeated_fraction=1-len(conflicts)/len(df),
         conflicts=int((conflicts>1).sum()),polls=len(polls),X=h(X),source=ARCHIVE,
         input_sha=digest(out/"training.npz"),labels=h(y))

def fit():
    start=time.perf_counter()
    folder=stage(root,"views")
    reg=finished(root,"views")
    assert digest(folder/"training.npz")==reg["input_sha"] and reg["source"]==ARCHIVE
    data=np.load(folder/"training.npz")
    x=torch.from_numpy(data["features"])
    y=torch.from_numpy(data["target"]).bool()
    assert h(x)==reg["X"] and h(data["target"])==reg["labels"]
    index=pd.read_csv(folder/"sources.csv").to_dict("records")
    assert np.array_equal(y.numpy(),np.tile(np.repeat([0,0,0,1,1,1],LENGTHS),(9,1)))
    assert digest(old.first/"FirstR2.pt")==BASE
    base=old.load_model(old.first,"FirstR2")
    model=Coherent(True,initial=base)
    initial=vector(model).clone()
    assert fingerprint(model)==INITIAL
    p0=base.prob(np.load(s.source/"training.npz")["sensor"])
    p1=model(x[0]).detach().sigmoid().numpy()
    assert np.array_equal(p0>.5,p1>.5) and abs(p1-p0).max()<1e-12
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    curve=[];detail=[];parts=[]
    (root/"optimizer.started").touch(exist_ok=False)
    for epoch in range(301):
        z=model(x)
        total,per,losses=objective(z)
        prob=z.detach().sigmoid()
        bad=(prob>.5)!=y
        correct=torch.where(y,prob,1-prob)
        grad={}
        if epoch in (0,300):
            for v in range(9):
                g=torch.autograd.grad(per[v],tuple(model.parameters()),retain_graph=True)
                grad[v]=torch.nn.utils.parameters_to_vector(g).norm().item()
        opt.zero_grad()
        total.backward()
        norm=torch.nn.utils.parameters_to_vector([p.grad for p in model.parameters()]).norm().item()
        change=(vector(model)-initial).norm().item()
        assert np.isfinite([total.item(),norm,change]).all()
        rec=dict(epoch=epoch,loss=total.item(),nominal=per[0].item(),aug=per[1:].mean().item(),
                 worst=per.max().item(),worst_view=per.argmax().item(),errors=bad.sum().item(),
                 grad=norm,change=change,margin=correct.min().item()-.5)
        curve.append(rec)
        for v,row in enumerate(losses):
            first=None
            for j,((cost,each),mask,ok) in enumerate(zip(row,bad[v].split(LENGTHS),correct[v].split(LENGTHS))):
                r=index[j]
                k=r["first"]+mask.nonzero()[0].item() if mask.any() else None
                if first is None and k is not None:
                    first=f'{r["key"]}:{k}'
                parts.append(dict(epoch=epoch,view=v,source=r["key"],segment=r["segment"],
                    loss=cost.item(),mean=each.mean().item(),tail=each.topk((len(each)+19)//20).values.mean().item(),
                    max_loss=each.max().item(),errors=mask.sum().item(),first=k,margin=ok.min().item()-.5,
                    weakest_tick=r["first"]+ok.argmin().item()))
            detail.append(dict(view=v,epoch=epoch,loss=per[v].item(),errors=bad[v].sum().item(),
                 first=first,margin=correct[v].min().item()-.5,grad=grad.get(v),weight_change=change))
        if epoch%25==0:
            print(rec,flush=True)
        if epoch<300:
            opt.step()
    steps=optimizer_check(model,opt,300)
    file=out/(MODEL+".pt")
    torch.save(dict(name=MODEL,epoch=300,parent=BASE,initial=INITIAL,use_u=True,features=columns(),version="4F1R7",
             data=reg["input_sha"],views=VIEWS,weights=WEIGHTS,actor=model.state_dict(),optimizer=opt.state_dict()),file)
    np.save(out/"final.npy",prob.numpy())
    csv(curve,"loss");csv(detail,"per_view");csv(parts,"segments")
    seal(checkpoint=digest(file),weights=fingerprint(model),steps=steps,initial=INITIAL,parent=BASE,
         data=reg["input_sha"],n=y.numel(),exposures=300*y.numel(),initial_error=abs(p1-p0).max(),
         seconds=time.perf_counter()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,final=rec)


@torch.no_grad()
def reload():
    data=stage(root,"views")
    train=stage(root,"fit")
    assert read(data/"columns.json")==columns() and len(columns())==175
    x=torch.from_numpy(np.load(data/"training.npz")["features"])
    net=load(MODEL,previous,train)
    p=net(x).sigmoid()
    np.testing.assert_array_equal(p.numpy(),np.load(train/"final.npy"))
    raw=np.load(s.source/"training.npz")
    X=net.inputs(raw["sensor"],raw["packets"])
    assert torch.equal(X,x[0])
    ab=x.clone()
    ab[:,:,135::8]=0
    ab[:,:,136::8]=0
    ab[:,:,137::8]=0
    ab[:,:,138::8]=0
    delta=(net(ab).sigmoid()-p).abs().max().item()
    assert delta>0
    seal(probabilities=p.numel(),max_error=0,channels=175,zero_value_change=delta,hash=fingerprint(net))


def dispatch(task):
    if task in ("history","views","fit","reload"):
        return globals()[task]()
    if task in ("freeze","audit"):
        from verify_cobra_robust import review
        return review(root,out,task)
    if task in ("wheels","evidence"):
        from diagnose_cobra_robust import diagnose
        return diagnose(root,out,task)
    if task=="figures":
        from plot_cobra_robust import plot
        return plot(root,out)
    raise ValueError(task)


if __name__=="__main__":
    # Use the same module instance as the offline verification and wheel tools.
    import analyze_cobra_robust as main
    main.setup(Path(sys.argv[1]),Path(sys.argv[3]))
    main.dispatch(sys.argv[2])
