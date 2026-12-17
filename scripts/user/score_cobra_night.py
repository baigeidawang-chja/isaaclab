"""CPU-only single-vehicle replay. No geometry enters the score or post-processing."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
import pandas as pd

from run_cobra_night import stage,finished,write,digest,CONF
import analyze_cobra_risk as a
from analyze_cobra_night import features
from cobra_flex.night_score import RiskScore, windows, channels, frozen, normalization, replay
from cobra_flex.night import MEDIA

CFG=CONF["classifier"]


def training_set(records,targets):
    chunks=[]
    labels=[]
    material=[]
    for m in MEDIA:
        k=m+"-B1"
        d=records[k]
        row=targets.loc[k]
        mask=d.ref>0
        if m=="O070":
            mask &= d.t<row.rear_center_s
        chunks.append(windows(a.reconstruct(d))[mask.to_numpy()])
        labels.extend(((d.t[mask]>=row.first_center_s)&(m=="O070")).tolist())
        material.extend([m]*int(mask.sum()))
    x=torch.cat(chunks)
    y=torch.tensor(labels,dtype=torch.float32)
    weights=torch.zeros_like(y)
    # Within-class shared history gets one unit of influence, then route and class balance.
    inv={}
    for i,frame in enumerate(x.numpy()):
        inv.setdefault((frame.tobytes(),bool(y[i])),[]).append(i)
    for ids in inv.values():
        weights[ids]=1./len(ids)
    for m in MEDIA:
        ind=(y==0)&torch.tensor([v==m for v in material])
        weights[ind]*=(.5/len(MEDIA))/weights[ind].sum()
    weights[y==1]*=.5/weights[y==1].sum()
    assert torch.allclose(weights.sum(),torch.tensor(1.))
    return x,y,weights,dict(rows=len(x),distinct_labelled=len(inv),positives=int(y.sum()),
        by_material={k:material.count(k) for k in MEDIA})


def conflicts(x,y,kind):
    z=channels(x,kind)
    if kind.startswith("S"):
        z=z[:,-1:]
    neg={r.numpy().tobytes() for r in z[y==0]}
    return [int(i) for i in np.flatnonzero(y.numpy()) if z[i].numpy().tobytes() in neg]


def fit(records,targets,out):
    x,y,w,stats=training_set(records,targets)
    index,logs={},[]
    for kind in CFG["models"]:
        torch.manual_seed(CFG["seed"])
        model=RiskScore(kind)
        optimizer=torch.optim.Adam(model.parameters(),lr=CFG["lr"])
        start=time.monotonic()
        for i in range(CFG["epochs"]):
            optimizer.zero_grad()
            raw=model(x)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(raw,y,weight=w,reduction="sum")
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            logs.append(dict(model=kind,epoch=i+1,loss_pre=float(loss.detach())))
        ckpt=out/(kind+".pt")
        torch.save(model.state_dict(),ckpt)
        index[kind]=dict(hash=digest(ckpt),interface=normalization(),positive_conflicts=conflicts(x,y,kind),
                         seconds=time.monotonic()-start)
        write(out/"risk_index.json",index)
        np.testing.assert_allclose(replay(model,x),replay(frozen(out,kind,"cpu"),x),rtol=0,atol=1e-6)
        print(kind,logs[-1],index[kind]["seconds"],flush=True)
    a.table(logs,out/"risk_fit.csv")
    write(out/"training.json",stats)


def replay_one(k,d,row,model_dir,threshold,out):
    f=features(d)
    x=windows(a.reconstruct(d))
    signals={"R1":f.R1>0,"RH":f.RH>0}
    for n in (5,10,20,40):
        signals["M"+str(n)]=f["m"+str(n)]>threshold+1.e-10
    for kind in CFG["models"]:
        model=frozen(model_dir,kind,"cpu")
        f[kind]=replay(model,x)
        signals[kind]=f[kind]>.5
        if kind=="H":
            z=x.clone()
            z[:,:-1]=0
            f["masked"]=replay(model,z)
            signals["masked"]=f.masked>.5
    f.insert(0,"t",d.t)
    a.table(f,out/(k+".csv"))
    events=[]
    for name,flags in signals.items():
        alarm=flags.values & (d.ref.values>0)
        times=a.runs(alarm)
        t=a.onset(alarm)
        send=None if t is None else t+.05
        danger=k.startswith("O070")
        early=t is not None and t<row.first_center_s
        timely=danger and not early and t is not None and send<row.rear_center_s
        events.append(dict(id=k,method=name,first_s=t,send_s=send,episodes=len(times),ticks=int(alarm.sum()),
            longest_s=.05*max([b-a0 for a0,b in times],default=0),early=early,timely=timely,miss=danger and not timely,
            false_request=not danger and t is not None and not k.startswith("O075"),
            lead_s=None if t is None else row.rear_center_s-t,
            send_lead_s=None if t is None else row.rear_center_s-send,
            segments=";".join(f"{i*.05:.2f}:{j*.05:.2f}" for i,j in times)))
    return events


def score(root,out):
    torch.set_num_threads(3)
    data=stage(root,"check")/"analysis"
    targets=pd.read_csv(data/"conditions.csv").set_index("id")
    records={m+"-"+b:pd.read_csv(stage(root,"start")/(m+"-"+b+".csv")) for b in ("B1","B0") for m in MEDIA}
    fit({k:v for k,v in records.items() if k.endswith("B1")},targets,out)
    signals=[]
    for k,d in records.items():
        signals.extend(replay_one(k,d,targets.loc[k],out,finished(root,"history")["threshold"],out))
    e=pd.DataFrame(signals)
    grid=pd.read_csv(stage(root,"history")/"analysis/brakes.csv")
    g=grid.set_index(grid.send_s.mul(20).round())
    e["grid_tick"]=(20*e.send_s).round().where(e.id=="O070-B1")
    for key in ("dmin_mm","hold_breaks","strict_hold"):
        e["diagnostic_"+key]=e.grid_tick.map(g[key])
    a.table(e,out/"risk_events.csv")
    print(e.loc[e.method.isin(["M10","H","S"]),["id","method","first_s","send_s","episodes","timely"]])
    write(out/"done.json",dict(ok=True,count=len(signals),models=CFG["models"]))


def single(root, source, out):
    """One uninterrupted 20 Hz vehicle recording, no task or geometry columns."""
    torch.set_num_threads(2)
    from cobra_flex.protocol import WHEELS
    cols = ["t", "imu_ax", "imu_yaw"] + [
        w+"_"+field for w in WHEELS for field in
        ("encoder_rad_s","feedback_valid","age_s","receive_time_s","sample_time_s","fresh")]
    d = pd.read_csv(source, usecols=cols)
    if d.empty or not np.isfinite(d.t).all() or not np.allclose(np.diff(d.t), .05, rtol=0., atol=1e-8):
        raise ValueError("Expected one uninterrupted 50 ms stream; do not pad gaps")
    x = windows(a.reconstruct(d))
    f = features(d)
    result = pd.DataFrame(dict(t=d.t, axle=f.axle, m10=f.m10))
    result["M10"] = (f.m10 > finished(root,"history")["threshold"]+1.e-10).where(f.m10.notna())
    for name in ("H","S"):
        result[name] = replay(frozen(stage(root,"risk"),name,"cpu"),x)
    result.to_csv(out, index=False, mode="x", na_rep="NA")


if __name__=="__main__":
    if sys.argv[1]=="single":
        single(*map(Path,sys.argv[2:]))
    else:
        root,_,out=sys.argv[1:]
        score(Path(root),Path(out))
