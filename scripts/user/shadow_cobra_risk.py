"""4F-0: causal shadow evaluation, followed by independent reconstruction on actual closed loops."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from analyze_cobra_risk import read, save, table, reconstruct, onset, AxleEvidence, sha
from cobra_flex.risk_stop import HISTORY, WIDTH, MEDIA


def stream(frames):
    history=np.zeros((HISTORY,WIDTH),np.float32)
    for sample in frames:
        history[:-1]=history[1:].copy()
        history[-1]=sample
        yield history.copy()


def run_models(models, frames, mask=False):
    import torch
    states=torch.tensor(np.stack(list(stream(frames)))).flatten(1)
    with torch.no_grad():
        p={k:m.probability(states).numpy() for k,m in models.items()}
        if mask:
            masked=states.clone()
            masked[:,:-WIDTH]=0.
            p["masked"]=models["H"].probability(masked).numpy()
            torch.testing.assert_close(models["S"].probability(masked),torch.from_numpy(p["S"]))
    return p


def load(root):
    from cobra_flex.risk_ppo import load_policy
    import torch
    torch.set_num_threads(2)
    return {k:load_policy(root,k,"cpu") for k in ("H","S")}


def shadow(root,rules=False):
    out=root/"analysis"
    models={} if rules else load(root)
    rows=[]
    log=[]
    for m in MEDIA:
        for b in (["B1"] if rules or m=="O075" else ["B1","B0"]):
            key=m+"-"+b
            stage="baseline" if b=="B1" else "reference"
            data=pd.read_csv(root/stage/(key+".csv"))
            frames=reconstruct(data)
            rule=AxleEvidence()
            raw=[rule.update(x,k*.05) for k,x in enumerate(frames)]
            p=dict(R1=np.array([r[1] for r in raw],int),RH=np.array([r[2] for r in raw],int))
            if not rules:
                p.update(run_models(models,frames,mask=True))
            for k,v in p.items():
                req=(v>.5)&(data.ref.values>0)
                rows.append(dict(id=key,model=k,decision_s=onset(req),requests=int(req.sum()),
                    pre_alerts=int(((v>.5)&(data.ref.values==0)).sum()),peak=float(v.max())))
            log.append(pd.DataFrame(dict(id=key,t=data.t,score=data.score,**p)))
    stem="rules" if rules else "shadow"
    table(pd.concat(log),out/(stem+".csv"))
    table(rows,out/(stem+"_events.csv"))
    print(pd.DataFrame(rows).to_string(index=False))


def invariance(root,policies):
    """Intervene on copies of logs, never on simulated observations, labels or controller inputs."""
    import torch
    data=pd.read_csv(root/"baseline/O070-B1.csv")
    frames=reconstruct(data)
    logs=[]
    # Check prefix equivalence through the actual feature function and both frozen forward passes.
    for k in (0,39,60,115,149,200,len(data)-1):
        altered=data.copy()
        allowed={"t","imu_ax","imu_yaw"}
        for key in data.columns:
            if key in allowed or key.endswith(("_sample_time_s","_receive_time_s","_age_s","_feedback_valid",
                                                "_fresh","_encoder_rad_s")):
                continue
            altered[key]=-300.
        for key in ("material","slot","world","friction","tick","future"):
            altered[key]=999
        for key in data.columns:
            if key=="t" or key.endswith(("_sample_time_s","_receive_time_s")):
                altered[key]+=11.
        altered.loc[k+1:,["imu_ax","imu_yaw"]]=1.e4
        if k>=HISTORY:
            altered.loc[:k-HISTORY,["imu_ax","imu_yaw"]]=-1.e4
        base=np.stack(list(stream(frames[:k+1])))[-1]
        changed=np.stack(list(stream(reconstruct(altered.iloc[:k+1]))))[-1]
        np.testing.assert_array_equal(base,changed)
        states=torch.tensor(np.stack([base,base])).flatten(1)
        other=torch.tensor(np.stack([changed,changed])).flatten(1)
        other[1,:-1]=-77.
        other[1,WIDTH-1::WIDTH]=1.
        for name,network in policies.items():
            p=network.probability(states).detach().numpy()[0]
            q=network.probability(other).detach().numpy()[0]
            np.testing.assert_equal(p,q)
            logs.append(dict(model=name,end_frame=k,max_input_diff=float(abs(base-changed).max()),
                             probability=p,perturbed=q))
    table(logs,root/"analysis/invariance.csv")


def verify(root):
    out=root/"analysis"
    policies=load(root)
    invariance(root,policies)
    streams=pd.read_csv(out/"shadow.csv")
    rows,phases=[],[]
    df=pd.read_csv(out/"methods.csv")
    for r in df.itertuples():
        if r.method in ("B1","B0"):
            continue
        data=pd.read_csv(root/r.stage/(r.id+".csv"))
        f=reconstruct(data)
        pre=streams.loc[streams.id==r.control]
        k=min(len(data),len(pre))
        if pd.notna(r.first_packet_s):
            k=min(k,round(r.first_packet_s*20)+1)
        np.testing.assert_allclose(f[:k],np.load(out/("reference" if r.method=="H0" else "baseline")/
                  (r.control+"_frames.npy"))[:k],rtol=0,atol=1.e-7)
        model=r.method if r.method.startswith("R") else r.method[0]
        if model in policies:
            pred=run_models(policies,f)[model]
            err=float(np.max(abs(pred-data.prob.values)))
            assert err < 2.e-5
            np.testing.assert_array_equal(pred>.5,data.decision)
        else:
            pred=data.decision.values
            err=0.
        np.testing.assert_allclose(pre[model].values[:k],pred[:k],rtol=0,atol=2.e-5)
        np.testing.assert_array_equal(pre[model].values[:k]>.5,data.decision.values[:k])
        alerts=read(root/r.stage/"reports.json")[r.id]
        up=np.flatnonzero(np.diff(np.r_[0,data.request.values])==1)
        assert len(up)==len(alerts)
        for j,(i,event) in enumerate(zip(up,alerts)):
            assert event["sequence"]==j+1 and abs(event["monotonic_s"]-i*.05)<1.e-9
            assert event["stop_requested"] and event["replan_requested"] and event["action"]=="stop"
            assert event["valid"]==f[i,5:-1:5].tolist() and event["fresh"]==f[i,6:-1:5].tolist()
        rows.append(dict(id=r.id,control=r.control,ticks=len(data),prefix=k,events=len(alerts),
                         max_error=err,decision_match=True))
        for name,a,b in [("wait",0.,3.),("startup",3.,4.),("approach",4.,r.first_center_s),
                         ("front_only",r.first_center_s,r.rear_center_s),("step",7.45,9.45),
                         ("later",9.45,r.end_s)]:
            b=r.end_s if pd.isna(b) else b
            part=data[(data.t>=a)&(data.t<b)]
            if len(part):
                phases.append(dict(id=r.id,phase=name,frames=len(part),requests=int(part.request.sum()),
                    peak_p=part.prob.max(),mean_p=part.prob.mean(),peak_axle=part.score.max()))
    table(rows,out/"reconstruction.csv")
    table(phases,out/"probabilities.csv")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=["rules","shadow","verify"])
    args=parser.parse_args()
    if args.mode=="verify":
        verify(args.root)
    else:
        shadow(args.root,args.mode=="rules")
