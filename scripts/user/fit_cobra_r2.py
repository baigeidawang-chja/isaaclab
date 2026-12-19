"""Development only. Warm up a recurrent action encoder, then fit mixed decisions."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from cobra_r2_config import DATA,HIST,PRIOR,G01,ROOT,partitions,csvrows,digest,read,write,guard_training
from cobra_flex.hybrid_gru import Hybrid, WARM, receive, sequence, ratio, save_net, load_net
from record_cobra_r2 import restore
from cobra_flex.protocol import WHEELS, RAD_S_PER_UNIT as UNIT


def legacy():
    dev=partitions()
    r=read(G01)["geometry"]["wheel_radius_m"]
    labels=HIST/"fit5_01/M2_labels.csv"
    assert digest(labels)==read(PRIOR/"case_data/training/fit5/hashes.json")[labels.name]
    selected=defaultdict(list)
    for a in csvrows(labels):
        assert a["group"] in dev and a["id"].startswith(a["group"]+"-")
        selected[(a["legacy"]=="True",a["source"],a["id"])].append(a)
    assert len(selected)==93
    rows=[]
    for (old,src,key),seq in selected.items():
        g=seq[0]["group"]
        guard_training(dev[g],legacy=True)
        if old:
            assert g in ("A","Am","Ap","Ad") and src=="first_01"
        p=(DATA/"cobra_flex_4g1/20261218_210900_4G1V2" if old else HIST)/src
        slot=read(p/"done.json")["names"].index(key)
        if not old:
            case=read(p/"registered.json")[slot]
            assert not case["task"] and case["group"]==g and round(case["offset"]*1e6)==dev[g]
        f=p/(key+".csv")
        sha=digest(f)
        assert sha==read(p/"hashes.json")[f.name]
        d=csvrows(f)[:int(seq[0]["cut"])]
        start=int(seq[0]["j"])
        assert int(seq[0]["j0"])==start and len(d)==int(seq[-1]["k"])+1
        rcv=np.array([receive([float(c["imu_ax"]),float(c["imu_yaw"])],c) for c in d])
        wire=np.array([[float(c[w+"_sent"]) for w in WHEELS] for c in d])
        pending=np.array([int(c["queued"]) for c in d])
        actions=np.array([int(a["action"]) for a in seq])
        frame=sequence(rcv,wire,pending)
        js=np.array([int(a["j"]) for a in seq])
        assert np.array_equal(js,np.arange(start,len(d)-1)),key
        nav=np.array([float(d[j+1]["nav"]) for j in js])
        y=np.where(actions==0,1.,np.where(actions==1,np.minimum(1.,.05/nav.clip(1e-9)),0.))
        assert (nav>1e-7).all() and (y[actions!=2]>=.05).all()
        packet=np.floor(y*nav/r/UNIT+.5).clip(0,1800)
        np.testing.assert_allclose(wire[js+1],np.repeat((packet*UNIT)[:,None],4,1),atol=1e-8,rtol=0)
        for j,a in zip(js,seq):
            assert j+1==int(a["k"]) and not int(d[j+1]["denied"]) and abs(wire[j+1,0]-float(a["wire"]))<1e-8
        keep=np.array([v["raw_status"]!="conflict" and v["status"]!="conflict" for v in seq])
        rows.append(dict(x=frame[start-WARM+1:-1],tri=actions,y=y,packet=packet,
                         nav=nav,keep=keep,meta=dict(path=str(f),sha=sha,id=key,group=g,um=dev[g],
                         road=seq[0]["road"],slot=slot,onset=start,labels=len(seq),grid=10)))
    return rows


def followups(stages,partial=False,prefer_complete=False):
    """Use only dispatched, physically successful development histories (never PPO data)."""
    result=[]
    rejected=Counter()
    radius=read(G01)["geometry"]["wheel_radius_m"]
    for stage in stages:
        root=(ROOT/stage).resolve()
        assert root.parent==ROOT and read(root/"exit.json")["ok"]
        spec=read(root/"launch.json")["cfg"]
        assert spec["kind"] in ("dev","fork","ppo")
        folder=root if spec["kind"]!="ppo" else root/f"pure_{spec['updates']-1:02d}"
        records=read(folder/"vehicles.json")
        for c,r in zip(spec["cases"],records,strict=True):
            guard_training(c["um"])
            assert c["um"]==r["um"] and c["road"]==r["road"]
            if c.get("origin"):
                audit=read(ROOT/spec["audit"]/"done.json")[stage][r["slot"]]
                if not all(audit["same_parent"].values()):
                    rejected["different_prefix"]+=1
                    continue
            if r["hu"] is None:
                rejected["bypass"]+=1
                continue
            prefix=bool(partial and not r["behavior"] and r.get("safe") and r["confirm"] is not None
                        and r["redrive"] is None and r["complete"])
            if not r["behavior"] and not prefix:
                rejected["behavior_failure"]+=1
                continue
            d=restore(folder,r["record"])
            h=r["hu"]
            end=len(d["rx"])
            if prefix:
                end=min(end,int((r["first_break"] or r["confirm"])/.05))
                rejected["tails_only"]+=1
            k=np.arange(h+1,end)
            assert len(k)>0 and np.array_equal(d["issued"][k],k-1)
            nav=d["nav"][k]
            y=d["applied"][k]
            packet=np.floor(y*nav/radius/UNIT+.5).clip(0,1800)
            np.testing.assert_allclose(d["wire"][k],np.repeat((packet*UNIT)[:,None],4,1),rtol=0,atol=1e-7)
            assert (d["stop"][k-1]==(y==0)).all()
            tri=np.where(y==0,2,np.where(y>=.999,0,1))
            start=h-WARM+1
            assert start>=0 and np.isfinite(d["x"]).all()
            result.append(dict(x=d["x"][start:end-1],tri=tri,y=y,nav=nav,packet=packet,keep=nav>1e-7,
                               meta=dict(id=stage+":"+str(r["slot"]),um=r["um"],road=r["road"],
                                         delay=c.get("delay",0),phase=c.get("phase",0),
                                         grid=spec.get("grid",12),C=r["C"],onset=h,prefix_only=prefix,
                                         labels=len(k),override=int(d["override"].sum()),
                                         packets=r["packets"],sensor=r["sensor"])))
    if prefer_complete:
        completed=defaultdict(list)
        keys=("um","road","delay","phase","grid","onset")
        def tag(trace):
            return tuple(trace["meta"][k] for k in keys)
        for r in result:
            if not r["meta"]["prefix_only"] and r["meta"]["road"]=="L":
                completed[tag(r)].append(r)
        for r in list(result):
            if not r["meta"]["prefix_only"]:
                continue
            for success in completed[tag(r)]:
                j=min(np.flatnonzero(q["tri"]==2)[0] for q in (success,r))
                if np.array_equal(success["x"][:WARM+j],r["x"][:WARM+j]):
                    # Do not let incomplete labels veto a physically confirmed
                    # alternative on the identical causal prefix. No change to scoring.
                    r["superseded"]=True
                    rejected["prefix_with_complete_alternative"]+=1
                    break
        result=[r for r in result if not r.get("superseded")]
    print("physical follow-ups",len(result),dict(rejected),flush=True)
    assert result
    return result,rejected


def compile_data(traces,net,normalize=True,adapt=None):
    lengths=[len(t["x"]) for t in traces]
    n,m=len(lengths),max(lengths)
    x=np.zeros((n,m,len(traces[0]["x"][0])))
    a=np.zeros((n,m),int)
    y,weight,nav,packet=np.zeros((4,n,m))
    phase=np.full((n,m),-1)
    unique=defaultdict(list)
    for i,r in enumerate(traces):
        length=lengths[i]
        x[i,:length]=r["x"]
        cut=slice(WARM-1,length)
        a[i,cut]=r["tri"]
        y[i,cut]=r["y"]
        packet[i,cut]=r["packet"]
        nav[i,cut]=r["nav"]
        v=r["tri"]
        changed=v!=np.r_[-1,v[:-1]]
        phase[i,cut]=2*v+changed
        assert len(v)+WARM-1==length
    if normalize:
        rows=np.concatenate([r["x"] for r in traces])
        net.center.copy_(torch.as_tensor(rows.mean(0)))
        net.scale.copy_(torch.as_tensor(rows.std(0).clip(1e-4)))
    z=((x-net.center.numpy())/net.scale.numpy()).clip(-6,6)
    for i,r in enumerate(traces):
        from hashlib import sha256
        h=sha256()
        for j,u in enumerate(z[i,:lengths[i]]):
            h.update(u.tobytes())
            if j>=WARM-1 and r["keep"][j-WARM+1]:
                unique[h.digest()].append((i,j))
    masks=Counter()
    for ids in unique.values():
        i,j=ids[0]
        if any(a[p,q]!=a[i,j] or abs(y[p,q]-y[i,j])>1e-7 for p,q in ids):
            masks["conflict"]+=len(ids)
        else:
            weight[i,j]=1.
            masks["kept"]+=1
            masks["duplicates"]+=len(ids)-1
    for k in range(6):
        mask=(phase==k)&(weight>0)
        if mask.any():
            weight[mask]=1/mask.sum()
    if adapt:
        fresh,boost=adapt
        weight[:fresh]*=boost
    weight/=weight.sum()
    print("actions",dict(masks),"counts",np.bincount(a[weight>0]),flush=True)
    return tuple(torch.from_numpy(p) for p in (x,a,y,weight,nav,packet)),masks

def loss_fn(net,data,temporary=False,drop=0.):
    x,a,y,w,_,_=data
    stop,mean,_,state,_=net(x)
    if drop:
        # Same feature mask for the entire vehicle; never change physical observations.
        masked=state*F.dropout(torch.ones_like(state[:,:1]),p=drop)
        stop=net.stop(masked).squeeze(-1)+net.pending_gain*x[...,-1]
        mean=net.speed(masked).squeeze(-1)
    if temporary:
        logits=net.initial(state)
        term=F.cross_entropy(logits.transpose(1,2),a,reduction="none")
    else:
        term=F.binary_cross_entropy_with_logits(stop,(a==2).to(w),reduction="none")
        # Regress a latent centre slightly beyond full speed so the exact packet is reachable.
        target=torch.where(y==1.,1.06,y)
        term=term+6.*(mean-target).square()*(a!=2)
    return (w*term).sum()+.02*term[w>0].topk(10).values.mean()


@torch.no_grad()
def score(net,data):
    x,a,y,w,nav,packet=data
    logit,z,_,_,_=net(x)
    keep=w>0
    stop=logit>=0
    move=(a!=2)&keep
    actual=torch.where(stop,0.,ratio(z))
    radius=read(G01)["geometry"]["wheel_radius_m"]
    pkt=torch.floor(actual*nav/radius/UNIT+.5).clamp(0,1800)
    return dict(n=int(keep.sum()),brake_misses=int(((a==2)&~stop&keep).sum()),
                false_brake=int((move&stop).sum()),alpha_mae=(actual-y).abs()[move].mean().item(),
                packet_matches=int(((packet==pkt)&keep).sum()),packet_mae=(packet-pkt).abs()[keep].mean().item())


def correction(net,data):
    # Preserve the learned command path. Train only from real physical branches;
    # no stored times, position keys or teacher decisions are available at inference.
    x,a,_,w,_,_=data
    with torch.no_grad():
        base,_,_,state,_=net(x)
        mask=w>0
        state=state[mask]
        target=(a[mask]==2).to(w)
        weight=w[mask]
        base=base[mask]-net.refiner(state).squeeze(-1)
    def objective():
        update=net.refiner(state).squeeze(-1)
        term=F.binary_cross_entropy_with_logits(base+update,target,reduction="none")
        return (term*weight).sum()+.005*term.topk(12).values.mean()+.0001*update.square().mean()
    return objective


def fit(folder):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=read(folder/"launch.json")["cfg"]
    assert read(ROOT/"state.json")["active"]==folder.name and not (ROOT/"candidates.json").exists()
    repair=cfg["kind"]=="repair"
    rejected={}
    trials=legacy()
    if repair:
        parent=ROOT/cfg["model"]
        assert parent.resolve().is_relative_to(ROOT) and digest(parent)==cfg["sha"]
        net=load_net(parent).train()
        if cfg.get("residual"):
            net.residual()
        if cfg.get("refine"):
            net.refine()
        new,rejected=followups(cfg["stages"],cfg.get("partial",False),cfg.get("prefer_complete",False))
        trials=new+trials
        data,masks=compile_data(trials,net,False,(len(new),cfg["boost"]))
        rounds=[(False,cfg["mixed"],cfg["lr"])]
    else:
        net=Hybrid().double()
        data,masks=compile_data(trials,net)
        rounds=[(True,cfg["temporary"],.004),(False,cfg["mixed"],.0025)]
    write(folder/"provenance.json",dict(paths=[r["meta"] for r in trials],masks=masks,rejections=rejected))
    gpu="cuda" if torch.cuda.is_available() else "cpu"
    records=[]
    batches=tuple(t.to(device=gpu,dtype=torch.long if t.dtype==torch.long else torch.float32) for t in data)
    net=net.float().to(gpu)
    refine=correction(net,batches) if cfg.get("refine") else None
    for init,steps,lr in rounds:
        if not init and not repair:
            net.transfer()
        params=list(net.parameters())
        if refine:
            params=net.refiner.parameters()
        elif net.pending_gain is not None:
            params=[dict(params=[p for p in params if p is not net.pending_gain]),
                    dict(params=[net.pending_gain],lr=cfg.get("readout_lr",.05))]
        opt=torch.optim.AdamW(params,lr=lr,weight_decay=.0001)
        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            loss=refine() if refine else loss_fn(net,batches,init,cfg.get("drop",0.))
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if i%40==0 or i==steps-1:
                row=dict(temporary=init,step=i+1,loss=loss.item(),grad=grad.item())
                if not init:
                    row.update(score(net,batches))
                print(row,flush=True)
                records.append(row)
        if init:
            torch.save(net.state_dict(),folder/"initial.pt")
    net.cpu().double().eval()
    if refine:
        # Optimizer only touched the readout. Keep the earlier model bit-exact
        # instead of roundtripping its weights through float32.
        saved=load_net(parent)
        saved.refine()
        saved.refiner.load_state_dict(net.refiner.state_dict())
        net=saved.eval()
    result=score(net,data)
    save_net(net,folder/"supervised.pt",cfg.get("sha","10-tile demonstration"),recipe=cfg)
    write(folder/"curve.json",records)
    write(folder/"done.json",dict(actual=len(trials),updates=cfg["mixed"],sha=digest(folder/"supervised.pt"),
                                  reconstruction=result,positions=len({r["meta"]["um"] for r in trials}),
                                  pending_gain=None if net.pending_gain is None else net.pending_gain.item()))
    print(result)


if __name__=="__main__":
    fit(Path(sys.argv[1]))
