"""Development-only training: causal state estimation, then masked trajectory correction."""
import sys
from pathlib import Path
from collections import Counter
from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from cobra_r3_config import *
from cobra_flex.distance_gru import load_net,save_net,NX,NE,WIDTH,WARM
from record_cobra_r3 import restore


def examples(config):
    state=read(STATE)
    seen=set()
    for name in config["stages"]:
        assert name not in seen
        seen.add(name)
        p=ROOT/name
        stage=p.relative_to(ROOT).parts[0]
        assert p.resolve().is_relative_to(ROOT) and state["results"][stage]["ok"]
        spec=read(ROOT/stage/"launch.json")["cfg"]
        assert spec["kind"] in ("dev","challenge","contact","fork","ppo") and spec["grid"]==10
        if spec["kind"]=="ppo":
            assert p.name.startswith("pure_")
        if spec["kind"]=="fork":
            a=config["audits"][stage]
            assert state["results"][a]["ok"]
            verified=read(ROOT/a/"done.json")[stage]
        for r in read(p/"vehicles.json"):
            c=spec["cases"][r["slot"]]
            guard_training(r["um"],state["opened"])
            assert c["road"]==r["road"] and c["um"]==r["um"] and r["road"] in ROADS[10]
            if spec["kind"]=="fork" and not all(verified[r["slot"]]["same_parent"].values()):
                continue
            # Large physics arrays stay on disk. Labels exist only on training side.
            file=p/r["record"]["path"]
            assert digest(file)==r["record"]["sha"]
            with np.load(file,allow_pickle=False) as z:
                q={k:z[k+"_0"] for k in ("base","labels","wire","stop","issued","applied","override","nav")}
            if name=="mesh":
                assert state["results"]["audit_mesh_replay"]["ok"]
                q["base"][1:,35]=(q["issued"][:-1]<0)&(q["nav"][:-1]>0)
            yield name,r,q


def padded(x):
    return pad_sequence([torch.as_tensor(a,dtype=torch.double) for a in x],batch_first=True)


def estimator(net,records,cfg,out):
    model=net.estimator
    if cfg.get("contrast") and model.contrast is None:
        model.enable_contrast()
    # All approach history, followed by local events and limited tail. No input cropping at entry.
    xs=[]; ys=[]; masks=[]; groups=[]; brakes=[]
    unique=set()
    for i,(stage,r,d) in enumerate(records):
        length=min(len(d["base"]),cfg.get("limit",280))
        x=d["base"][:length]
        y=d["labels"][:length]
        # Same-prefix branches may diverge in future. Deduplicate brake samples only.
        idx=np.flatnonzero(np.isfinite(y[:,3]))
        if len(idx):
            j=int(idx[0])
            key=sha256(x[:j+1].tobytes()).digest()
            if key not in unique:
                brakes.append((i,j))
                unique.add(key)
        xs.append(x)
        ys.append(y)
        groups.append(r["um"])
        masks.append(np.ones(length))
    assert brakes
    x=padded(xs); raw=padded(ys); valid=padded(masks).bool()
    usable=torch.isfinite(raw)&valid.unsqueeze(-1)
    t=torch.nan_to_num(raw)
    m=usable[:,:,2]
    seen=valid&(t[:,:,0]>.5)
    zone=m&(t[:,:,2]<1.12)&(t[:,:,2]>-.1)
    if cfg.get("rescale",True):
        z=x[valid]
        model.center.copy_(z.mean(0))
        model.scale.copy_(z.std(0).clamp(min=.005))
    b=torch.tensor(brakes)
    batch=cfg.get("batch",32)
    params=list(model.parameters())
    if model.contrast is not None:
        params=[dict(params=[p for p in params if p is not model.contrast.weight]),
                dict(params=model.contrast.parameters(),lr=cfg.get("adapter_lr",.008))]
    optim=torch.optim.AdamW(params,lr=cfg.get("est_lr",.003),weight_decay=.0001)
    log=[]
    for step in range(cfg["est_steps"]):
        # Batch whole vehicles, regularly include rare actual brake labels.
        ids=torch.cat((torch.randint(len(xs),(batch//2,)),b[torch.randint(len(b),(batch-batch//2,)),0])).unique()
        pred,_=model(x[ids])
        y=t[ids]
        weight=valid[ids].double()*.12+zone[ids].double()*1.6
        def avg(delta,w):
            return (delta*w).sum()/w.sum().clamp(min=1)
        def reg(a,b,mask,scale=1.):
            return avg(F.smooth_l1_loss(a*scale,b*scale,reduction="none",beta=.15),mask)
        def binary(p,label,w):
            return avg(F.binary_cross_entropy(p,label,reduction="none"),w)
        # Recovery is supervised only with actual dry downstream support after wet contact.
        focus=cfg.get("recovery_focus",0.)
        before=valid[ids]&(~seen[ids])
        event=binary(pred[:,:,0],y[:,:,0],weight+.5*focus*before)
        passage=m[ids]&(y[:,:,2]>.65)&(y[:,:,2]<1.02)&(x[ids,:,36]==0)
        rw=weight+.75*(seen[ids]&(y[:,:,1]>.5)&m[ids])+focus*passage
        if cfg.get("late_recovery_weight"):
            # A subsequent rear-wheel disturbance can resemble a new front event.
            # Supervise the past recovery state through that disturbance as well.
            past_recovery=usable[ids,:,1] & (y[:,:,1]>.5)
            sustained_stop=usable[ids,:,1] & (x[ids,:,36]>0.)
            rw=rw+cfg["late_recovery_weight"]*(past_recovery | sustained_stop)
        recovery=binary(pred[:,:,1],y[:,:,1],rw*usable[ids,:,1])
        conf=binary(pred[:,:,5],y[:,:,4],weight)
        travel=reg(pred[:,:,2],y[:,:,2],weight*m[ids],4.)
        peak=reg(pred[:,:,6],y[:,:,5],weight*m[ids],2.)
        movement=reg(pred[:,:,7],y[:,:,6],usable[ids,:,6],20.)
        stop=reg(pred[:,:,3],y[:,:,3],usable[ids,:,3],6.)
        margin=reg(pred[:,:,4],y[:,:,7],usable[ids,:,7],4.)
        loss=event+recovery*1.6+conf*.4+travel*2+peak*.65+movement+stop+.6*margin
        if cfg.get("dynamics",0.):
            dd=pred[:,1:,2]-pred[:,:-1,2]
            motion=reg(dd,y[:,1:,6],zone[ids,1:]&zone[ids,:-1],25.)
            loss=loss+cfg["dynamics"]*motion
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        if step%40==0 or step==cfg["est_steps"]-1:
            a=dict(step=step,loss=loss.item(),travel=travel.item(),recovery=recovery.item(),
                   brake=stop.item(),margin=margin.item(),grad=norm.item())
            log.append(a)
            print(a,flush=True)
    with torch.no_grad():
        p=model(x)[0]
        error=(p[:,:,2]-t[:,:,2])[zone]*B*1000
        dm=(p[b[:,0],b[:,1],4]-t[b[:,0],b[:,1],7])*B*1000
    write(out/"estimator.json",dict(n=len(xs),origins=sorted(set(groups)),n_brake=len(b),
          mae_s_mm=error.abs().mean().item(),mae_M_mm=dm.abs().mean().item(),epochs=log))

def opportunity(net,records,out):
    """Development diagnostic, not an online action selector. Match at the COMMON decision j."""
    pairs=[]
    immediate={}
    samples=[]
    with torch.no_grad():
        for stage,r,d in records:
            if r["road"]!="L" or not r.get("controlled") or "M_now_mm" not in r:
                continue
            q=r["proposal"]
            if q is None or not r["complete"] or r["redrive"] is not None:
                continue
            j=int(np.flatnonzero(d["override"])[0])
            # Pair only if the receiver history, pending action and navigation agree.
            key=(r["um"],j,sha256(d["base"][:j+1].tobytes()+d["nav"][:j+1].tobytes()).hexdigest())
            if q==j:
                immediate[key]=r["M_now_mm"]
            pred=net.estimator(torch.from_numpy(d["base"][:q+1])[None])[0][0].numpy()
            samples.append((stage,r,q,j,key,pred))
    for stage,r,q,j,key,pred in samples:
        wait=q-j
        if wait<0 or key not in immediate:
            continue
        spec=read(ROOT/stage/"launch.json")["cfg"]["cases"][r["slot"]]
        seq=[a for k in range(j,q) for start,end,a in spec["actions"] if start<=k<end]
        if len(seq)!=wait:
            continue
        pairs.append(dict(stage=stage,slot=r["slot"],um=r["um"],j=j,tag=r["tag"],alpha=seq,wait=wait,
            M_now=immediate[key],M_wait=r["M_now_mm"],cost=immediate[key]-r["M_now_mm"],
            support=bool(r.get("safe")),hold=bool(r["behavior"]),forecast=pred[j].tolist()))
    if not pairs:
        return
    # Learn the local effect of a specified intervention. Not fed to PPO or used for selection.
    x=torch.tensor([p["forecast"]+[p["wait"]/10.,sum(p["alpha"])/10.] for p in pairs],dtype=torch.double)
    y=torch.tensor([[float(p["support"]),p["cost"]/154.] for p in pairs],dtype=torch.double)
    with torch.random.fork_rng(devices=[]):
        head=torch.nn.Sequential(torch.nn.Linear(x.size(1),12),torch.nn.Tanh(),torch.nn.Linear(12,2)).double()
        opt=torch.optim.Adam(head.parameters(),lr=.01)
        for _ in range(200):
            a=head(x)
            loss=F.binary_cross_entropy_with_logits(a[:,0],y[:,0])+5*F.smooth_l1_loss(a[:,1],y[:,1],beta=.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
        for p,(logit,cost) in zip(pairs,head(x).detach()):
            p.update(fit_probability=float(logit.sigmoid()),fit_cost=float(cost*154))
        torch.save(head.state_dict(),out/"offline_wait.pt")
    write(out/"brake_pairs.json",pairs)


def demonstrations(net,records,cfg):
    tapes=[]
    labels={}
    rejects=Counter()
    for stage,r,d in records:
        if r["road"] not in cfg["roads"] or r["hu"] is None:
            continue
        safe=r.get("safe",False) and r["redrive"] is None and r["complete"]
        if not r["behavior"] and not (cfg.get("partial") and safe):
            rejects["failed"]+=1
            continue
        h=r["hu"]
        if h!=r["alert"]:
            rejects["early_override"]+=1
            continue
        end=len(d["base"])
        if not r["behavior"]:
            end=min(end,round((r["first_break"] or r["confirm"] or (r["zero"]*.05+.5))*20))
            rejects["tail_cut"]+=1
        if end<=h+1:
            continue
        if stage in cfg.get("skip_actor",[]):
            continue
        if r.get("tag") in cfg.get("skip_tags",[]):
            rejects["alternative_probe"]+=1
            continue
        start=h-WARM+1
        base=d["base"][:end-1]
        with torch.no_grad():
            est=net.estimator(torch.from_numpy(base)[None])[0][0].numpy()
        x=np.concatenate((base,est),axis=-1)[start:]
        k=np.arange(h+1,end)
        assert np.array_equal(d["issued"][k],k-1)
        alpha=d["applied"][k]
        assert np.array_equal(alpha==0,d["stop"][k-1])
        y=np.zeros((len(x),4))
        y[WARM-1:,0]=alpha==0
        y[WARM-1:,1]=alpha
        priority=cfg.get("priorities",{}).get(stage,1.)*cfg.get("road_weight",{}).get(r["road"],1.)
        if r.get("safe") and not r["behavior"]:
            priority*=cfg.get("prefix_weight",1.)
        # Classify duplicate decision histories without separating equivalent
        # double-precision pending ratios. Never round model inputs or packets.
        canonical=np.round(base,10) if cfg.get("merge_ulp") else np.concatenate((base,est),axis=1)
        key=sha256(canonical[:h].tobytes() if cfg.get("merge_ulp") else x[:WARM-1].tobytes())
        for j,q in enumerate(k,WARM-1):
            key.update(canonical[q-1].tobytes())
            if d["nav"][q]<=1.e-7:
                continue
            codes=labels.setdefault(key.digest(),[])
            phase=("onset" if q==h+1 else "first_stop" if q==r["zero"] else
                   "hold" if y[j,0] else "probe" if y[j,1]<.999 else
                   "resume" if y[j-1,1]<.999 else "pass")
            weight={"onset":4,"first_stop":16,"hold":.2,"probe":2,"resume":6,"pass":.12}[phase]
            if q-h<20:
                weight=max(weight,2)
            if q==r["zero"]:
                weight*=cfg.get("stop_weight",1.)
            elif 0<y[j,1]<.55:
                weight*=cfg.get("decel_weight",1.)
            elif phase=="resume":
                weight*=cfg.get("release_weight",1.)
            if phase=="hold" and r["behavior"]:
                weight*=cfg.get("hold_weight",1.)
            if cfg.get("tail_weight") and r["behavior"] and phase=="pass" and d["labels"][q-1,1]==1:
                weight*=cfg["tail_weight"]
            if r.get("controlled") and not y[j,0] and r["behavior"] and r["road"]!="L":
                # Consequences of recovery/restoration, including subsequent
                # decisions after a one-proposal intervention was handed back.
                first=int(np.argmax(d["override"]))
                if first<=q-1<first+10:
                    weight*=cfg.get("handoff_weight",1.)
            codes.append((y,j,weight*priority))
        tapes.append((x,y))
    # No contradictory supervision on identical causal histories.
    for rows in labels.values():
        if len({y[j,0] for y,j,w in rows})>1:
            rejects["stop_conflict"]+=len(rows)
            continue
        y,j,w=max(rows,key=lambda a:a[2])
        y[j,2]=w
        if not y[j,0]:
            if np.ptp([a[i,1]for a,i,_ in rows])<.08:
                y[j,3]=w
            else:
                rejects["speed_conflict"]+=len(rows)
    if not tapes:
        raise ValueError("No valid causal demonstrations")
    return tapes,rejects


def action_fit(net,records,cfg,out):
    tapes,rejects=demonstrations(net,records,cfg)
    x=padded([p[0]for p in tapes])
    y=padded([p[1]for p in tapes])
    if cfg.get("normalize",False):
        real=torch.cat([torch.as_tensor(p[0])[:,WIDTH:]for p in tapes])
        net.center[WIDTH:].copy_(real.mean(0))
        net.scale[WIDTH:].copy_(real.std(0).clamp(min=.05))
    lr=cfg.get("lr",.0008)
    params=[dict(params=net.correction.parameters(),lr=cfg.get("corr_lr",.004)),
            dict(params=[*net.core.parameters(),*net.stop.parameters(),*net.refiner.parameters(),net.pending_gain],lr=lr),
            dict(params=net.speed.parameters(),lr=cfg.get("speed_lr",lr*.5))]
    protected=cfg.get("protect_move",False)
    if protected:
        # Repair the STOP readout on physically supported histories, without
        # changing the incoming hidden states or the already learned MOVE law.
        assert not cfg["est_steps"] and not cfg.get("normalize")
        params=[*net.stop.parameters(),*net.refiner.parameters(),net.pending_gain]
        for p in net.parameters():
            p.requires_grad_(any(p is trainable for trainable in params))
        with torch.no_grad():
            previous,initial_mu,_,latent,_=net(x)
            fixed=previous-net.stop(latent).squeeze(-1)-net.refiner(latent).squeeze(-1)-net.pending_gain*x[...,WIDTH-1]
    optimizer=torch.optim.AdamW(params,eps=1.e-7,weight_decay=.0001)
    log=[]
    for step in range(cfg["fit_steps"]):
        idx=torch.randperm(len(x))[:cfg.get("batch",24)]
        length=max(len(tapes[i][0]) for i in idx)
        if protected:
            features=latent[idx,:length]
            stop=(fixed[idx,:length]+net.stop(features).squeeze(-1)+net.refiner(features).squeeze(-1)
                  +net.pending_gain*x[idx,:length,WIDTH-1])
            mu=initial_mu[idx,:length]
        else:
            stop,mu,*_=net(x[idx,:length])
        a,b,w,v=y[idx,:length].unbind(-1)
        bce=F.binary_cross_entropy_with_logits(stop,a,reduction="none")
        focus=cfg.get("focal",0.)
        ce=(bce*(1+focus*torch.square(1-torch.exp(-bce)))*w).sum()/w.sum().clamp(min=1)
        reg=(F.smooth_l1_loss(mu,b,reduction="none",beta=.05)*v).sum()/v.sum().clamp(min=1)
        loss=ce+cfg.get("move_weight",1.)*reg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if step%40==0 or step+1==cfg["fit_steps"]:
            with torch.no_grad():
                p,m,*_=net(x)
                a,b,w,v=y.unbind(-1)
                valid=w>0
                log.append(dict(step=step,ce=ce.item(),move=reg.item(),n=int(valid.sum()),
                   wrong=int((((p>=0)!=a.bool())&valid).sum()),miss=int(((p<0)&a.bool()&valid).sum()),
                   mae=(m.clamp(.05,1)-b).abs()[v>0].mean().item()))
                print(log[-1],flush=True)
    if protected:
        with torch.no_grad():
            current,check,*_=net(x)
            assert torch.equal(initial_mu,check)
            write(out/"movement_check.json",dict(sequences=len(x),max_mu_delta=0.,
                  max_logit_delta=float((current-previous).abs().max())))
    # Check gradients of the learned outputs with respect to all estimated coordinates.
    z=x[:,WARM-1:WARM+10].detach().clone().requires_grad_()
    h=net(x[:,:WARM-1])[-1].detach()
    s,m,*_=net(z,h)
    ds=torch.autograd.grad(s.sigmoid().sum(),z,retain_graph=True)[0]
    dm=torch.autograd.grad(m.sum(),z)[0]
    write(out/"fit.json",dict(traces=len(tapes),masked=rejects,log=log,
          stop_sensitivity=ds.abs().amax((0,1))[NX:].tolist(),
          mean_sensitivity=dm.abs().amax((0,1))[NX:].tolist()))


def train(out):
    cfg=read(out/"launch.json")["cfg"]
    torch.set_num_threads(cfg.get("threads",2))
    torch.manual_seed(cfg["seed"])
    assert digest(ROOT/cfg["model"])==cfg["sha"]
    net=load_net(ROOT/cfg["model"])
    items=list(examples(cfg))
    write(out/"sources.json",[dict(stage=s,slot=r["slot"],um=r["um"],road=r["road"],sha=r["record"]["sha"])for s,r,_ in items])
    if cfg["est_steps"]:
        estimator(net,items,cfg,out)
    opportunity(net,items,out)
    if cfg["fit_steps"]:
        action_fit(net,items,cfg,out)
    save_net(net,out/"trained.pt",cfg["sha"],recipe=cfg)
    write(out/"done.json",dict(n=len(items),positions=len(set(r["um"] for _,r,_ in items)),sha=digest(out/"trained.pt")))


if __name__=="__main__":
    train(Path(sys.argv[1]))
