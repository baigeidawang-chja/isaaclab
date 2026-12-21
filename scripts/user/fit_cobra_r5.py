"""R5: learn from verified continuations, preserving Y's frozen recurrent representation."""
from collections import Counter,defaultdict
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cobra_r5_config import *
bind()
from cobra_flex.distance_gru import load_net,save_net,NX,WARM
from data_cobra_r5 import cohort,contrast,keys,is_plan,OLD_ALLOWED,restarted_before_loss


def supervision(samples,options,repair=False):
    positive=defaultdict(list)
    changes=defaultdict(list)
    rejects=Counter()
    for i,(r,d) in enumerate(samples):
        if r["hu"] is None or r["alert"]!=r["hu"] or not r["complete"]:
            continue
        start=r["j"] if r["controlled"] else r["hu"]
        plan=is_plan(r)
        genuine=r["version"]==SHA and not r["controlled"]
        anchor=genuine and (r["behavior"] or r["road"]=="L" and r["safe"] and r["redrive"] is None)
        restart=r["road"]=="L" and restarted_before_loss(r)
        if not (anchor or r["behavior"] or restart):
            continue
        for j,key in enumerate(keys(d["base"][:min(320,len(d["base"])-1)])):
            if j<start or (j+1)*100>r["scored"] or d["nav"][j+1]<=1.e-7:
                continue
            assert d["issued"][j+1]==j
            a=float(d["applied"][j+1])
            if restart and j+1==r["redrive"] and not d["override"][j]:
                assert a>0 and r["zero"]<=j and d["applied"][j]==0
                changes[key].append((i,j))
            if not (r["behavior"] or anchor):
                continue
            if not r["behavior"] and j+1>r["zero"]:
                continue
            if plan and not a and j+1!=r["zero"]:
                continue
            phase=("first_stop" if r["zero"]==j+1 else "hold" if a==0 else
                   "release" if a>=.999 and d["applied"][j]<.999 else "onset" if j==r["hu"] else
                   "track" if a>=.999 else "probe")
            if phase in ("hold","track") and j-start>32 and (j-start)%8:
                continue
            w=dict(first_stop=16,release=6,onset=4,hold=.25,track=.12,probe=2)[phase]
            front=bool(d["support"][j] and d["labels"][j,1]==1)
            positive[key].append((i,j,a,anchor,plan,phase,w*(.16 if plan else 1.),front))

    # A current handback is evidence about that continuation only. Protect the
    # demonstrated Y action if agreeing successors from other policies are absent.
    labels=[]
    for key in sorted(set(positive)|set(options)|set(changes)):
        ex=positive[key]
        pair=options.get(key,[])
        # Never anchor the timing of a failed hold against a measured
        # successful handback. The protection outcome itself is retained.
        if repair and any(x["grade"]=="hold" for _,_,x in pair):
            ex=[v for v in ex if samples[v[0]][0]["behavior"]]
        if any(not a[4] for a in ex):
            ex=[a for a in ex if not a[4]]
        ref=[v for v in ex if v[3]]
        pref=[(i,j,x["a"]) for i,j,x in pair]
        drive=[(i,j,0.) for i,j in changes[key]]
        active=[v[:3] for v in ex]+pref+drive
        if len({a==0 for _,_,a in active})>1:
            # Never resolve an ambiguity by the hidden band length.
            byroad=defaultdict(set)
            for i,j,a in active:
                byroad[samples[i][0]["road"]].add(round(a,8))
            shared=set.intersection(*byroad.values())-{0.}
            if len(byroad)>1 and len(shared)==1:
                ex=[v for v in ex if round(v[2],8) in shared]
                pair=[t for t in pair if round(t[2]["a"],8) in shared]
                drive=[]
            elif pref and len({a==0 for _,_,a in pref})==1 and not ref and len(byroad)==1 and not drive:
                ex=[v for v in ex if (v[2]==0)==(pref[0][-1]==0)]
            else:
                rejects["conflict"]+=1
                continue
        vals=[v[2] for v in ex]+[t[2]["a"] for t in pair]
        move=bool(vals and min(vals)>0 and np.ptp(vals)<.08)
        if vals and min(vals)>0 and not move:
            rejects["mask_speed"]+=1
        def add(i,j,a,group,phase,w=1.,valid=move):
            r,d=samples[i]
            labels.append(dict(key=key.hex(),sample=i,j=j,um=r["um"],road=r["road"],stage=r["path"],
                            slot=r["slot"],version=r["version"],target=a,grade=group,phase=phase,
                            w=w,speed=bool(valid),front_recovered=bool(d["support"][j] and d["labels"][j,1]==1)))
        if drive:
            add(*drive[0],"restart","restart",valid=False)
        if pair and all(v[2]["a"]>0 for v in pair) and len({round(v[2]["a"],8) for v in pair})>1:
            move=False
        if pair:
            # One vote per history; retain the most specific observed comparison.
            i,j,t=min(pair,key=lambda row:(["safe","pass","hold"].index(row[2]["grade"]),
                                         row[2]["parent"].startswith("R4/"),row[2]["version"]!=SHA,
                                         samples[row[0]][0]["controlled"]))
            add(i,j,t["a"],t["grade"],"choice")
        if ex:
            i,j,a,keep,plan,phase,w,front=max(ex,key=lambda v:(v[3],not v[4],not samples[v[0]][0]["controlled"]))
            if samples[i][0]["behavior"]:
                add(i,j,a,"demo",phase,w)
            if keep:
                add(i,j,a,"preserve",phase,w,valid=a>0)
    return labels,rejects


def relative(labels,options,samples):
    # STOP and a fast MOVE can both dominate a particular slower MOVE. Do
    # not call this a binary STOP target. Remove packet ties and conflicting
    # orderings across any indistinguishable prefixes.
    for key,choices in options.items():
        if len({t["road"] for _,_,t in choices})>1:
            continue
        preferred={t["wire"] for _,_,t in choices}
        rejected={t["other_wire"] for _,_,t in choices}
        if preferred & rejected:
            continue
        seen=set()
        for i,j,t in choices:
            k=(t["wire"],t["other_wire"])
            if k in seen or t["grade"]!="safe":
                continue
            seen.add(k)
            r=samples[i][0]
            labels.append(dict(key=key.hex(),sample=i,j=j,um=r["um"],road=r["road"],stage=r["path"],
                        slot=r["slot"],version=r["version"],target=t["a"],other=t["other"],
                        grade="relative",phase="pair",w=1./len(choices),speed=False,
                        front_recovered=t["recovered"]))


@torch.no_grad()
def features(samples,labels,distances,net):
    ids=defaultdict(set)
    for row in labels:
        ids[row["sample"]].add(row["j"])
    for q in distances:
        ids[q["source"]].add(q["j"])
    vectors={}
    for i,ticks in ids.items():
        r,d=samples[i]
        start=r["hu"]-WARM+1
        assert start>=0 and min(ticks)>=r["hu"]
        b=torch.from_numpy(d["base"][:max(ticks)+1])
        aux=net.estimator(b[None])[0][0]
        x=torch.cat((b,aux),1)[None,start:]
        lo,mu,_,state,_=net(x)
        f=torch.cat((state,((x-net.center)/net.scale).clamp(-6,6)[...,NX:]),-1)
        base=torch.stack((lo,mu),dim=-1)-net.correction(f)
        for j in ticks:
            vectors[i,j]=torch.cat((f[0,j-start],base[0,j-start]))
            if r["version"]==SHA:
                assert np.allclose(aux[j].numpy(),d["est"][j],atol=1e-8)
                assert abs(lo[0,j-start].item()-d["proposal"][j,0])<1e-7
                assert abs(mu[0,j-start].item()-d["proposal"][j,1])<1e-7
    return vectors

def opportunity(vectors,rows,out):
    # Descriptive two-output regression only: remaining clearance and the observed cost of waiting.
    if not rows:
        return None
    x=torch.stack([vectors[t["source"],t["j"]][:-2] for t in rows])
    a=torch.tensor([[r["action"],float(r["tag"]=="p3"),1.] for r in rows],dtype=x.dtype)
    z=torch.cat((x,a,x*a[:,:1]),1)
    y=torch.tensor([[r["now_mm"],r["cost_mm"]] for r in rows],dtype=x.dtype)
    w=torch.linalg.solve(z.T@z+.05*torch.eye(z.shape[-1]),z.T@y)
    fit=z@w
    for i,t in enumerate(rows):
        t["fitted_clearance"],t["fitted_cost"]=fit[i].tolist()
    write(out/"opportunity.json",rows)
    torch.save(w,out/"distance_only.pt")
    return dict(pairs=len(rows),n_histories=len(set(r["key"] for r in rows)),mae_mm=(fit-y).abs().mean(0).tolist(),
                note="In-sample only; frozen representations. No path to actor.")


def correct(net,vectors,labels,cfg):
    net.requires_grad_(False)
    repair=cfg.get("split_heads",False)
    if repair:
        # Per-channel gradient scaling with Adam is not a learning-rate
        # constraint. Isolate the STOP-only readout and slow the shared path.
        net.correction[-1].requires_grad_(True)
        net.refiner.requires_grad_(True)
        opt=torch.optim.Adam([dict(params=list(net.refiner.parameters()),lr=cfg["lr"]),
                        dict(params=list(net.correction[-1].parameters()),lr=cfg["move_lr"])],eps=1.e-8)
    else:
        net.correction.requires_grad_(True)
        opt=torch.optim.Adam(net.correction.parameters(),lr=cfg["lr"],eps=1.e-8)
    params=[p for g in opt.param_groups for p in g["params"]]
    assert set(id(p) for p in params)==set(id(p) for p in net.parameters() if p.requires_grad)
    initial=torch.nn.utils.parameters_to_vector(params).detach().clone()
    x=torch.stack([vectors[q["sample"],q["j"]] for q in labels])
    orig=(x[:,-2:]+net.correction(x[:,:-2])).detach()
    old_refiner=net.refiner(x[:,:64]).detach() if repair else None
    group=defaultdict(list)
    for i,row in enumerate(labels):
        group[row["grade"]].append(i)
    assert all(group[k] for k in ("preserve","demo","safe","hold","pass"))
    rates={}
    weights=torch.zeros(len(labels),dtype=x.dtype)
    for k,ids in group.items():
        by=defaultdict(float)
        for i in ids:
            by[labels[i]["um"]]+=labels[i]["w"]
        for i in ids:
            q=labels[i]
            weights[i]=q["w"]/by[q["um"]]/len(by)
        rates[k]=dict(n=len(ids),positions=len(by),stop=sum(labels[i]["target"]==0 for i in ids),
                      measured_speed=sum(labels[i]["speed"] for i in ids),
                      front_recovered=sum(labels[i]["front_recovered"] for i in ids),
                      history=len({labels[i]["key"] for i in ids}))
    a=torch.tensor([q["target"] for q in labels],dtype=x.dtype)
    speed=torch.tensor([q["speed"] for q in labels],dtype=x.dtype)
    alt=torch.tensor([q.get("other",0.) for q in labels],dtype=x.dtype)
    stop=(a==0).to(x.dtype)
    def evaluate():
        v=x[:,-2:]+net.correction(x[:,:-2])
        if repair:
            ds=net.refiner(x[:,:64])-old_refiner
            v=v+torch.cat((ds,torch.zeros_like(ds)),1)
        logit,mu=v.unbind(-1)
        ce=F.binary_cross_entropy_with_logits(logit,stop,reduction="none")
        reg=F.smooth_l1_loss(mu,a,beta=.05,reduction="none")
        value=ce+reg*speed
        losses={k:torch.dot(value[ids],weights[ids]) for k,ids in group.items()}
        if "relative" in group:
            # A smooth compatibility ordering, not a calibrated failure probability.
            idx=group["relative"]
            def gap(cmd):
                return torch.where(cmd==0,logit, -4.*F.smooth_l1_loss(mu,cmd,beta=.1,reduction="none"))
            losses["relative"]=torch.dot(F.softplus(.3-gap(a)[idx]+gap(alt)[idx]),weights[idx])
        # Trust only the actually successful Y history. Clipped mean is the deployed ratio.
        ids=group["preserve"]
        gap=(mu.clamp(.05,1)-orig[:,1].clamp(.05,1))*speed
        trust=ce+cfg["speed_trust"]*gap.square()
        if repair:
            # Keep the observed sign on successful early decisions. Penalize
            # lost margin more heavily than changes far from the decision surface.
            margin=(stop*2-1)*logit
            trust=trust+8*F.relu(.35-margin).square()
        losses["preserve"]=torch.dot(trust[ids],weights[ids])+trust[ids].max()*.6
        return losses,v

    trace=[]
    for it in range(cfg["steps"]+1):
        losses,v=evaluate()
        if it==0:
            assert torch.equal(orig,v)
        loss=sum(cfg["weights"][k]*l for k,l in losses.items())
        if it%40==0 or it==cfg["steps"]:
            norm={}
            for k,t in losses.items():
                grads=torch.autograd.grad(t,params,retain_graph=True)
                norm[k]=sum(float(g.square().sum()) for g in grads)**.5
            trace.append(dict(step=it,total=loss.item(),grad=norm,loss={k:t.item() for k,t in losses.items()}))
            print(trace[-1],flush=True)
        if it==cfg["steps"]:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
    delta=float((torch.nn.utils.parameters_to_vector(params).detach()-initial).norm())
    assert delta>0 and trace[0]["grad"]["safe"]>0 and not torch.equal(v,orig)
    for q,b,c in zip(labels,orig,v.detach(),strict=True):
        q.update(before=b.sigmoid()[0].item(),after=c.sigmoid()[0].item(),mu_before=b[1].item(),mu_after=c[1].item())
    return dict(counts=rates,trace=trace,parameter_delta=delta)


def train(out):
    cfg=read(out/"launch.json")["cfg"]
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    assert cfg["model"]==BASELINE and digest(ROOT/BASELINE)==cfg["sha"]==SHA
    net=load_net(ROOT/BASELINE)
    trainable=("correction.2.","refiner.") if cfg.get("split_heads") else ("correction.",)
    frozen={k:v.clone() for k,v in net.state_dict().items() if not k.startswith(trainable)}
    samples=list(cohort(True,OLD_ALLOWED,{}))+list(cohort(False,cfg["stages"],cfg["audits"]))
    write(out/"sources.json",[dict(stage=r["path"],slot=r["slot"],um=r["um"],road=r["road"],
          version=r["version"],sha=r["record"]["sha"]) for r,_ in samples])
    options,comp,dists=contrast(samples)
    write(out/"comparisons.json",comp)
    labels,reject=supervision(samples,options,cfg.get("split_heads",False))
    relative(labels,options,samples)
    print(Counter(t["grade"] for t in labels),reject,flush=True)
    vectors=features(samples,labels,dists,net)
    measured=opportunity(vectors,dists,out)
    outcome=correct(net,vectors,labels,cfg)
    write(out/"learning.json",labels)
    assert all(torch.equal(net.state_dict()[k],v) for k,v in frozen.items())
    save_net(net,out/"trained.pt",cfg["sha"],recipe=cfg)
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in load_net(out/"trained.pt").state_dict().items())
    write(out/"done.json",dict(**outcome,masks=reject,measurement=measured,n=len(samples),
             positions=len(set(r["um"] for r,_ in samples)),sha=digest(out/"trained.pt")))


if __name__=="__main__":
    train(Path(sys.argv[1]))
