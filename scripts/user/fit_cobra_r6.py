"""One supervised fit per registered development round, no action-time rules."""
from collections import Counter,defaultdict
import torch
from torch.nn import functional as F
from cobra_r6_config import *
bind()
from cobra_flex.distance_gru import save_net
from policy_cobra_r6 import load_net,extend,LocalMove
from cobra_flex.patrol import command
from data_cobra_r6 import cohort,OLD_ALLOWED
from evidence_cobra_r6 import supervision
from fit_cobra_r5 import features


def correct(net,vectors,labels,cfg):
    net.requires_grad_(False)
    net.refiner.requires_grad_(True)
    net.correction[-1].requires_grad_(True)
    # Only the MOVE row of the shared final matrix. Adam on a fresh optimizer has zero STOP moments.
    for param in net.correction[-1].parameters():
        param.register_hook(lambda g:torch.cat((torch.zeros_like(g[:1]),g[1:]),0))
    opt=torch.optim.Adam([dict(params=list(net.refiner.parameters()),lr=cfg["lr"]),
                          dict(params=list(net.correction[-1].parameters()),lr=cfg["move_lr"])],eps=1.e-8)
    local=isinstance(net.correction,LocalMove)
    if local:
        net.correction.coeff.requires_grad_(True)
        opt.add_param_group(dict(params=[net.correction.coeff],lr=cfg["local_lr"]))
    repair=True
    params=[p for g in opt.param_groups for p in g["params"]]
    assert set(id(p) for p in params)==set(id(p) for p in net.parameters() if p.requires_grad)
    initial=torch.nn.utils.parameters_to_vector(params).detach().clone()
    x=torch.stack([vectors[q["sample"],q["j"]] for q in labels])
    orig=(x[:,-2:]+net.correction(x[:,:-2])).detach()
    radial=net.correction.radial(x[:,:-2]).detach() if local else None
    old_refiner=net.refiner(x[:,:64]).detach() if repair else None
    group=defaultdict(list)
    for i,row in enumerate(labels):
        group[row["grade"]].append(i)
    assert all(group[k] for k in ("preserve","safe","entry"))
    rates={}
    weights=torch.zeros(len(labels),dtype=x.dtype)
    for k,ids in group.items():
        by=defaultdict(float)
        positions=defaultdict(set)
        for i in ids:
            q=labels[i]
            parent=q["parent"],q["road"],q["clock"]
            positions[q["um"]].add(parent)
            by[q["um"],parent]+=q["w"]
        for i in ids:
            q=labels[i]
            parent=q["parent"],q["road"],q["clock"]
            u=q["um"]
            weights[i]=q["w"]/by[u,parent]/len(positions[u])/len(positions)
        assert abs(float(weights[ids].sum())-1)<1e-8
        rates[k]=dict(n=len(ids),positions=len(positions),parents=len(by),stop=sum(labels[i]["target"]==0 for i in ids),
                      measured_speed=sum(labels[i]["speed"] for i in ids),
                      front_recovered=sum(labels[i]["front_recovered"] for i in ids),
                      history=len({labels[i]["key"] for i in ids}))
    a=torch.tensor([q["target"] for q in labels],dtype=x.dtype)
    speed=torch.tensor([q["speed"] for q in labels],dtype=x.dtype)
    alt=torch.tensor([q["other"] or 0. for q in labels],dtype=x.dtype)
    stop=(a==0).to(x.dtype)
    def evaluate():
        if local:
            y=torch.nn.Sequential.forward(net.correction,x[:,:-2])
            r=radial@net.correction.coeff
            v=x[:,-2:]+y+torch.stack((torch.zeros_like(r),r),-1)
        else:
            v=x[:,-2:]+net.correction(x[:,:-2])
        if repair:
            ds=net.refiner(x[:,:64])-old_refiner
            v=v+torch.cat((ds,torch.zeros_like(ds)),1)
        logit,mu=v.unbind(-1)
        ce=F.binary_cross_entropy_with_logits(logit,stop,reduction="none")
        reg=F.smooth_l1_loss(mu,a,beta=.05,reduction="none")
        value=ce+cfg["speed_scale"]*reg*speed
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
    radius=read(G01)["geometry"]["wheel_radius_m"]
    def action(x):
        return 0. if x[0]>=0 else float(x[1].clamp(.05,1))
    for q,b,c in zip(labels,orig,v.detach(),strict=True):
        q.update(before_alpha=action(b),after_alpha=action(c),wire_before=command(q["nav"]*action(b),radius),
                 wire_after=command(q["nav"]*action(c),radius),before=b.sigmoid()[0].item(),after=c.sigmoid()[0].item(),mu_before=b[1].item(),mu_after=c[1].item())
    return dict(counts=rates,trace=trace,parameter_delta=delta)


def train(out):
    cfg=read(out/"launch.json")["cfg"]
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    assert cfg["model"] in (BASELINE,"fitA/trained.pt") and digest(ROOT/cfg["model"])==cfg["sha"]
    net=load_net(ROOT/cfg["model"])
    trainable=("correction.2.","refiner.")
    initial_stop=[t[0].detach().clone() for t in net.correction[-1].parameters()]
    frozen={k:v.clone() for k,v in net.state_dict().items() if not k.startswith(trainable)}
    samples=list(cohort(True,OLD_ALLOWED,{}))+list(cohort(False,cfg["stages"],cfg["audits"]))
    write(out/"sources.json",[dict(stage=r["path"],slot=r["slot"],um=r["um"],road=r["road"],
          version=r["version"],sha=r["record"]["sha"]) for r,_ in samples])
    labels,reject,comp=supervision(samples)
    write(out/"comparisons.json",comp)
    print(Counter(t["grade"] for t in labels),reject,flush=True)
    with torch.no_grad():
        # Replay Y's estimator and hidden history. If B inherits A, substitute only A's refiner
        # in the cached uncorrected STOP logit; the backbone still has to match Y exactly.
        y=load_net(ROOT/BASELINE)
        assert all(torch.equal(y.state_dict()[k],v) for k,v in frozen.items())
        vectors=features(samples,labels,[],y)
        if cfg["model"]!=BASELINE:
            batch=torch.stack(list(vectors.values()))[:,:64]
            delta=(net.refiner(batch)-y.refiner(batch)).ravel()
            for z,t in zip(vectors.values(),delta,strict=True):
                z[-2]+=t
    basis=extend(net,vectors,labels) if cfg.get("local_lr") else None
    if basis:
        assert not net.correction.coeff.any()
    outcome=correct(net,vectors,labels,cfg)
    if basis:
        outcome.update(local=dict(**basis,norm=float(net.correction.coeff.detach().norm())))
    write(out/"learning.json",labels)
    assert all(torch.equal(net.state_dict()[k],v) for k,v in frozen.items())
    assert all(torch.equal(a,b[0]) for a,b in zip(initial_stop,net.correction[-1].parameters()))
    save_net(net,out/"trained.pt",cfg["sha"],recipe=cfg)
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in load_net(out/"trained.pt").state_dict().items())
    write(out/"done.json",dict(**outcome,masks=reject,n=len(samples),
             positions=len(set(r["um"] for r,_ in samples)),sha=digest(out/"trained.pt")))


if __name__=="__main__":
    train(Path(sys.argv[1]))
