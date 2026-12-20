"""R3V2 transfer and operational admission tests, before any mixed-action rollout."""
import sys
from pathlib import Path
import numpy as np
import torch

from cobra_r3_config import *
from cobra_flex.hybrid_gru import load_net as old_load, WIDTH
from cobra_flex.distance_gru import migrate,load_net,save_net,History,NE,NX
from record_cobra_r3 import restore


def transfer(out):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    net=migrate(OLD)
    old=old_load(OLD)
    source=HIST/"fork10"
    error=[]
    with torch.no_grad():
        for r in read(source/"vehicles.json")[:5]:
            assert r["um"]==0
            d=restore(source,r["record"])
            h=(r["hu"] or 100)-39
            x=torch.from_numpy(d["x"][h:])[None]
            ext=torch.cat((x,torch.randn((1,x.shape[1],NX+NE-WIDTH),dtype=torch.double)),2)
            a=old(x)
            z=net(ext)
            error.append(max(float(abs(p-q).max()) for p,q in zip(a,z)))
            assert (a[0].sign()==z[0].sign()).all()
    assert max(error)<1e-9
    p=out/"init.pt"
    save_net(net,p,SHA)
    assert load_net(p).core.input_size==NX+NE
    print("Migration",error,digest(p))
    return dict(max_error=max(error),sha=digest(p),source=SHA)


def causality(path):
    from ppo_cobra_r3 import credit, horizon, gae
    from cobra_flex.hybrid_gru import likelihood
    def example(loss):
        return dict(case=dict(road="L"),score=dict(loss_s=loss),wire=np.zeros((160,4)),
                    issued=np.arange(160)-1,active=np.ones(160,bool),applied=np.zeros(160),
                    proposal=np.zeros((160,7)),override=np.zeros(160,bool))
    d=example(.15)
    parts=np.zeros((160,1))
    parts[2]=-12.
    parts[3]=10.
    neighbor=example(None)
    neighbor["case"]["road"]="S06"
    j,r=credit(d,parts)
    assert j.tolist()==[0,1] and r.tolist()==[0.,-12.]
    np.testing.assert_allclose(gae(r,np.zeros_like(r),0.,1.,1.),[-12.,-12.])
    assert horizon(example(.1505))==4 and horizon(example(.05))==1
    assert len(credit(example(None),parts)[0])==159 and len(credit(neighbor,parts)[0])==159
    assert not len(credit(example(.05),parts)[0])
    net=load_net(path)
    record=read(ROOT/"mesh/vehicles.json")
    item=next(r for r in record if r["road"]=="L" and r["alert"] is not None)
    d=restore(ROOT/"mesh",item["record"])
    k=item["alert"]
    x=torch.from_numpy(d["base"])[None]
    with torch.no_grad():
        y=net.estimator(x)[0]
        changed=x.clone()
        changed[:,k+1:]+=5.
        assert torch.equal(net.estimator(changed)[0][:,:k+1],y[:,:k+1])
        h=torch.cat((x,y),dim=2)[:,k-39:]
        a=net(h)
        state=net(h[:,:39])[-1]
        for j in range(39,len(h[0])):
            p,state=net.decide(h[:,j:j+1],state)
            np.testing.assert_allclose(p[0,:3],[q[0,j].item() for q in a[:3]],rtol=0,atol=1e-10)
        d["raw"].fill(10.)
        np.testing.assert_allclose(a[0].numpy(),net(h)[0].numpy(),rtol=0,atol=0)
    return dict(credit=True,terminal=True,neighbor=True,causal=True,one_pass=True)


def score_sanity():
    """Credit sanity only, not manufactured outcomes for training or qualification."""
    from ppo_cobra_r3 import rewards
    def total(road,passed=False,zero=None,restart=None,failure=False,crawl=False):
        n=300
        dx=np.full(n,.0001 if crawl else .01)
        a=np.ones(n)
        if zero is not None:
            end=n if restart is None else restart
            a[zero:end]=0.
            dx[zero:end]=0.
        L=road=="L"
        safe=L and not failure and zero is not None
        s=dict(zero=zero,lost=failure,rear_geom=9.,rear_tile=None,loss_s=9. if failure else None,
               upstream=not failure,redrive=restart,safe=safe,behavior=passed,margin_mm=30.,
               confirm=8. if safe else None,proposal=None if zero is None else zero-1)
        trace=dict(score=s,wire=np.zeros((n,4)),case=dict(road=road),ref=np.full(n,.2),dx=dx,applied=a)
        return float(rewards(trace).sum())
    results=dict(pass_short=total("S06",True),stop_short=total("S06",zero=130),
                 crawl=total("S06",crawl=True),tail=total("S06",zero=297),
                 lost=total("L",failure=True),brake=total("L",True,130),
                 restart=total("L",zero=130,restart=220),break_hold=total("L",zero=130))
    assert min(results["pass_short"],results["brake"])>5.
    assert max(results[k] for k in ("stop_short","crawl","tail","lost","restart"))<0.
    assert results["break_hold"]<results["brake"]
    return results


def deployment_check(path):
    """Deterministic local sensitivity in real development sequences, not extra training."""
    net=load_net(path)
    evidence=[]
    for row in read(ROOT/"courseZ/pure_00/vehicles.json"):
        if row["road"] not in ("S06","L") or row["hu"] is None:
            continue
        data=restore(ROOT/"courseZ/pure_00",row["record"])
        h=row["hu"]
        end=min(len(data["base"]),h+22)
        with torch.no_grad():
            x=torch.from_numpy(data["base"][:end])[None]
            p=net.estimator(x)[0]
            features=torch.cat((x,p),dim=-1)[:,h-39:]
            assert torch.isfinite(features).all()
            stop,move,*_=net(features)
            # Perturb the estimated coordinates one at a time, not simulator truth.
            for label,key in (("rho",2),("margin",4)):
                modified=features.clone()
                modified[:,39:,NX+key]+=.02
                logit,mu,*_=net(modified)
                evidence.append(dict(slot=row["slot"],road=row["road"],field=label,
                            max_stop_delta=float((stop.sigmoid()-logit.sigmoid()).abs().max()),
                            max_mu_delta=float((move-mu).abs().max())))
    assert evidence and all(max(v["max_stop_delta"],v["max_mu_delta"])>0 for v in evidence)
    return dict(training=False,sha=digest(path),perturbation_B=.02,local=evidence)


def tests(out):
    for grid,roads in ROADS.items():
        for road in roads:
            tiles=layout(road,grid)
            assert len(tiles)==grid
            assert [r[:-1] for r in tiles]==[r[:-1] for r in layout("D",grid)]
            for side in (-1,1):
                half=[r for r in tiles if r[3]<side<r[4]]
                assert all(a[2]==b[1]for a,b in zip(half,half[1:]))
                assert all((r[5]=="O070")==(.30<=r[1]<r[2]<=.30+LENGTHS[road]/1000+1e-9)
                           for r in half if road!="D")
    for u in GROUPS["V"]+GROUPS["H"]:
        try:
            guard_training(u,"ABC")
        except ValueError:
            continue
        raise AssertionError("reserved origin")
    return dict(layout=True,split=True)


if __name__=="__main__":
    out=Path(sys.argv[1])
    cfg=read(out/"launch.json")["cfg"]
    done=tests(out)
    if cfg.get("transfer"):
        done.update(transfer(out))
    if cfg.get("model"):
        done.update(causality(ROOT/cfg["model"]))
    if cfg.get("finalists"):
        done["scores"]=score_sanity()
        done["sensitivity"]=[deployment_check(ROOT/p) for p in cfg["finalists"]]
    write(out/"done.json",done)
