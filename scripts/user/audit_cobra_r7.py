"""Independently verify the dispatch chain and replay complete R7 decision sequences."""
from plan_cobra_r7 import *
import numpy as np
import torch

from cobra_flex.patrol import command
from cobra_flex.axis_gru import load_policy, noise, WheelHistory
from cobra_flex.hybrid_gru import WARM
from score_cobra_r7 import score, enrich, reduced_packets
from record_cobra_r3 import restore
from ppo_cobra_r3 import gae

RADIUS=read(G01)["geometry"]["wheel_radius_m"]


def cars(tag):
    folder=stage_path(tag)
    rows=result(tag)
    if tag=="DY":
        for s in rows:
            d=restore(folder,s["record"])
            q=score(d,s["road"],RADIUS,10)
            for k in s.keys() & q.keys():
                assert s[k]==q[k],k
            s.update(q)
    return rows


def check_dispatch(d):
    n=len(d["wire"])
    k=np.flatnonzero(d["issued"]>=0)
    j=k-1
    assert np.array_equal(d["issued"][k],j) and (k>0).all()
    axes=np.ones((n,2))
    if "dispatched_axes" in d:
        axes[k]=d["proposal"][j,11:13]
        np.testing.assert_array_equal(d["dispatched_axes"],axes)
    else:
        axes[k]=d["proposal"][j,5:6]
    np.testing.assert_array_equal(command(np.repeat(axes,2,1)*d["nav"][:,None],RADIUS),d["wire"])
    lo,both=reduced_packets(d["wire"],command(d["nav"],RADIUS),d["issued"])
    assert not (both & ~lo).any()
    return j,k


@torch.no_grad()
def replay(net,d,draws,legacy):
    j,k=check_dispatch(d)
    if not len(j):
        return 0.,0
    assert j[0]>=WARM-1
    start=j[0]-WARM+1
    x=torch.from_numpy(d["x"][start:j[-1]+1])[None]
    lo,mu,val,axis,_=net.outputs(x)
    out=lambda y:y[0,WARM-1:]
    lo,mu,val,axis=map(out,(lo,mu,val,axis))
    sample=draws[j] if draws is not None else None
    stop=(lo>=0) if sample is None else sample[:,0]<lo.sigmoid()
    z=mu if sample is None else mu+net.logstd.exp()*sample[:,1]
    u=axis if sample is None or not net.split else axis+net.axis_logstd.exp()*sample[:,2]
    pred=torch.stack([lo,mu,val,stop.double(),z,torch.where(stop,0.,z.clamp(.05,1.))],1).numpy()
    q=d["proposal"][j]
    if legacy:
        pred[stop.numpy(),4]=0.
    error=float(abs(pred-q[:,:6]).max())
    if not legacy:
        error=max(error,float(abs(u.numpy()-q[:,7]).max()))
    assert error<1e-7,error
    return error,len(j)


def prefix(x,y):
    z=min(len(x["wire"]),len(y["wire"]))
    def first(mask):
        ids=np.flatnonzero(mask)
        return int(ids[0]) if ids.size else None
    w=first((x["wire"][:z]!=y["wire"][:z]).any(1))
    end=z if w is None else w+1
    f=first((x["fingerprint"][:end]!=y["fingerprint"][:end]).any(1))
    return dict(first_wire=w,compared=end,divergence=f,prefix_ok=f is None)


def audit(tag,base=None):
    cfg=result(tag,"launch.json")["cfg"]
    net=load_policy(ROOT/cfg["model"],cfg.get("arm","A"))
    assert digest(ROOT/cfg["model"])==cfg["sha"]
    training=cfg["kind"]=="ppo"
    if training:
        assert cfg["cases"]==panels()[cfg["group"]]
        summary=result(tag,"credit.json")
        draws=noise(cfg["seed"],cfg["batch"],len(summary))
        data=np.load(stage_path(tag)/"returns.npz",allow_pickle=False)
    else:
        summary=result(tag)
        if base:
            ref=result(base)
    verified=[]
    for i,s in enumerate(summary):
        assert key(s)==key(cfg["cases"][i]) and not s["controlled"]
        d=restore(stage_path(tag),s["record"])
        err,count=replay(net,d,draws[i] if training else None,tag=="DY")
        row=dict(stage=tag,slot=i,um=s["um"],road=s["road"],clock=cell(s),error=err,
                 executed=count,full="raw" in d)
        if "raw" in d:
            rec=score(d,s["road"],RADIUS,10)
            for k in s.keys() & rec.keys():
                assert s[k]==rec[k],(tag,i,k)
        if base:
            assert key(ref[i])==key(s)
            row.update(prefix(restore(stage_path(base),ref[i]["record"]),d))
        if training:
            if s["effective"]:
                tape=data[f"credit{i}"]
                assert len(tape)==count==s["effective"]
                j,k=tape[:,:2].astype(int).T
                assert np.array_equal(j+1,k) and np.array_equal(d["issued"][k],j)
                r=data[("old" if cfg["arm"]=="A" else "new")+str(i)]
                np.testing.assert_allclose(tape[:,2],r[k].sum(1))
                np.testing.assert_allclose(tape[:,3],gae(tape[:,2],d["proposal"][j,2],0.,.999,.997))
                np.testing.assert_allclose(r[k].sum(0),s["credited"])
                if s["road"]=="L" and s["lost"]:
                    assert k[-1]*.05<s["loss_s"]+1e-10 and r[k[-1],0]==-12
            else:
                assert count==0
        verified.append(row)
    if training:
        data.close()
    return verified


if __name__=="__main__":
    torch.set_num_threads(1)
    for tag in sys.argv[1:]:
        test=audit(tag)
        print(tag,len(test),sum(t["executed"] for t in test),max(t["error"] for t in test))
