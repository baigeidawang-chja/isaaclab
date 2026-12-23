"""Causal replay and paired-prefix audit. Does not dispatch any motion."""
from measure import *
from weights import make,restrict
from cobra_flex.rl4i1v2.policy import AgentPPO,Inputs,wheels,UNIT,BASIS
from collections import Counter
import torch


def diff(a,b):
    size=min(len(a),len(b))
    return index((a[:size]!=b[:size]).reshape(size,-1).any(axis=1))


def prefix(x,y):
    p=diff(x["wire"],y["wire"])
    r=diff(x["rx"],y["rx"])
    s=diff(x["raw"],y["raw"])
    return dict(first_packet=p,first_rx=r,first_state_step=s,
                before_equal=p is not None and (r is None or r>p) and (s is None or s>=100*p))


def packets(c,o,d,cfg,net):
    agent=AgentPPO(net,c["seed"],cfg["stage"]=="train",cfg["threshold"])
    inp=Inputs()
    modal=[]
    err=0.
    for k,r in enumerate(o):
        wire=d["wire"][k]
        if r["src"] in ("C","C0","single"):
            assert o[k-1]["task"]==r["task"] and r["issued"]==k-1
            assert o[k-1]["d"] in (0,1) and wire.min()>=0
            base=np.array(r["nominal"])
            modal.append((wire-base)@BASIS.T/4)
        elif r["src"]=="PPO_STOP_ACK":
            assert not wire.any() and o[k-1]["d"]==2 and r["issued"]==k-1
        if "d" in r:
            assert r["phase"] in ("forward","trial","final") and r["ref"]>0
        x=inp(k,d["rx"][k],wire,r["original"],r["ref"],r["ref_yaw"],r["phase"],d["obs"][k,44:47])
        assert np.array_equal(x,d["obs"][k])
        a=agent.step(x,"d" in r,r.get("bonus",0.))
        if "d" in r:
            assert a["d"]==r["d"]
            err=max(err,abs(a["lp"]-r["lp"]),max(abs(np.array(a["z"])-r["z"])))
    assert err<1e-4
    return dict(applied=len(modal),log_max_error=err,rank=int(np.linalg.matrix_rank(modal,tol=1e-7)) if modal else 0,
                effects=(np.abs(modal)>1e-7).mean(axis=0).tolist() if modal else [],
                senders=dict(Counter(r["src"] for r in o)),phases=dict(Counter(r["phase"] for r in o)))


@torch.no_grad()
def audit(tag):
    folder=ROOT/tag
    cfg=read(folder/"launch.json")
    restrict(folder)
    with np.load(folder/"settled.npz") as z:
        poses=z["raw"]
    nets={name:make(name)[0].eval() for name in cfg["weights"]}
    tests={}
    pairs=[]
    # Release per-pair raw buffers instead of loading a large GPU batch onto the host.
    for i,c,o,d in verified(tag):
        if c.get("checkpoint") or (cfg["stage"]=="train" and c["method"]=="C"):
            tests[i]=packets(c,o,d,cfg,nets[c.get("checkpoint",next(iter(nets)))])
        for j,b in enumerate(cfg["cases"][:i]):
            if b["offset"]!=c["offset"] or (b["scene"]!=c["scene"] and
               not (b["method"]==c["method"] and {b["scene"],c["scene"]} in ({"S5","S6"},{"S2","S4"}))):
                continue
            _,u=load_slot(folder,j)
            rec=prefix(d,u)
            rec.update(left=b["name"],right=c["name"],settled_equal=np.array_equal(poses[:,i],poses[:,j]))
            pairs.append(rec)
            del u
    put(folder/"audit.json",dict(replay=tests,pairs=pairs))
    print(tag,len(tests),len(pairs),sum(p["before_equal"] and p["settled_equal"] for p in pairs))


if __name__=="__main__":
    audit(sys.argv[1])
