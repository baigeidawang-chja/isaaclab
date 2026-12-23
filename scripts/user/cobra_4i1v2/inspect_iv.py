"""Independent replay, decision-frequency and action-authority checks. Never fits."""
from measure import *
from weights import make,restrict
import torch
from cobra_flex.rl4i1v2.policy import wheels, BASIS
from light import load
from collections import Counter


def episode(folder,i):
    if (folder/f"slot{i:02d}/steps.gz").exists():
        return load(folder,i)
    return load_slot(folder,i)


@torch.no_grad()
def distribution(net,obs):
    x=torch.as_tensor(obs)[None]
    logits,m,v,_=net(x)
    if hasattr(net,"duration"):
        f,_=net.duration.features(x)
        logits=logits+net.duration.mix(f)
    return logits[0],m[0],v[0]


@torch.no_grad()
def check(tag):
    folder=ROOT/tag
    cfg=read(folder/"launch.json")
    report=read(folder/"analysis.json")
    restrict(folder)
    models={}
    for key,digest in cfg["weights"].items():
        assert sha(ROOT/"weights"/(key+".pt"))==digest
        net=make(key)[0].eval()
        net.logstd.add_(np.log(cfg.get("noise",1.)))
        models[key]=net
    out=[]
    for i,c in enumerate(cfg["cases"]):
        if "checkpoint" not in c and c["method"]!="C":
            continue
        o,d=episode(folder,i)
        net=models[c.get("checkpoint",next(iter(models)))]
        l,m,v=distribution(net,d["obs"])
        t=np.array([k for k,r in enumerate(o) if "d" in r])
        if not len(t):
            continue
        for k,r in enumerate(o):
            if "d" in r:
                assert r["phase"] in ("forward","final","trial") and r["ref"]>0
            if r["src"] in ("C","C0","single","panel","argmax"):
                assert k>0 and o[k-1]["task"]==r["task"] and r["issued"]==k-1 and min(d["wire"][k])>=0
            if r["src"]=="PPO_STOP_ACK":
                assert r["issued"]==k-1 and o[k-1]["d"]==2 and not d["wire"][k].any()
        a=lambda key:torch.tensor([o[k][key] for k in t])
        lp=l[t].clone()
        means=m[t]
        logs=None
        if hasattr(net,"trial"):
            from cobra_flex.rl4i1v2.branch import innovations
            obs=torch.as_tensor(d["obs"])[t]
            prev=innovations(obs,means,a("d"),a("z"))
            lp,means,logs=net.trial(obs,prev,lp,means,net.logstd)
        lp[:,2]+=a("bonus")
        if cfg.get("probe_bias"):
            off=a("probe_bonus")
            torch.testing.assert_close(off,cfg["probe_bias"]*torch.clamp(a("bonus")/6.,0.,1.))
            assert c["group"]=="train" or not off.any()
            lp[:,1]+=off
        recomputed=net.likelihood(lp,means,a("d"),a("z"),logs)[0]
        pe=(lp.softmax(1)-a("prob")).abs().max().item()
        le=(a("lp")-recomputed).abs().max().item()
        assert pe<1e-5 and le<.001,(i,pe,le)
        if cfg["stage"]!="train" or c["method"] in ("panel","argmax"):
            choice=lp.argmax(1)
            level=cfg.get("levels",{}).get(c.get("checkpoint"),cfg["threshold"])
            if level is not None and c["method"]!="argmax":
                choice[lp.softmax(1)[:,2]>=level]=2
            assert torch.equal(choice,a("d"))
            realized=means[torch.arange(len(t)),choice.clamp_max(1)]*(choice!=2)[:,None]
            torch.testing.assert_close(realized,a("z"),rtol=1e-5,atol=2e-6)
        delta=np.array([w-r["nominal"] for w,r in zip(d["wire"],o) if r["src"] in ("C","single","C0","panel","argmax")])
        row=dict(slot=i,name=c["name"],lp_error=le,p_error=pe,send_count=len(delta),
                 senders=dict(Counter(r["src"] for r in o)),decisions=int(len(t)),
                 peak=float(l[t].softmax(1)[:,2].max()),peak_k=int(t[l[t].softmax(1)[:,2].argmax()]))
        if len(delta):
            row.update(rank=int(np.linalg.matrix_rank(delta,tol=1e-7)),
                       effects=(abs(delta@BASIS.T/4)>1.e-7).mean(0).tolist())
        out.append(row)
    dest=folder/"replay.json"
    if dest.exists():
        assert read(dest)==out, "changed independent replay; do not replace the archive"
    else:
        put(dest,out)
    print(tag,len(out),max(r["lp_error"] for r in out),Counter(r.get("rank") for r in out))


@torch.no_grad()
def panel(tag,key):
    """Calibration inspection on development prefixes. Not closed-loop performance."""
    folder=ROOT/tag
    cfg=read(folder/"launch.json")
    assert cfg["stage"]=="dev"
    net=make(key)[0].eval()
    for i,c in enumerate(cfg["cases"]):
        assert c["group"] in ("dev","public")
        if c.get("checkpoint")=="C0" or c["method"]!="C":
            continue
        o,d=episode(folder,i)
        l,m,v=distribution(net,d["obs"])
        p=l.softmax(1)[:,2].numpy()
        allow=np.array(["d" in r for r in o])
        p[~allow]=0.
        q=report=read(folder/"analysis.json")[i]["summary"]
        print(c["name"],q["case_status"],q["first_stop"],q["rear_mm"],
             "peak/1e-3, k",round(1000*max(p),4),np.argmax(p),"prefix",
             [round(1000*max(p[a:b],default=0.),4) for a,b in ((60,105),(105,128),(128,143),(143,155),(155,240))])


if __name__=="__main__":
    torch.set_num_threads(1)
    if len(sys.argv)==2:
        check(sys.argv[1])
    else:
        panel(sys.argv[1],sys.argv[2])
