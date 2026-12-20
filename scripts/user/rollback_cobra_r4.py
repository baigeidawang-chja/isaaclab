"""Restore the better optimizer/model without consuming the same episode draws twice."""
import fcntl
import sys
import torch
from cobra_r4_config import ROOT,STATE,LOCK,digest,read,write,space,MiB,bind
bind()
from run_cobra_r4 import live
from ppo_cobra_r3 import version
from cobra_flex.distance_gru import load_net


def restart(name,chosen,latest):
    s=read(STATE)
    assert live() and not s["active"] and not s["closed"] and not (ROOT/"candidates.json").exists()
    assert name.isidentifier() and not (ROOT/name).exists()
    assert chosen!=latest
    space(16*MiB)
    snaps=[]
    for ref in (chosen,latest):
        p=ROOT/ref
        assert p.resolve().is_relative_to(ROOT)
        if p.parent==ROOT:
            # Re-enter at the supervised segment boundary: no Adam moments
            # existed yet. Keep the segment's original initial exploration scale.
            assert ref==chosen and s["results"][ref]["ok"]
            meta=read((ROOT/latest).parent/"launch.json")["cfg"]
            assert meta["model"]==ref+"/trained.pt" and digest(ROOT/meta["model"])==meta["sha"]
            net=load_net(ROOT/meta["model"])
            net.estimator.requires_grad_(False)
            import math
            with torch.no_grad():
                net.logstd.fill_(math.log(meta["exploration_std"]))
            base=list(net.core.parameters())+list(net.speed.parameters())
            rest=[v for v in net.parameters() if v.requires_grad and id(v) not in set(map(id,base))]
            opt=torch.optim.Adam([dict(params=base,lr=meta["feature_lr"]),dict(params=rest)],
                                 lr=meta["lr"],eps=1.e-5)
            snaps.append(dict(version=version(net),opt=opt.state_dict(),torch=torch.get_rng_state()))
            continue
        assert p.parent.parent==ROOT and s["results"][p.parent.name]["ok"]
        assert read(p.parent/"launch.json")["cfg"]["kind"]=="ppo"
        saved=torch.load(p/"restart.pt",weights_only=True,map_location="cpu")
        u=read(p/"update.json")
        assert digest(p/"updated.pt")==u["sha"]
        assert version(load_net(p/"updated.pt"))==saved["version"]==u["new"]
        snaps.append(saved)
    assert not torch.equal(snaps[0]["torch"],snaps[1]["torch"])
    (ROOT/name).mkdir()
    out=ROOT/name/"resume.pt"
    torch.save(dict(version=snaps[0]["version"],opt=snaps[0]["opt"],torch=snaps[1]["torch"]),out)
    write(ROOT/name/"sources.json",dict(chosen=chosen,rng=latest,sha=digest(out),
        sources={r:digest(ROOT/r/("trained.pt" if (ROOT/r).parent==ROOT else "restart.pt")) for r in (chosen,latest)}))
    print(out,digest(out))


if __name__=="__main__":
    with LOCK.open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        restart(*sys.argv[1:])
