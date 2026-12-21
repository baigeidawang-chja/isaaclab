"""Replay each rollout with its own geometry. Never infer material labels from the case name alone."""
from cobra_r5_config import *
bind()
from audit_cobra_r4 import twin_audit, forks, compare
from audit_cobra_r3 import audit
from test_cobra_r3 import score_sanity
import numpy as np


def check_tiles(p):
    cfg=read(p/"launch.json")["cfg"]
    name=cfg.get("layout","primary")
    select_layout(name)
    rt=read(p/"runtime.json")
    assert rt["full_config_equal"] and rt["source_USD_equal"] and not rt["iq_valid"]
    assert rt["clock"]==dict(physics=.0005,servo=.001,policy=.05,settle=1.)
    spec=read(REG)["topologies"][name]
    filters=read(p/"filters.json")
    actual={}
    for i,r in enumerate(cfg["cases"]):
        road=r["road"]
        plan=spec[road]
        assert plan==filters["layouts"][i]==[list(a) for a in layout(road,10)]
        for tile,*_,material in plan:
            target=(.8,.6,0) if material=="D" else (.1,.07,0)
            path=f"/World/envs/env_{i}/ground/{tile}"
            np.testing.assert_allclose(rt["materials_min"][path],[target],rtol=0,atol=1e-6)
        for k in range(4):
            assert [s.rsplit("/",1)[-1] for s in filters["filters"][4*i+k]]==[m[0] for m in plan]
        low=[[j,a[0],a[1],a[2]] for j,a in enumerate(plan) if a[-1]=="O070"]
        if road!="D":
            assert low[0][2]==.30 and abs(low[-1][3]-.30-LENGTHS[road]/1000)<1e-9
        else:
            assert not low
        actual[road]=low
    return dict(layout=name,verified=len(cfg["cases"]),low=actual)


def pure_replay(folder,cfg):
    from audit_cobra_r3 import load,MODEL,load_net,replay,restore,torch
    torch.set_num_threads(1)
    hu=load(MODEL,None,HU.parent)
    ck=folder/"policy.pt"
    assert digest(ck)==read(folder/"done.json")["sha"]==read(folder/"exit.json")["hashes"]["policy.pt"]
    model=load_net(ck)
    p=folder/"pure_00"
    log=read(folder/"batch_00/update.json")
    assert log["delta"]>0 and log["first_ratio_error"]<1e-7
    assert sum(v["effective"] for v in log["vehicles"])==log["n"]
    assert not any(v["after_loss"] for v in log["vehicles"])
    rows=[]
    for i,(v,c) in enumerate(zip(read(p/"vehicles.json"),cfg["cases"],strict=True)):
        assert v["slot"]==i and (v["um"],v["road"])==(c["um"],c["road"])
        d=restore(p,v["record"])
        assert not d["override"].any()
        m=replay(d,hu,model,read(G01)["geometry"]["wheel_radius_m"])
        rows.append(dict(stage=folder.name,slot=i,recomputed=False,**m))
    return rows


def check(stage):
    folder=ROOT/stage
    cfg=read(folder/"launch.json")["cfg"]
    tiles=check_tiles(folder)
    if cfg["kind"]=="ppo":
        stats=pure_replay(folder,cfg)
    else:
        stats=twin_audit(folder,cfg) if cfg.get("twins") else audit(stage)
    if cfg["kind"]=="fork":
        forks(folder,cfg,stats)
    assert all(r["packet_errors"]==0 for r in stats)
    return stats,tiles


if __name__=="__main__":
    out=Path(sys.argv[1])
    assert out.parent==ROOT and read(STATE)["active"]==out.name
    spec=read(out/"launch.json")["cfg"]
    stats={}
    surfaces={}
    for s in spec["stages"]:
        stats[s],surfaces[s]=check(s)
    if spec.get("anchor"):
        write(out/"equivalence.json",compare(ROOT/"fixedY",R4/"fixedY"))
        select_layout("primary")
        write(out/"sanity.json",score_sanity())
    write(out/"geometry.json",surfaces)
    write(out/"done.json",stats)
