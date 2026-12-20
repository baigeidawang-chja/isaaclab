"""Replay dispatched packets, confirm fork ancestry and inspect development controls."""
import sys
from pathlib import Path
import numpy as np
import torch
from cobra_r4_config import bind,ROOT,HIST,REG,STATE,BASELINE,GROUPS,EDGES,SEAM,read,digest,write,guard_training
bind()
from audit_cobra_r3 import audit
from record_cobra_r3 import restore
from cobra_flex.distance_gru import load_net,WARM
from test_cobra_r3 import score_sanity


def compact(folder,r,fields):
    file=folder/r["record"]["path"]
    assert digest(file)==r["record"]["sha"]
    with np.load(file,allow_pickle=False) as z:
        return {k:z[k+"_0"] for k in fields}


def compare(p,q):
    ref={(r["um"],r["road"]):r for r in read(q/"vehicles.json")
        if r["um"] in GROUPS["fixed"] and not r.get("phase") and not r.get("delay")}
    checks=[]
    for r in read(p/"vehicles.json"):
        key=(r["um"],r["road"])
        assert key in ref
        keys="rx wire base est x proposal stop applied hu issued nav".split()
        a,b=compact(p,r,keys),compact(q,ref[key],keys)
        errors={}
        for k in keys:
            tol=1.e-8 if k in ("proposal","applied","est","base","x","hu") else 0.
            np.testing.assert_allclose(a[k],b[k],rtol=0,atol=tol)
            errors[k]=float(abs(a[k].astype(float)-b[k]).max())
        checks.append(dict(um=r["um"],road=r["road"],max_delta=errors))
    return checks


@torch.no_grad()
def hidden(d,idx,j,net):
    # State used for proposal j including WARM, before any override.
    x=torch.from_numpy(d["base"][:j+1])[None]
    coords,h=net.estimator(x)
    values=torch.cat((x,coords),-1)[:,idx+1-WARM:]
    stop,mu,_,_,state=net(values)
    return torch.cat((state.ravel(),h.ravel(),stop[:,-1],mu[:,-1])).numpy()


def forks(p,cfg,records):
    net=load_net(ROOT/cfg["model"])
    parents={}
    for r,c,v in zip(read(p/"vehicles.json"),cfg["cases"],records):
        if not c["actions"]:
            assert cfg["twins"] and not r["controlled"] and c["tag"]=="original"
            v.update(eligible=True,kind="original")
            continue
        folder=ROOT/c["origin"]
        guard_training(c["um"],read(STATE)["opened"])
        j=c["actions"][0][0]
        v["intervention_j"]=j
        key=(str(folder),*(c.get(k,0) for k in ("um","road","delay","phase")))
        if key not in parents:
            parent=next(a for a in read(folder/"vehicles.json") if not a["controlled"] and
                        tuple(a.get(k,0) for k in ("um","road","delay","phase"))==key[1:])
            parents[key]=(parent,compact(folder,parent,["base","issued","applied","proposal","stop","override","fingerprint","nav","rx","wire","est"]))
        parent,base=parents[key]
        data=compact(p,r,["base","issued","applied","proposal","stop","rx","override","fingerprint","nav","wire","est"])
        assert not base["override"].any() and j+1<len(data["rx"])
        match=v.setdefault("same_parent",{})
        for field in ("fingerprint","nav","rx","wire","base"):
            match[field]=np.array_equal(base[field][:j+1],data[field][:j+1])
        match["est"]=bool(np.max(abs(base["est"][:j+1]-data["est"][:j+1]))<1.e-8)
        match["actor"]=bool(np.max(abs(base["proposal"][:j]-data["proposal"][:j]))<1.e-8)
        match["HU"]=r["alert"]==parent["alert"]==r["hu"] and r["hu"]<=j
        match["pending"]=bool(np.allclose(base["applied"][:j+1],data["applied"][:j+1],atol=1.e-10,rtol=0))
        match["issued"]=np.array_equal(base["issued"][:j+1],data["issued"][:j+1])
        match["hidden"]=bool(match["HU"] and np.allclose(hidden(data,r["hu"],j,net),
                                  hidden(base,parent["hu"],j,net),rtol=0,atol=1.e-8))
        match["decision"]=bool(np.allclose(base["proposal"][j],data["proposal"][j],rtol=0,atol=1.e-8))
        # Fresh packets sampled after first dispatch, not merely newly delivered.
        opportunities=[]
        for k in range(j+2,min(j+10,len(data["rx"]))):
            for i,(_,stamp,received,valid,fresh) in enumerate(data["rx"][k,2:].reshape(4,5)):
                if valid and fresh and stamp>(j+1)*.05:
                    assert stamp<=received<=k*.05+1e-7
                    opportunities.append([k,i,float(stamp),float(received)])
        v["fresh_after_dispatch"]=opportunities
        v["first_possible_reaction"]=opportunities[0][0]+1 if opportunities else None
        v["eligible"]=all(match.values())
        v["kind"]="handback" if len(c["actions"])==1 and c["actions"][0][1]==j+1 else "plan"
    print("verified",sum(v["eligible"] for v in records),"/",len(records),flush=True)


def twin_audit(p,cfg):
    from audit_cobra_r3 import replay,physics,load,MODEL,HU,G01,layout
    receipt=read(p/"exit.json")
    assert receipt["ok"] and all(digest(p/f)==h for f,h in receipt["hashes"].items())
    rt=read(p/"runtime.json")
    assert rt["full_config_equal"] and rt["source_USD_equal"] and not rt["iq_valid"]
    assert digest(ROOT/cfg["model"])==cfg["sha"]
    net=load_net(ROOT/cfg["model"])
    torch.set_num_threads(1)
    hu=load(MODEL,None,HU.parent)
    radius=read(G01)["geometry"]["wheel_radius_m"]
    timing=read(p/"timings.json")
    filters=read(p/"filters.json")
    records=[]
    for i,row in enumerate(read(p/"vehicles.json")):
        c=cfg["cases"][i]
        assert i==row["slot"] and row["road"]==c["road"] and row["um"]==c["um"]
        assert filters["layouts"][i]==[list(a) for a in layout(c["road"],10)]
        d=restore(p,row["record"])
        v=replay(d,hu,net,radius,c["actions"])
        if "raw" in d:
            metrics,visits=physics(d,timing[i],row["road"],radius,10)
            assert all(val==row[k] for k,val in metrics.items())
            v.update(visits=visits)
        records.append(dict(stage=p.name,slot=i,recomputed="raw" in d,**v))
    return records


def check(stage):
    p=ROOT/stage
    cfg=read(p/"launch.json")["cfg"]
    edges=EDGES[10]
    try:
        if cfg["kind"]=="seam":
            EDGES[10]=SEAM
        records=twin_audit(p,cfg) if cfg.get("twins") else audit(stage)
        if cfg["kind"]=="fork":
            forks(p,cfg,records)
    finally:
        EDGES[10]=edges
    return records


if __name__=="__main__":
    if sys.argv[1]=="verify":
        for stage in sys.argv[2:]:
            check(stage)
    else:
        out=Path(sys.argv[1])
        spec=read(out/"launch.json")["cfg"]
        stats={s:check(s) for s in spec["stages"]}
        if "fixedY" in stats:
            stats["R3_anchor"]=compare(ROOT/"fixedY",HIST/"courseY/pure_02")
            stats["rewards"]=score_sanity()
        write(out/"done.json",stats)


def seam_comparison():
    from score_cobra_r3 import index,DT
    base=ROOT/"seam0"
    shifted=ROOT/"seam"
    spec=lambda p:read(p/"launch.json")["cfg"]
    assert spec(base)["cases"]==spec(shifted)["cases"]
    assert spec(base)["sha"]==spec(shifted)["sha"]
    assert read(base/"pose.json")==read(shifted/"pose.json")
    assert read(base/"timings.json")==read(shifted/"timings.json")
    def first(d,e,key,eps=0):
        a,b=d[key],e[key]
        n=min(len(a),len(b))
        return index((abs(a[:n]-b[:n])>eps).reshape(n,-1).any(1))
    results=[]
    for old,new in zip(read(base/"vehicles.json"),read(shifted/"vehicles.json")):
        d=restore(base,old["record"])
        e=restore(shifted,new["record"])
        assert old["road"]==new["road"] and old["um"]==new["um"]==0
        n=min(len(d["raw"]),len(e["raw"]))
        k=min(len(d["rx"]),len(e["rx"]))
        normal=abs(d["raw"][:n,19:23]-e["raw"][:n,19:23])
        pred=abs(d["est"][:k,1]-e["est"][:k,1])
        support=index((normal>1.e-6).any(1))
        local=dict(road=old["road"],same_settle=np.array_equal(d["settled"],e["settled"]),
                   count_k=k,first_support_diff_s=(support+1)*DT if support is not None else None,
                   first_received_diff_k=first(d,e,"rx"),first_wire_diff_k=first(d,e,"wire"),
                   first_p_diff_k=index(pred>1.e-6),max_p_diff=float(pred.max()),
                   max_normal_Z_diff_N=float(normal.max()))
        for suffix,row in (("main",old),("moved",new)):
            for key in ("front","wet","load_front","loss_s","rear_geom","rear_tile","hu","proposal",
                        "zero","C","safe","behavior","margin_mm","confirm","first_break","exit"):
                local[key+"_"+suffix]=row.get(key)
        results.append(local)
    return results
