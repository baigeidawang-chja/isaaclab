"""R6 development evidence only: parent and interventions share a real recorded prefix."""
from collections import Counter,defaultdict
import sys
from pathlib import Path
import numpy as np
from cobra_r6_config import *
bind()
from data_cobra_r4 import keys
from record_cobra_r3 import restore

HIST_GROUPS=read(R5/"preregistration.json")["groups"]
HIST_US={u for name in ("A","B","fixed") for u in HIST_GROUPS[name]}
OLD_FORKS=("edgeA","holdA","repairFixed","repairM","repairS","repairY2")
OLD_ALLOWED=("baseA","fixedY","baseB","firstB",*OLD_FORKS)
FIELDS="rx base est labels wire applied issued override fingerprint proposal nav stop x".split()


def load_cases(root,name,opened):
    if root==R5:
        assert name in OLD_ALLOWED
    else:
        assert root==ROOT and name.isidentifier()
    p=root/name
    stage=read(root/"state.json")["results"][name]
    assert stage["ok"] and digest(p/"exit.json")==stage["receipt"]
    hashes=read(p/"exit.json")["hashes"]
    for file in ("launch.json","vehicles.json"):
        assert digest(p/file)==hashes[file]
    cfg=read(p/"launch.json")["cfg"]
    assert cfg["kind"] in ("challenge","dev","fork","baselineB")
    assert digest(root/cfg["model"])==cfg["sha"]
    layout_name=cfg.get("layout","primary")
    assert layout_name in ("primary","development")
    results=read(p/"vehicles.json")
    for i,(r,c) in enumerate(zip(results,cfg["cases"],strict=True)):
        assert i==r["slot"] and all(c.get(k,0)==r.get(k,0) for k in ("um","road","phase","delay"))
        if root==R5:
            assert r["um"] in HIST_US
        else:
            guard_training(r["um"],opened)
        r.update(path=name,version=cfg["sha"],layout=layout_name,actions=c.get("actions",[]))
        assert bool(r["actions"])==r["controlled"]
    return results


def series(root,r,full=False):
    path=root/r["path"]/r["record"]["path"]
    assert path.resolve().parent==root/r["path"] and digest(path)==r["record"]["sha"]
    with np.load(path,allow_pickle=False) as f:
        d={k:f[k+"_0"] for k in FIELDS}
        if full and "tiles_0" in f:
            d["tiles"]=np.concatenate([f[f"tiles_{j}"] for j in range(0,min(30000,len(d["base"])*100),5000)])
    return d


def support(r,d):
    """40 endpoints; no inference from missing load. Layout comes from the launched batch."""
    n=min(len(d["base"]),300)
    valid=np.zeros(len(d["base"]),bool)
    if "tiles" not in d:
        return valid
    mesh=read(REG)["topologies"][r["layout"]][r["road"]]
    z=d["tiles"][:,:2,:]>.01
    low=np.array([x[-1]=="O070" for x in mesh])
    assert z.shape[2]==len(low)
    k=np.arange(1,n)*100
    if r["road"]=="D":
        return valid
    wet=z[:,:,low].any(-1)
    dry=z[:,:,[i for i,x in enumerate(mesh) if x[1]>=.30 and x[-1]=="D"]].any(-1)
    ready=dry & ~wet & (wet.cumsum(0)>0)
    first=np.cumsum(np.r_[0,ready.all(-1)])
    runs=np.flatnonzero((first[40:]-first[:-40])==40)
    truth=r["recovered_both"]
    assert not len(runs) or abs((runs[0]+40)*.0005-truth)<1e-7
    for state,signal in ((False,wet.all(-1)),(True,ready.all(-1))):
        c=np.cumsum(np.r_[0,signal])
        valid[1:n]|=(d["labels"][1:n,1]==int(state))&(c[k]-c[k-40]==40)&(k<=r["scored"])
    return valid


def check_pair(parent,a,r,b,j):
    assert all(parent.get(k,0)==r.get(k,0) for k in ("um","road","layout","version","phase","delay"))
    assert parent["hu"]==r["hu"] and parent["hu"]<=j
    assert b["issued"][j+1]==j and b["override"][j] and not b["override"][:j].any()
    assert b["applied"][j+1]==r["actions"][0][2]
    for k in ("rx","fingerprint","base","nav","wire","issued"):
        assert np.array_equal(a[k][:j+1],b[k][:j+1]),(k,r["path"],r["slot"])
    assert np.allclose(a["proposal"][:j+1],b["proposal"][:j+1],rtol=0,atol=1e-8)
    assert np.allclose(a["applied"][:j+1],b["applied"][:j+1],rtol=0,atol=1e-10)


def classify(r,d):
    """A short override is only a hand-back if it actually leaves a measured autonomous tail."""
    ids=np.flatnonzero(d["override"])
    if not len(ids):
        return "parent"
    a,b=int(ids[0]),int(ids[-1])
    span=b-a+1
    if span>3 or r["actions"][-1][1]>a+3:
        return "sustained"
    if not r["complete"] or span!=len(ids) or r["scored"]//100-(b+2)<40:
        return "incomplete"
    for j in ids:
        alpha=next(v for start,end,v in r["actions"] if start<=j<end)
        if d["issued"][j+1]!=j or d["applied"][j+1]!=alpha:
            return "incomplete"
    if not np.array_equal(d["issued"][b+2:b+42],np.arange(b+1,b+41)):
        return "incomplete"
    return "single" if span==1 else "sequence"


def received(d,t):
    if t is None:
        return None,None
    rx=d["rx"][:,2:].reshape(-1,4,5)[:,:2]
    ok=(rx[:,:,3]>0)&(rx[:,:,4]>0)&(rx[:,:,1]>=t)
    first=[int(a[0]) if len(a) else None for a in map(np.flatnonzero,ok.T)]
    return min((a for a in first if a is not None),default=None),None if None in first else max(first)


def history():
    from ast import literal_eval
    rows=csvrows(R5TABLE/"branches.csv")
    stages={s:load_cases(R5,s,[]) for s in OLD_ALLOWED}
    approved=[]
    rejected=[]
    cache={}
    for x in rows:
        stage=x["stage"]
        if x["passed_prefix"]!="True":
            rejected.append([stage,x["slot"],x["checks"]])
            continue
        assert all(literal_eval(x["checks"]).values())
        r=stages[stage][int(x["slot"])]
        p=stages[x["origin"]][int(x["parent_slot"])]
        assert r["origin"]==x["origin"] and r["record"]["sha"]==x["evidence_sha"]
        a=(p["path"],p["slot"])
        if a not in cache:
            cache[a]=series(R5,p)
        d=series(R5,r)
        j=r["actions"][0][0]
        check_pair(p,cache[a],r,d,j)
        assert abs(d["wire"][j+1,0]-float(x["sent"]))<1e-10
        approved.append([stage,r["slot"],p["path"],p["slot"],j,r["version"],r["record"]["sha"],classify(r,d)])
    print("R5 verified",Counter(r[-1] for r in approved),"rejected",len(rejected))
    return dict(verified=approved,rejected=rejected)


if __name__=="__main__":
    out=Path(sys.argv[1])
    assert out.parent==ROOT and read(STATE)["active"]==out.name
    write(out/"done.json",history())


def cohort(legacy,names,audits):
    opened=read(STATE)["opened"]
    if legacy:
        allowed={(x[0],x[1]) for x in read(ROOT/"history/done.json")["verified"]}
    root=R5 if legacy else ROOT
    for name in names:
        vehicles=load_cases(root,name,opened)
        if not legacy:
            proof=ROOT/audits[name]
            assert read(proof/"exit.json")["hashes"]["done.json"]==digest(proof/"done.json")
            checked=read(proof/"done.json")[name]
        for r in vehicles:
            if r["controlled"]:
                if legacy and (name,r["slot"]) not in allowed:
                    continue
                if not legacy and not checked[r["slot"]]["eligible"]:
                    continue
                r["j"]=r["actions"][0][0]
            d=series(root,r,full=True)
            r["source_type"]=classify(r,d)
            r["first_rx"],r["both_rx"]=received(d,r.get("recovered_both"))
            d["support"]=support(r,d)
            d.pop("tiles",None)
            prefix="R5/" if legacy else ""
            r["path"]=prefix+name
            if r["controlled"]:
                r["origin"]=prefix+r["origin"]
            yield r,d


def physical(d):
    """Cumulative through the beginning of k. Deliberately no rx, HU, or network state."""
    h=hashlib.sha256(d["settled"].tobytes())
    out=[h.digest()]
    for k in range(len(d["rx"])):
        for f in ("raw","tiles"):
            h.update(d[f][100*k:100*k+100].tobytes())
        out.append(h.digest())
    return np.frombuffer(b"".join(out),dtype=np.uint8).reshape(-1,32)


def hold_diagnostics(d,s):
    from score_cobra_r3 import AXIS
    if s.get("confirm") is None:
        return {}
    a=round(s["confirm"]/.0005)-1
    x=d["raw"][a:s["scored"]]
    speed=x[:,7:10].astype(float)
    wheel=abs(x[:,11:15]).max(axis=1)
    v=np.hypot(speed@AXIS,speed[:,1])
    yaw=abs(d["extra"][a:s["scored"],0])
    outside=np.stack([wheel>.2,v>.01,yaw>.05],1)
    bad=outside.any(1)
    assert int((bad & ~np.r_[False,bad[:-1]]).sum())==s["breaks"]
    first=None if not bad.any() else "+".join(np.array(["wheel","speed","yaw"])[outside[bad.argmax()]])
    return dict(first_exit_type=first,worst_rad_s=float(wheel.max()),peak_v_mps=float(v.max()),
                wheel_exit_steps=int(outside[:,0].sum()),speed_exit_steps=int(outside[:,1].sum()),
                yaw_exit_steps=int(outside[:,2].sum()),out_ms=float(bad.sum()*.5),
                post_confirm_mm=1000*float((x[-1,:3].astype(float)-x[0,:3])@AXIS))


def record_prefix():
    import score_cobra_r3 as engine
    score=engine.score

    def traced(d,*args,**kw):
        s=score(d,*args,**kw)
        if "physical" not in d:
            d["physical"]=physical(d)
            s.update(hold_diagnostics(d,s))
        return s

    engine.score=traced
