"""R5 development evidence only: parent and interventions share a real recorded prefix."""
from collections import Counter,defaultdict
import sys
from pathlib import Path
import numpy as np
from cobra_r5_config import *
bind()
from data_cobra_r4 import keys
from record_cobra_r3 import restore

HIST_GROUPS=read(R4/"preregistration.json")["groups"]
HIST_US={u for name in ("A","B","fixed") for u in HIST_GROUPS[name]}
OLD_FORKS=("forkA","holdA","twinA","releaseA","twinLB","twinHB","twinRB","patchB","critical","criticalHand")
OLD_ALLOWED=("baseA","fixedY","baseB",*OLD_FORKS)
FIELDS="rx base est labels wire applied issued override fingerprint proposal nav stop x".split()


def load_cases(root,name,opened):
    if root==R4:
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
        if root==R4:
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


def history():
    from ast import literal_eval
    rows=csvrows(R4TABLE/"branches.csv")
    stages={s:load_cases(R4,s,[]) for s in OLD_ALLOWED}
    records={}
    def get(r):
        key=r["path"],r["slot"]
        if key not in records:
            records[key]=series(R4,r)
        return records[key]
    grouped=defaultdict(dict)
    approved=[]
    for rec in rows:
        if rec["passed_prefix"]!="True":
            continue
        assert all(literal_eval(rec["checks"]).values())
        r=stages[rec["stage"]][int(rec["slot"])]
        assert r["record"]["sha"]==rec["evidence_sha"]
        origin=rec["origin"]
        i=int(rec["parent_slot"])
        p=stages[origin][i]
        j=r["actions"][0][0]
        assert r["origin"]==origin and not p["controlled"] and j==int(rec["j"])
        d=get(r)
        check_pair(p,get(p),r,d,j)
        assert abs(d["wire"][j+1,0]-float(rec["sent"]))<1e-10
        approved.append([r["path"],r["slot"],origin,i,j,r["version"],r["record"]["sha"]])
        if r["road"]!="L" or (p["proposal"] is not None and p["proposal"]<j):
            continue
        tag=r["tag"]
        assert rec["root_proposal"]==("NA" if p["proposal"] is None else str(p["proposal"]))
        assert tag not in grouped[origin,i,j]
        grouped[origin,i,j][tag]=r
    details=[]
    for (origin,i,j),cases in grouped.items():
        if not {"s","m"}<=cases.keys():
            continue
        a,b=cases["s"],cases["m"]
        assert a["actions"]==[[j,j+1,0]] and b["actions"]==[[j,j+1,.12]]
        v=dict(parent=origin,slot=i,um=a["um"],j=j,version=a["version"],
               rescued_label=bool(a["safe"] and not a["behavior"] and b["lost"] and a["redrive"] is None),
               only_stop=a["safe"] and not b["safe"],only_move=b["safe"] and not a["safe"])
        for tag in ("s","m","now","p1"):
            if tag not in cases:
                continue
            r=cases[tag]
            for k in ("path","slot","lost","upstream","behavior","confirm","first_break","zero","redrive","safe","loss_s","margin_mm","rear_tile","rear_geom"):
                v[tag+"_"+k]=r.get(k)
            v[tag+"_wire"]=get(r)["wire"][j+1,0]
        details.append(v)
    four=[d for d in details if all(t+"_lost" in d for t in ("now","p1","s","m"))]
    result=dict(n=len(details),only_stop=sum(x["only_stop"] for x in details),
                only_move=sum(x["only_move"] for x in details),lost_four=[sum(x[t+"_lost"] for x in four) for t in ("now","p1","s","m")],
                matched_four=len(four),double_failed=[[d[k] for k in ("parent","slot","j")]for d in details if d["rescued_label"]])
    print(result,flush=True)
    return dict(summary=result,details=details,verified=approved)


if __name__=="__main__":
    out=Path(sys.argv[1])
    assert out.parent==ROOT and read(STATE)["active"]==out.name
    write(out/"done.json",history())

def is_plan(r):
    return r["controlled"] and (len(r["actions"])>1 or r["actions"][0][1]>r["actions"][0][0]+1)


def cohort(legacy, names, audits):
    """Only admitted development cases. Never enumerate a sealed panel to train."""
    opened=read(STATE)["opened"]
    if legacy:
        old=read(ROOT/"history/done.json")["verified"]
        allowed={(x[0],x[1]) for x in old}
    root=R4 if legacy else ROOT
    for name in names:
        vehicles=load_cases(root,name,opened)
        if not legacy and name in audits:
            proof=ROOT/audits[name]
            assert read(proof/"exit.json")["hashes"]["done.json"]==digest(proof/"done.json")
            checked=read(proof/"done.json")[name]
        for r in vehicles:
            if r["controlled"]:
                if legacy and (name,r["slot"]) not in allowed:
                    continue
                if not legacy:
                    assert name in audits
                    if not checked[r["slot"]]["eligible"]:
                        continue
                r["j"]=r["actions"][0][0]
            a=series(root,r,full=True)
            a["support"]=support(r,a)
            r["raw_support"]="tiles" in a
            a.pop("tiles",None)
            prefix="R4/" if legacy else ""
            r["path"]=prefix+name
            if r["controlled"]:
                r["origin"]=prefix+r["origin"]
            yield r,a


def identity(s,r):
    return s,r["um"],r["road"],r.get("phase",0),r.get("delay",0)


def siblings(samples):
    parents={}
    groups=defaultdict(list)
    for i,(r,d) in enumerate(samples):
        if not r["controlled"]:
            uid=identity(r["path"],r)
            assert uid not in parents
            parents[uid]=i
        else:
            groups[identity(r["origin"],r),r["j"]].append(i)
    for (p,j),ids in groups.items():
        if p not in parents:
            raise ValueError(("Missing parent",p))
        head=parents[p]
        row,a=samples[head]
        for i in ids:
            r,b=samples[i]
            check_pair(row,a,r,b,j)
            if r["tag"]=="native":
                assert a["applied"][j+1]>0 and abs(a["applied"][j+1]-b["applied"][j+1])<1e-8
                assert np.array_equal(a["wire"][j+1],b["wire"][j+1])
        yield head,j,[head,*ids]


def restarted_before_loss(r):
    return r["redrive"] is not None and (r["loss_s"] is None or r["redrive"]*.05 < r["loss_s"])


def grade(r,b):
    """Ordered comparison for two different packets; no plan treated as hand-back."""
    if is_plan(r) or is_plan(b):
        return "plan_only"
    if not r["complete"] or not b["complete"]:
        return "unknown"
    if r["road"]!="L":
        return "pass" if r["behavior"] and not b["behavior"] else "unranked"
    if r["safe"] and r["redrive"] is None:
        if b["lost"]:
            if restarted_before_loss(b):
                return "later_restart"
            return "safe"
        if b["safe"] and b["redrive"] is None and r["behavior"] and not b["behavior"]:
            return "hold"
    return "unranked"


def contrast(samples):
    comparisons=[]
    measurements=[]
    prefs=defaultdict(list)
    for parent,j,ids in siblings(samples):
        p,d=samples[parent]
        key=list(keys(d["base"][:j+1]))[-1]
        why=None
        if p["proposal"] is not None and p["proposal"]<j:
            why="already_stopped"
        elif p["road"]=="L" and p["loss_s"] is not None and p["loss_s"]<=(j+1)*.05:
            why="too_late"
        elif p["hu"] is None or p["hu"]>j:
            why="no_HU"
        meta=dict(parent=p["path"],slot=p["slot"],um=p["um"],road=p["road"],layout=p["layout"],
                  version=p["version"],j=j,key=key.hex())
        plans={}
        for i in ids:
            r,a=samples[i]
            if is_plan(r):
                plans[r["tag"]]=i
                continue
            for m in ids:
                if i==m or is_plan(samples[m][0]):
                    continue
                b,v=samples[m]
                alpha=float(a["applied"][j+1])
                same=np.array_equal(a["wire"][j+1],v["wire"][j+1])
                label=why or ("same_packet" if same else grade(r,b))
                if label in ("safe","hold","pass") and any(
                    np.array_equal(q["wire"][j+1],a["wire"][j+1]) and grade(r,t)==label
                    for k in ids for t,q in [samples[k]] if not is_plan(t)):
                    label="packet_conflict"
                rec=dict(**meta,chosen=i,alternative=m,a=alpha,other=float(v["applied"][j+1]),
                         wire=a["wire"][j+1,0],other_wire=v["wire"][j+1,0],grade=label,
                         tag=r.get("tag","original"),other_tag=b.get("tag","original"),
                         same_endpoint=bool(r["behavior"]==b["behavior"]),
                         prior_driver=r["version"],recovered=bool(d["support"][j] and d["labels"][j,1]==1))
                comparisons.append(rec)
                if label in ("safe","hold","pass"):
                    prefs[key].append((i,j,rec))
        if "now" not in plans or why:
            continue
        r=samples[plans["now"]][0]
        for tag,k in plans.items():
            if tag=="now":
                continue
            t,a=samples[k]
            measurements.append(dict(**meta,source=parent,tag=tag,action=a["applied"][j+1],
                      now_mm=r["margin_mm"],after_mm=t["margin_mm"],cost_mm=r["margin_mm"]-t["margin_mm"],
                      now_lost=r["lost"],after_lost=t["lost"],now_safe=r["safe"],after_safe=t["safe"],
                      now_complete=r["behavior"],after_complete=t["behavior"]))
    return prefs,comparisons,measurements
