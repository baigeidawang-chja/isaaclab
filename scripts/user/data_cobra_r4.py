"""Development-only decision counterfactuals. Never imported by the vehicle."""
from collections import defaultdict, Counter
from hashlib import sha256
import numpy as np
from cobra_r4_config import bind, ROOT, STATE, guard_training, read, digest
bind()
from record_cobra_r3 import restore
from score_cobra_r3 import DT,AXIS
from cobra_flex.distance_gru import WARM


def keys(x):
    # Discrete sensors are exact. Merge only floating-point recurrence noise in the
    # pending MOVE ratio. No coordinates, labels, times or mesh IDs in these keys.
    h=sha256()
    for frame in np.round(x,10):
        h.update(frame.tobytes())
        yield h.digest()


def valid_front(p,r,d,limit=300):
    # Perception is supervised from measured support. Do not learn recovery from
    # unloaded or ambiguous contact. Keep the first-confirmation target unchanged.
    n=min(limit,len(d["labels"]))
    w=np.zeros(n)
    if "tiles" not in d:
        return w
    z=d["tiles"]
    load=(z[:,:2]>.01).any(-1).all(-1)
    t=np.arange(1,n)*100
    v=np.cumsum(np.r_[0,load])
    w[1:]=(v[t]-v[t-40]==40)
    w[1:]*=t<=r["scored"]
    if r["road"]!="D":
        at=r["wet"]
        w[:int(np.ceil(at*20)) if at else n]=0.
        if r["recovered_both"] is not None:
            low_count={"S05":2,"S06":4,"S07":6,"L":8}[r["road"]]
            wet=(z[:,:2,1:low_count+1]>.01).any((1,2))
            start=round(r["recovered_both"]/DT)
            wet[:start]=False
            w[1:]*=~np.maximum.accumulate(wet)[t-1]
    return w


def records(cfg):
    state=read(STATE)
    assert len(set(cfg["stages"]))==len(cfg["stages"])
    for name in cfg["stages"]:
        p=ROOT/name
        stage=p.relative_to(ROOT).parts[0]
        assert p.resolve().is_relative_to(ROOT) and state["results"][stage]["ok"]
        run=ROOT/stage
        assert digest(run/"exit.json")==state["results"][stage]["receipt"]
        spec=read(run/"launch.json")["cfg"]
        kind=spec["kind"]
        assert kind in ("dev","challenge","baselineB","fork","ppo") and spec["grid"]==10
        if kind=="ppo":
            assert p.name.startswith("pure_")
        if kind=="fork":
            a=cfg["audits"][stage]
            assert state["results"][a]["ok"]
            assert digest(ROOT/a/"done.json")==read(ROOT/a/"exit.json")["hashes"]["done.json"]
            verified=read(ROOT/a/"done.json")[stage]
        for r in read(p/"vehicles.json"):
            c=spec["cases"][r["slot"]]
            guard_training(r["um"],state["opened"])
            assert r["um"]==c["um"] and r["road"]==c["road"]
            if kind=="fork" and c.get("actions"):
                v=verified[r["slot"]]
                if not all(v["same_parent"].values()):
                    continue
                assert r["origin"] in cfg["stages"] and v["eligible"]
                r["j"]=c["actions"][0][0]
                assert v.get("intervention_j",r["j"])==r["j"]
                r["evidence"]=v["kind"]
                r["first_ack"]=v["first_possible_reaction"]
            else:
                assert not r["controlled"]
            d=restore(p,r["record"])
            if r["controlled"]:
                assert r["j"]==int(np.flatnonzero(d["override"])[0])
            support=valid_front(p,r,d)
            q={k:d[k] for k in ("base","labels","wire","stop","issued","applied","override","nav","est","proposal")}
            # retain only the actual observables and offline targets, not raw time series
            q["valid_support"]=support
            yield name,r,q


def identity(s,r):
    return s,r["um"],r["road"],r.get("phase",0),r.get("delay",0)


def alternatives(data):
    lookup={}
    tested=defaultdict(list)
    for record in data:
        s,r,d=record
        if not r["controlled"]:
            assert identity(s,r) not in lookup
            lookup[identity(s,r)]=record
        else:
            tested[identity(r["origin"],r),r["j"]].append(record)
    for (parent,j),other in tested.items():
        p=lookup[parent]
        source=p[2]
        assert j>=p[1]["alert"] and j+1<len(source["wire"])
        for s,r,d in other:
            assert np.allclose(source["base"][:j+1],d["base"][:j+1],rtol=0,atol=1e-9)
            assert source["issued"][j]==d["issued"][j] and d["issued"][j+1]==j
        yield p,j,[p,*other]


def preference(data):
    """Use only observed dominance at the first dispatch. No synthetic action tails."""
    options=defaultdict(list)
    log=[]
    for parent,j,candidates in alternatives(data):
        ps,r,d=parent
        key=list(keys(d["base"][:j+1]))[-1]
        actions=[]
        for s,q,u in candidates:
            a=float(u["applied"][j+1])
            actions.append(dict(stage=s,slot=q["slot"],type=q.get("evidence","original"),tag=q.get("tag","original"),
                         alpha=a,wire=float(u["wire"][j+1,0]),safe=q.get("safe"),behavior=q["behavior"],
                         first_reaction=q.get("first_ack"),redrive=q["redrive"],lost=q["lost"],gap=q["margin_mm"]))
        rec=dict(um=r["um"],road=r["road"],j=j,key=key.hex(),source=ps,tests=actions)
        log.append(rec)
        # If a trajectory is already physically compromised there is no
        # admissible action label. Equal outcomes do not imply a preference.
        if r["road"]=="L" and r["loss_s"] and r["loss_s"]<=(j+1)*.05:
            continue
        for a in actions:
            if not a["behavior"]:
                continue
            direct=a["type"]!="plan"
            worse=[b for b in actions if not b["behavior"] and abs(b["wire"]-a["wire"])>1.e-9
                   and (not direct or b["type"]!="plan")]
            if not worse:
                continue
            if not direct:
                # A measured multi-step plan is not first-proposal evidence.
                continue
            if any(b["type"]!="plan" and abs(b["wire"]-a["wire"])<1.e-9 and not b["behavior"]
                   for b in actions):
                continue
            release=bool(r["road"]!="L" and d["labels"][j,1]==1)
            info=dict(key=key.hex(),source=ps,slot=r["slot"],road=r["road"],j=j,um=r["um"],
                      selected=a,alternative=worse,release=release)
            options[key].append((parent,info))
    return options,log


def resolve(data,options):
    """Merge demonstration and pair masks. Prefer common *measured* actions, never a vote."""
    demo=defaultdict(list)
    for sample in data:
        stage,r,d=sample
        h=r["alert"]
        if h is None or h!=r["hu"] or not r["behavior"]:
            continue
        for j,key in enumerate(keys(d["base"][:-1])):
            if j<h or d["nav"][j+1]<=1.e-7:
                continue
            # History is required for the GRU, but earlier actions of an
            # unsuccessful original must not be rescued by a later intervention.
            if r["controlled"] and j<r["j"]:
                continue
            assert d["issued"][j+1]==j
            a=float(d["applied"][j+1])
            demo[key].append((sample,j,a))
    chosen=[]
    rejects=Counter()
    labels=[]
    for key,examples in demo.items():
        paired=options.get(key,[])
        direct=[e for e in examples if e[0][1].get("evidence")!="plan"]
        if direct:
            examples=direct
        # Contradictory binary decisions are never averaged. Only a measured
        # intersection of acceptable MOVE ratios across surfaces can rescue them.
        if len({a==0 for _,_,a in examples})>1:
            byroad=defaultdict(set)
            for (_,r,_),j,a in examples:
                byroad[r["road"]].add(round(a,8))
            common=set.intersection(*byroad.values())-{0.}
            if len(byroad)<2 or len(common)!=1:
                rejects["stop_conflict"]+=1
                continue
            examples=[e for e in examples if round(e[2],8) in common]
            paired=[v for v in paired if round(v[1]["selected"]["alpha"],8) in common]
        values=[a for _,_,a in examples]
        speed_valid=bool(min(values)>0 and np.ptp(values)<.08)
        if min(values)>0 and not speed_valid:
            rejects["speed_conflict"]+=1
        if paired:
            parent,info=next((a for a in paired if a[1]["selected"]["type"]=="original"),paired[0])
            info.update(speed_valid=speed_valid,weight=1.)
            chosen.append((parent,info))
            continue
        # Prefer natural successful driving; persistently imposed plans are
        # discounted, and their forced zero tails never teach repeated holding.
        sample,j,a=max(examples,key=lambda e:not e[0][1]["controlled"])
        _,r,d=sample
        plan=r.get("evidence")=="plan"
        if plan and a==0 and j+1!=r["zero"]:
            rejects["forced_zero_tail"]+=1
            continue
        prev=d["applied"][j]
        phase=("first_stop" if j+1==r["zero"] else "hold" if not a else
               "release" if a>=.999 and prev<.999 else "onset" if j==r["hu"] else
               "probe" if a<.999 else "track")
        w=dict(first_stop=16.,hold=.25,release=6.,onset=4.,probe=2.,track=.12)[phase]
        if plan:
            w*=.16
        labels.append((sample,j,a,w,speed_valid,phase))
    return chosen,labels,dict(rejects)
