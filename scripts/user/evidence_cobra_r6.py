"""Causal history keys, measured alternatives and selection of R6 supervision."""
from collections import Counter,defaultdict
import numpy as np
from cobra_r6_config import *
bind()
from data_cobra_r6 import keys,check_pair
from data_cobra_r5 import siblings,restarted_before_loss


def outcome(r,b):
    if not (r["complete"] and b["complete"]):
        return "incomplete"
    if r["road"]!="L":
        return "release" if r["behavior"] and not b["behavior"] else "unchanged"
    if r["safe"] and r["redrive"] is None:
        if b["lost"]:
            return "restart_later" if restarted_before_loss(b) else "safe"
        if b["safe"] and b["redrive"] is None and r["behavior"] and not b["behavior"]:
            return "entry"
    return "unchanged"


def available(r,d,k):
    return bool(r.get("both_rx") is not None and r["both_rx"]<=k and
                d["support"][k] and d["labels"][k,1]==1)


def choices(samples):
    """Contrast first genuinely different dispatch at an identical visible history."""
    for p,j,ids in siblings(samples):
        parent,_=samples[p]
        if parent["proposal"] is not None and parent["proposal"]<j:
            continue
        for i in ids:
            r,a=samples[i]
            for m in ids:
                if m==i:
                    continue
                b,v=samples[m]
                grade=outcome(r,b)
                if grade=="unchanged":
                    continue
                k=j
                if {r["source_type"],b["source_type"]}&{"sustained","incomplete"}:
                    grade="plan_or_missing"
                else:
                    while k<min(j+3,len(a["wire"])-1,len(v["wire"])-1) and np.array_equal(a["wire"][k+1],v["wire"][k+1]):
                        k+=1
                    if k==min(j+3,len(a["wire"])-1,len(v["wire"])-1):
                        grade="same_wire"
                        k=j
                    elif not np.allclose(a["base"][:k+1],v["base"][:k+1],atol=1e-10,rtol=0):
                        grade="pending_difference"
                    elif any(t["proposal"] is not None and t["proposal"]<k for t in (r,b)):
                        grade="after_stop"
                    elif r["road"]=="L" and any(t["loss_s"] is not None and t["loss_s"]<=(k+1)*.05 for t in (r,b)):
                        grade="too_late"
                    elif grade=="release" and not available(r,a,k):
                        grade="probe" if 0<a["applied"][k+1]<.999 else "no_fresh_release"
                yield dict(parent=p,stage=parent["path"],um=parent["um"],road=r["road"],clock=cell(r),j0=j,j=k,
                           chosen=i,alternative=m,grade=grade,source=r["source_type"],against=b["source_type"],
                           chosen_alpha=a["applied"][k+1],other=v["applied"][k+1],
                           chosen_wire=a["wire"][k+1,0],other_wire=v["wire"][k+1,0],
                           both_rx=r["both_rx"],recovered=r.get("recovered_both"))


def supervision(samples):
    comparisons=list(choices(samples))
    pool=defaultdict(list)
    cache={}
    rejects=Counter()
    unlock=set()
    ranks=[]
    def add(i,j,grade,w,phase,other=None):
        r,d=samples[i]
        if (j+1)*100>=r["scored"] or j<r["hu"] or j+1>=len(d["issued"]) or d["nav"][j+1]<=1e-7:
            return
        assert d["issued"][j+1]==j
        if i not in cache:
            cache[i]=[q.hex() for q in keys(d["base"])]
        history=cache[i][j]
        a=float(d["applied"][j+1])
        if grade=="restart":
            assert a>0 and not d["override"][j]
            a=0.
        row=dict(key=history,sample=i,j=j,um=r["um"],road=r["road"],stage=r["path"],clock=cell(r),
                 slot=r["slot"],source=r["source_type"],version=r["version"],phase=phase,
                 parent=r.get("origin") if r["controlled"] else r["path"],grade=grade,target=a,
                 other=other,w=w,nav=float(d["nav"][j+1]),actual=float(d["wire"][j+1,0]),
                 front_recovered=available(r,d,j),both_rx=r["both_rx"])
        pool[history].append(row)
        return history

    for rec in comparisons:
        grade=rec["grade"]
        if grade not in ("entry","release","safe","probe"):
            rejects[grade]+=1
            continue
        i,j=rec["chosen"],rec["j"]
        r,d=samples[i]
        k=add(i,j,grade,1.,"decision",rec["other"])
        if not k:
            continue
        if grade=="entry":
            unlock.add(k)
        if grade in ("entry","safe") and r["behavior"] and r["proposal"] is not None:
            # Supervise only the measured approach and first stop on THIS successor's history.
            for h in range(j+1,min(j+6,r["proposal"]+1)):
                add(i,h,"sequence",2. if h==r["proposal"] else 1.,"first_stop" if h==r["proposal"] else "approach")
        if grade in ("release","probe"):
            for h in range(j+1,min(j+6,len(d["wire"])-1)):
                if available(r,d,h):
                    add(i,h,"resume",1.,"after_reception")

    for i,(r,d) in enumerate(samples):
        if r["hu"] is None or r["alert"]!=r["hu"] or not r["complete"] or r["source_type"] in ("sustained","incomplete"):
            continue
        if r["road"]=="L" and restarted_before_loss(r) and not d["override"][r["redrive"]-1]:
            add(i,r["redrive"]-1,"restart",1.,"restart")
        anchor=r["version"]==SHA and not r["controlled"]
        if not (r["behavior"] or (anchor and r["road"]=="L" and r["safe"] and r["redrive"] is None)):
            continue
        start=r.get("j",r["hu"])
        for j in range(start,min(start+55,len(d["issued"])-1)):
            a=d["applied"][j+1]
            if r["road"]=="L" and r["proposal"] is not None and j>r["proposal"]:
                # A few autonomous post-stop examples only. Never re-label a wheel spike.
                if not r["behavior"] or r["controlled"] or j-r["proposal"] not in (1,3,12):
                    continue
            if r["controlled"] and r["road"]!="L" and not available(r,d,j):
                continue
            phase="first_stop" if not a and j==r["proposal"] else "retain_zero" if not a else (
                "release" if a>=.999 and d["applied"][j]<.999 else "probe" if a<.999 else "track")
            if phase=="track" and j-start>30 and (j-start)%5:
                continue
            weight=dict(first_stop=8.,retain_zero=.2,probe=1.,release=3.,track=.2)[phase]
            add(i,j,"preserve" if anchor else "demo",weight,phase)

    labels=[]
    # One shared conflict filter precedes all loss heads, including trust and ranking.
    priority=["safe","entry","release","probe","sequence","resume","restart","preserve","demo"]
    for k,group in pool.items():
        if k in unlock:
            group=[x for x in group if samples[x["sample"]][0]["behavior"]]
        if not group:
            continue
        if len({x["target"]==0 for x in group})>1:
            valid=defaultdict(set)
            for x in group:
                valid[x["road"]].add(round(x["target"],8))
            shared=set.intersection(*valid.values())-{0.}
            if len(valid)>1 and len(shared)==1 and not any(x["grade"]=="restart" for x in group):
                group=[x for x in group if round(x["target"],8) in shared]
            else:
                rejects["class_conflict"]+=1
                continue
        # Never average incompatible successful packet choices. A failed MOVE is not a success.
        choices_ok={round(x["actual"],8) for x in group if x["target"]>0}
        allow_speed=len(choices_ok)==1
        if len(choices_ok)>1:
            rejects["speed_conflict"]+=1
        seen=set()
        for x in sorted(group,key=lambda x:(priority.index(x["grade"]),x["source"]!="sequence",x["version"]!=SHA)):
            g=x["grade"]
            if g in seen or (g=="demo" and seen):
                continue
            seen.add(g)
            x["speed"]=bool(allow_speed and x["target"]>0)
            labels.append(x)
            if x["other"] is not None and ((x["target"]==0)!=(x["other"]==0) or x["speed"]):
                ranks.append(dict(x,grade="relative"))
    return labels+ranks,dict(rejects),comparisons
