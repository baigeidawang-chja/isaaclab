"""Bounded path search: do not stitch contradictory partial suffixes."""
from collections import defaultdict
from hashlib import sha256
import numpy as np
import pandas as pd
import torch


def hashes(z):
    return [sha256(row.tobytes()).digest() for row in z.numpy()]


def whole_paths(meta,x,limit=12000,*,matched_switches=False):
    meta=meta.reset_index(drop=True)
    # Resources are sparse in many of the wait strata. Resolve only components
    # with shared visible states jointly; unconnected routes do not interact.
    raw=hashes(x)
    trials=defaultdict(list)
    log=[]
    seen=defaultdict(set)
    for (group,road,source,key),idx in meta.groupby(["group","road","source","id"]).groups.items():
        d=meta.loc[idx]
        assert np.array_equal(d.j,np.arange(int(d.j0.iloc[0]),int(d.cut.iloc[0])-1))
        actions={}
        bad=False
        for i in idx:
            u=int(meta.action.iat[i])
            if actions.setdefault(raw[i],u)!=u:
                bad=True
        edge=d.loc[d.phase.isin(["brake","release"]),"j"]
        if matched_switches:
            edge=d.j[d.action.ne(d.action.shift())]
        rec=dict(group=group,road=road,source=source,id=key,conflict=bad,
                 edge=int(edge.iloc[-1 if matched_switches else 0]) if len(edge) else None,
                 probes=int((d.action==1).sum()),
                 margin=d.margin.iloc[0],exit=d.exit.iloc[0],selected=False)
        if matched_switches:
            rec["changes"]=int(len(edge)-1)
            rec["terminal"]=int(d.action.iloc[-1])
        log.append(rec)
        if not bad:
            trials[group,road].append((rec,actions,list(idx)))
            for h in actions:
                seen[h].add((group,road))
    adjacency=defaultdict(set)
    for nodes in seen.values():
        if len(nodes)>1:
            for k in nodes:
                adjacency[k].update(nodes)
    # Prefer a joint S09/L path, then the largest number of other complete
    # paths, then local robustness among discrete measured switches.
    for g,r in trials:
        for s in ("S09","L"):
            if (g,s) in trials:
                adjacency[g,r].add((g,s))
                adjacency[g,s].add((g,r))
    selected=[]
    pending=set(trials)
    while pending:
        connected=set()
        q=[min(pending)]
        while q:
            k=q.pop()
            if k in connected:
                continue
            connected.add(k)
            q.extend(adjacency[k]-connected)
        pending-=connected
        order=sorted(connected,key=lambda k:(k[0]!="A",k[1] not in ("S09","L"),len(trials[k]),k))
        for k in order:
            points={t["edge"] for t,_,_ in trials[k] if t["edge"] is not None}
            for t,_,ids in trials[k]:
                j=t["edge"]
                neighbors=sum(int(j+i in points) for i in (-1,1)) if j is not None else 0
                if matched_switches:
                    neighbors=0
                    for offset in (-1,1):
                        tip=min(j,j+offset)
                        length=tip-int(meta.j.iat[ids[0]])
                        for w,_,other in trials[k]:
                            if w["edge"]!=j+offset or t["terminal"]!=w["terminal"] or length<=0:
                                continue
                            if meta.j.iat[ids[0]]!=meta.j.iat[other[0]]:
                                continue
                            # Compare only through the packet preceding the
                            # earliest terminal switch; it maps from j-1.
                            if all(raw[u]==raw[v] and meta.action.iat[u]==meta.action.iat[v]
                                   and meta.wire.iat[u]==meta.wire.iat[v]
                                   for u,v in zip(ids[:length],other[:length],strict=True)):
                                neighbors+=1
                                break
                    t["adjacent"]=neighbors
                margin=t["margin"]
                cost=t["exit"]
                t["quality"]=float(neighbors+(np.clip(margin,0,20)/20 if pd.notna(margin) else
                                  (30-cost)/40 if pd.notna(cost) else 0))
                if matched_switches:
                    # Prefer stable paths to repeated switching on the same
                    # road. No cost on number of PROBE ticks or first brake.
                    t["quality"]-=.45*max(0,t["changes"]-1)
            trials[k].sort(key=lambda item:(-item[0]["quality"],item[0]["id"]))
        best=(-1,-1,-1,-np.inf)
        result=[]
        steps=0
        def search(i,policy,chosen,score):
            nonlocal result,best,steps
            steps+=1
            if steps>limit:
                return
            if i==len(order):
                both=sum(1 for g,road in chosen if road=="L" and (g,"S09") in chosen)
                rank=(int(("A","S09") in chosen and ("A","L") in chosen),both,len(chosen),score)
                if rank>best:
                    result=list(chosen.values())
                    best=rank
                return
            k=order[i]
            for rec,mapping,ids in trials[k]:
                if any(policy.get(h,u)!=u for h,u in mapping.items()):
                    continue
                chosen[k]=(rec,ids)
                search(i+1,policy|mapping,chosen,score+rec["quality"])
                chosen.pop(k)
            search(i+1,policy,chosen,score)
        search(0,{}, {},0.)
        for k in order:
            for rec,_,_ in trials[k]:
                rec["nodes"]=steps
                rec["bounded"]=steps>limit
        for rec,ids in result:
            rec["selected"]=True
            selected.extend(ids)
    return meta.iloc[sorted(selected)].reset_index(drop=True),pd.DataFrame(log)


def auxiliary_samples(df,x,network):
    """Mask contradictory targets at BOTH raw and deployment precision."""
    df=df.copy()
    df["raw"]=[q.hex() for q in hashes(x)]
    z=((x-network.offset)/network.scale).clamp(-5,5)
    df["clipped"]=[q.hex() for q in hashes(z)]
    clash=np.zeros(len(df),bool)
    for field in ("raw","clipped"):
        clash|=df.groupby(["head",field]).target.transform("nunique").values>1
    df["status"]=np.where(clash,"conflict","candidate")
    heads={}
    for i,head in enumerate(("release","brake")):
        part=df[(df["head"]==head)&~clash].drop_duplicates("clipped")
        if len(part.target.unique())<2 or part.group.nunique()<2:
            df.loc[part.index,"status"]="insufficient"
            continue
        weights=part.groupby(["target","group"]).target.transform("size")
        strata=part.groupby("target").group.transform("nunique")
        df.loc[part.index,"status"]="train"
        heads[i]=(x[part.index],torch.tensor(part.target.values,dtype=torch.float64),
                  torch.tensor(.5/(strata*weights).values,dtype=torch.float64))
    return heads,df
