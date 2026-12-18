"""Read-only physical prefix and contact pairing. Excludes teachers and mixed shadows."""
from functools import lru_cache
import hashlib
import numpy as np
import pandas as pd
from audit_cobra_triad import ReviewBatch
from run_cobra_triad import ROOT, read, stages, digest, path
from score_cobra_grid import a, DT, first
from cobra_flex.triad import ACTIONS
from evidence_cobra_grid import delta,diff


@lru_cache(maxsize=12)
def batch(folder):
    return ReviewBatch(ROOT/folder)


@lru_cache(maxsize=90)
def log(folder,slot):
    return batch(folder).log(slot)


@lru_cache(maxsize=32)
def raw(folder,slot,end):
    b=batch(folder)
    chunks=[]
    for block in b.arrays["raw"]:
        chunks.append(block[:end,slot])
        end-=len(chunks[-1])
        if end<=0:
            break
    return np.concatenate(chunks)


def compare(r,b):
    assert r.group==b.group
    d,e=log(r.batch,r.slot),log(b.batch,b.slot)
    n=min(len(d),len(e))
    stop=diff(a.vec(d,"sent")[:n],a.vec(e,"sent")[:n],1e-8)
    # Preserve original prefix convention, including the receive boundary of the switch.
    end=n*100 if stop is None else stop*100
    same=r.road==b.road
    h=min(end+600,100*n) if same else min(15000,end)
    x,y=[raw(v.batch,v.slot,h) for v in (r,b)]
    if not same:
        j=first((np.maximum(x[:,3:5],y[:,3:5])>=.24).any(1))
        if j is None and end>h:
            raise ValueError("Unexpected delayed approach")
        end=min(j,end) if j is not None else end
    until=min(n,end//100+1)
    warm=delta(batch(r.batch).settle[:,r.slot],batch(b.batch).settle[:,b.slot])
    exact=all(np.array_equal(a.vec(d,c)[:until],a.vec(e,c)[:until],equal_nan=True)
              for c in ("fresh","feedback_valid","sample_time_s","receive_time_s"))
    keys=["imu_ax","imu_yaw","ref","nav","error",*[w+"_"+s for w in a.WHEELS for s in ("age_s","encoder_rad_s")]]
    rx=delta(d[keys].iloc[:until].fillna(-999).values,e[keys].iloc[:until].fillna(-999).values)
    phys=delta(x[:end],y[:end])
    row=dict(batch=r.batch,id=r.id,base_batch=b.batch,base=b.id,wire_k=stop,end_s=end*DT,rx=rx,
             warm=warm,phys=phys,exact=exact,ok=bool(warm<=1e-6 and exact and phys<=1e-6 and rx<=1e-7))
    if same and stop is not None:
        for key,q in [("ramp",23),("submitted",35),("integral",39),("encoder",11),("com",7)]:
            tick=diff(x[:,q:q+(3 if key=="com" else 4)],y[:,q:q+(3 if key=="com" else 4)],1e-8)
            row[key+"_s"]=(tick+1)*DT if tick is not None else None
        fresh=diff(a.vec(d,"encoder_rad_s")[:n],a.vec(e,"encoder_rad_s")[:n],1e-8)
        row["feedback_j"]=fresh
    return row


def joined():
    results=[]
    for s,rec in stages().items():
        if not rec["physics"]:
            continue
        p=path("audit_"+s)
        audits=read(p/"done.json")
        assert audits["packet_max"]<=1e-8 and audits["logit_max"]<1e-8
        d=pd.read_csv(p/"trials.csv")
        # Do not turn missing first confirmation into evidence of zero exits.
        for w in ("ind","hold"):
            if w+"_confirm_s" in d.columns:
                d.loc[d[w+"_confirm_s"].isna(),w+"_hold_breaks"]=np.nan
        d.insert(0,"stage",s)
        results.append(d)
    return pd.concat(results,ignore_index=True)


def qualify(d,out):
    common=d[(d.teacher==0)&~d.method.eq("Initial")].copy()
    refs={(r.group,r.road,r.method):r for r in common.itertuples()}
    audit=[]
    records=[]
    for r in common.itertuples():
        b=refs.get((r.group,r.road,"B1"))
        dry=refs.get((r.group,"D",r.method))
        dry_b=refs.get((r.group,"D","B1"))
        if not b or not dry or not dry_b:
            continue
        checks=[compare(r,b),compare(r,dry),compare(dry,dry_b)]
        audit.extend(checks)
        pre=all(t["ok"] for t in checks)
        passage=r.road!="L"
        ordered=True
        if r.passage:
            ordered=r.front<r.rear and (r.road=="D" or pd.notna(r.low_front) and pd.notna(r.low_rear))
            if r.road in ("S05","S07","S09"):
                ordered=ordered and r.both_front<r.both_rear and r.both_front<r.both_high
        is_stop=pd.notna(r.send)
        load=r.ind_load==True if is_stop else r.contact
        ref_ok=bool(pre and ordered and b.contact and dry.old_dry==True and dry_b.old_dry==True
                    and not r.mismatch_dispatch and not b.mismatch_dispatch)
        paired=ref_ok and load
        reason=";".join(name for name,bad in [
            ("prefix",not pre),("ordered",not ordered),("B1 load",not b.contact),
            ("dry gate",dry.old_dry!=True or dry_b.old_dry!=True),("own load",not load)] if bad)
        records.append(dict(batch=r.batch,id=r.id,base=b.id,dry=dry.id,dry_gate=dry.old_dry,
            dry_control=dry_b.old_dry,ordered=ordered,pre=pre,base_load=b.contact,own_load=load,
            eligible=paired,legacy_pair=ref_ok and r.contact,reason=reason,
            paired_pass=bool(paired and r.own),both_pass=bool(paired and r.own and b.own),
            extra_s=r.exit_s-b.exit_s if passage and r.passage and b.passage else None,
            deficit_delta=r.deficit30-b.deficit30))
    pd.DataFrame(audit).drop_duplicates().to_csv(out/"prefix.csv",index=False)
    df=common.merge(pd.DataFrame(records),how="left",on=["batch","id"],validate="one_to_one")
    df.to_csv(out/"pairings.csv",index=False,na_rep="NA")
    return df


def contrasts(df,winner,out):
    records=[]
    for g in ("A","V","H1","H2","Om","Op"):
        data=df[df.group.eq(g)].drop_duplicates(["road","method"],keep="last")
        for x in data[data.method.eq(winner)].itertuples():
            for y in data[data.road.eq(x.road)].itertuples():
                if x.method==y.method:
                    continue
                valid=(x.eligible==True and y.eligible==True)
                result="NA" if not valid else ("both" if x.own and y.own else "policy" if x.own else "other" if y.own else "neither")
                records.append(dict(group=g,road=x.road,id=x.id,comparison=y.id,method=y.method,eligible=valid,category=result,
                                    policy_pass=x.behavior,other_pass=y.behavior,policy_C=x.own,other_C=y.own))
    table=pd.DataFrame(records)
    table.to_csv(out/"contrasts.csv",index=False)
    tally=[]
    for (group,method),panel in table.groupby(["group","method"]):
        for scope,sub in (("core",panel[panel.road.isin(["D","S05","S09","L","S07"])]),
                          ("L",panel[panel.road=="L"]),("P",panel[panel.road=="P"])):
            if sub.empty:
                continue
            count=int(sub.eligible.sum())
            tally.append(dict(group=group,method=method,scope=scope,n=len(sub),eligible=count,
                              failed_qualification=len(sub)-count,behavior=int(sub.policy_pass.sum()),
                              comparator_behavior=int(sub.other_pass.sum()),
                              **{name:int(sub.category.eq(name).sum()) if count else None
                                 for name in ("both","policy","other","neither")}))
    pd.DataFrame(tally).to_csv(out/"paired_counts.csv",index=False,na_rep="NA")


def verdict(r):
    if not r.calls and r.mode=="Policy":
        return "no HU: bypass" if r.passage else "no HU: unsupported"
    if r.road!="L":
        if pd.notna(r.request):
            return "passable-route STOP" if r.road!="P" else "P: STOP"
        if r.passage:
            return "pass" if r.contact else "passed without load"
        if r.lost:
            return "edge"
        return "no recovery" if pd.notna(r.exit_s) else "no exit"
    if pd.isna(r.send):
        return "no STOP"
    if r.ind_safe!=True:
        return "unsafe braking"
    if r.ind_continuous!=True:
        return "redrive"
    if r.ind_ok!=True:
        return "unconfirmed or broken hold"
    if not r.ind_C:
        return "load evidence failed"
    return "short brake"

def first_errors(d,out):
    # Restrict comparisons to physical paths supported by independent, own-C
    # evidence. A loss of support is NOT a proof all other options were unsafe.
    frames=[]
    for k in ["history","data15","data2","data14","data13","data34","data33","data44","data41","datafix"]:
        if k not in stages() or not read(path(k)/"done.json")["records"]:
            continue
        frames.append(pd.read_csv(path(k)/"demonstrations.csv",float_precision="round_trip"))
    branches=pd.concat(frames,ignore_index=True)
    entries=[]
    for r in d[(d.group.isin(["A","Am","Ap","Ad"]))&(d["mode"]=="Policy")&
               ~d.task&d.teacher.eq(0)&d.calls.gt(0)].itertuples():
        q=branches[(branches.road==r.road)&(branches.group==r.group)&(branches.cap==r.cap)]
        z=log(r.batch,r.slot)
        records=[]
        for key,g in q.groupby(["source","id"]):
            j=g.j.to_numpy()
            valid=j+1<len(z)
            j=j[valid]
            actual=z.chosen.values[j]
            sent=a.vec(z,"sent")[j+1,0]
            da=first(actual!=g.action.values[valid])
            db=first(np.abs(sent-g.wire.values[valid])>1e-8)
            records.append(dict(ref=key[1],diverge_j=j[da] if da is not None else None,
                                 wire_k=j[db]+1 if db is not None else None,until=int(j[-1])+1))
        def last(key):
            return max(h[key] for h in records) if records and all(h[key] is not None for h in records) else None
        k=last("wire_k")
        j=last("diverge_j")
        wrong=first((z.t.values>=r.send*.05)&(a.vec(z,"sent")[:,0]>0)) if pd.notna(r.send) else None
        entries.append(dict(id=r.id,batch=r.batch,n=len(records),proposal_outside_set_j=j,
                            last_witness_lost_k=k,observed_first_redrive=wrong,
                            fork_at_j=None if j is None else ACTIONS[int(z.chosen.iat[j])],
                            observed=verdict(r),references=";".join(v["ref"] for v in records),
                            status="uncovered" if not records else "departed" if k is not None else "matched"))
    pd.DataFrame(entries).to_csv(out/"first_errors.csv",index=False)


def handoff(data,winner,out):
    cases=[]
    for r in data[(data.method==winner+"Task")&(data.road=="L")].itertuples():
        group=data[(data.group==r.group)&(data.method==r.method)]
        matched=group[group.road.isin(["D","S05","S09"])].drop_duplicates(["road"])
        evidence=bool(len(matched)==3 and matched.own.all() and r.ind_C==True and r.hold_C==True)
        compatible=evidence and r.revocation==r.send and r.send+600<=737
        cases.append(dict(id=r.id,batch=r.batch,revoked=r.revocation,events=r.events,send=r.send,
                          long_end=r.send+600,old_clock=737,short=r.ind_C,long=r.hold_C,
                          road_controls=len(matched),controls=matched.own.all(),
                          earlier_than_clock=r.send+600<=737,eligible_for_review=compatible,
                          grant=False,reverse="not evaluated"))
    pd.DataFrame(cases).to_csv(out/"handoff.csv",index=False)
