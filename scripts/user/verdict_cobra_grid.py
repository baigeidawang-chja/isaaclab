"""4G-0 offline ledger. Outcome labels are NOT input features or dispatch events."""
import numpy as np
from hashlib import sha256
import pandas as pd
import torch

from analyze_cobra_grid import result
from run_cobra_grid import read,path
from evidence_cobra_grid import get, diff, bundle, compare
from score_cobra_grid import a,table,history,first
from cobra_flex.grid_net import inputs,restore
from cobra_flex.grid_plan import FULL,SPLIT,FAMILY


def first_distinct(r,s):
    x,y=get(r),get(s)
    n=min(len(x),len(y))
    columns=["imu_ax","imu_yaw",*[w+"_"+name for w in a.WHEELS for name in
             ("feedback_valid","fresh","age_s","encoder_rad_s","sample_time_s","receive_time_s")]]
    rx=diff(x[columns].fillna(-999).values[:n],y[columns].fillna(-999).values[:n])
    wire=diff(a.vec(x,"sent")[:n],a.vec(y,"sent")[:n])
    f,u=history(x)
    g,v=history(y)
    layers={}
    for kind in ("commands","single","history","sensors"):
        z=diff(inputs(f,u,kind).numpy()[:n],inputs(g,v,kind).numpy()[:n])
        layers[kind+"_first"]=z
    return dict(first_rx=rx,first_wire=wire,**layers)


@torch.no_grad()
def fork_test(out):
    """Read-only distribution shift: does the frozen B1 probe separate on a Q prefix?"""
    torch.set_num_threads(1)
    byid={r.id:r for r in bundle(["main","scout","combined"]).itertuples()}
    versions=read(result("fit_probe")/"done.json")["models"]
    rows=[]
    for prefix in ["Q","B1"]:
        road=[byid["A-"+k+"-"+prefix] for k in ("L","S09")]
        d,e=[get(r) for r in road]
        f,u=history(d)
        g,v=history(e)
        a0=first_distinct(*road)
        for m in versions:
            net=restore(m["model"],m["sha"])
            p=net(inputs(f,u,m["variant"]))[:,0].sigmoid().numpy()
            q=net(inputs(g,v,m["variant"]))[:,0].sigmoid().numpy()
            n=min(len(p),len(q))
            distinct=first((p[:n]>.5)!=(q[:n]>.5))
            for k in (range(145,152) if prefix=="Q" else range(130,147)):
                brake=byid["A-L-"+prefix[0]+str(k)]
                assert compare(brake,road[0])["first_send"]==k
                passed=road[1]
                if prefix=="Q":
                    passed=byid["A-S09-R"+str(k)]
                    assert compare(passed,road[1])["first_send"]==k
                rows.append(dict(prefix=prefix,k=k,j=k-1,score_L=p[k-1],score_S09=q[k-1],
                     votes_separate=p[k-1]>.5 and q[k-1]<=.5,first_vote_difference=distinct,
                     action_effective=k*.05,brake=brake.id,go=passed.id,go_ok=passed.passage and passed.contact,
                     long_C=brake.long_C,short_C=brake.short_C,margin_mm=brake.margin_mm,model=m["name"],**a0))
    table(rows,out/"fork_probe.csv")
    return dict(n=len(rows),advisory_only=True)


def partitions(t,out):
    lookup={r.id:r for r in t.itertuples()}
    a0=t[(t.batch==path("main").name)&t.method.isin(["B1","HU"])&t.road.isin(FULL)]
    mirror=t[(t.group=="A")&t.road.isin(SPLIT)&t.method.isin(["B1",*FAMILY])]
    assert len(a0)==len(mirror)==10
    table(a0,out/"full10.csv")
    table(mirror,out/"mirror10.csv")
    pairs=[]
    for r in t.itertuples():
        tag=r.id.split("-")[0]
        b=lookup[tag+"-"+r.road+"-B1"]
        q=r.strict_pair and b.strict_pair
        request=pd.notna(r.request)
        withdrawal=r.method=="Task" and request
        pairs.append(dict(id=r.id,base=b.id,base_pass=b.passage,base_C=b.contact,
                      base_qualified=b.strict_pair,issued_zero=pd.notna(r.send),request=request,
                      false_stop=(pd.notna(r.send) if b.passage and b.strict_pair else None),
                      mistaken_revocation=(withdrawal if b.passage and b.strict_pair else None),
                      new_near_s=r.near_s-b.near_s,delta_exit_s=r.exit_s-b.exit_s,
                      delta_progress30_m=r.progress30-b.progress30,both_eligible=q,
                      passage_pair=("ineligible" if not q else
                          "both" if r.passage and b.passage else "new_only" if r.passage else
                          "base_only" if b.passage else "neither")))
    table(pairs,out/"counterparts.csv")
    forks=[]
    for k in range(145,152):
        for road in ("L","S09"):
            base="A-"+road+"-"
            brake=lookup[base+"Q"+str(k)]
            go=lookup[base+"R"+str(k)]
            from evidence_cobra_grid import compare
            p=compare(brake,go)
            assert p["first_send"]==k
            forks.append(dict(**p,margin=brake.margin_mm,short_C=brake.short_C,long_C=brake.long_C,
                              short=brake.short,long=brake.long,release=go.passage,release_C=go.contact,
                              release_exit=go.exit_s,release_confirm=go.recovered,release_gap=go.max_no_contact_s,
                              release_pair=go.strict_pair,brake_pair=brake.strict_pair))
    table(forks,out/"forks.csv")
    old=read(path("history")/"done.json")["trace"]["P01"]
    bridge=lookup["old-L-HU"]
    test=sha256(get(bridge,"raw").tobytes()).hexdigest()
    assert old["physics"]==test and old["sent"]==bridge.wire_hash
    transfers=[]
    for r in t[(t.road=="L")&t.method.isin(["HU","Task"])].itertuples():
        end_ok=r.ticks==737
        approved=bool(r.both_C and r.prefix_ok and end_ok and r.method=="Task")
        transfers.append(dict(id=r.id,short_C=r.short_C,long_C=r.long_C,
             old_endpoint=end_ok,task_revocation=r.method=="Task" and pd.notna(r.send),
             same_P01=sha256(get(r,"raw").tobytes()).hexdigest()==test,paired=r.strict_pair,
             candidate=approved,old_hash=test))
    table(transfers,out/"handoff.csv")
    return lookup


@torch.no_grad()
def verify_shadow(t,lookup,out):
    # Separate CPU forward over the saved model, using past-only observations rebuilt from CSV.
    models=read(result("fit_probe")/"done.json")["models"]
    traces=pd.concat([pd.read_csv(result(s)/"shadow_trace.csv",float_precision="round_trip")
                      for s in ("shadowA","shadowV","shadowH")])
    scores=pd.concat([pd.read_csv(result(s)/"shadow.csv") for s in ("shadowA","shadowV","shadowH")])
    table(scores,out/"shadow.csv")
    grouped=[]
    for (g,m),q in scores.groupby(["group","model"]):
        p=q[q.truth==0]
        b=q[q.truth==1]
        grouped.append(dict(group=g,model=m,n=len(q),passable=len(p),censored=len(b),
                           false_positive=p.false_alarm.eq(True).sum(),missed=b.first_tick.isna().sum(),
                           not_before_rear=b.missing_before_rear.eq(True).sum()))
    table(grouped,out/"shadow_groups.csv")
    rows=[]
    trace_pairs=[]
    for name,data in traces.groupby("id"):
        r=lookup[name]
        d=get(r)
        f,u=history(d)
        ref="A" if r.group=="H7" else r.group
        other=ref+"-L-B1"
        long=lookup.get(other)
        valid=long is not None and r.road in ["S05","S07","S09"]
        if valid:
            trace_pairs.append(dict(id=name,base=other,**first_distinct(r,long)))
        for m in models:
            net=restore(m["model"],m["sha"])
            x=inputs(f,u,m["variant"])
            h=((x-net.offset)/net.scale).clamp(-5.,5.)
            for i in (0,2,4):
                layer=net.layers[i]
                h=h@layer.weight.T+layer.bias
                if i<4:
                    h=h.tanh()
            p=h.sigmoid().numpy()[:,0]
            err=np.max(abs(p-data[m["name"]].values))
            mismatch=int(((p>.5)!=(data[m["name"]].values>.5)).sum())
            assert err<1e-10 and not mismatch
            t0=d.t.values
            hit=(p>.5)&(d.ref.values>0)
            before=(t0<r.low_front) if pd.notna(r.low_front) else np.ones(len(d),bool)
            row=dict(id=name,model=m["name"],n=len(p),error=err,mismatch=mismatch,
                     pre_hits=int((hit&before).sum()),post_hits=int((hit&~before).sum()),
                     first_pre=first(hit&before),first_post=first(hit&~before))
            if valid:
                y=traces[traces.id==other][m["name"]].values
                n=min(len(p),len(y))
                row.update(base=other,first_score_diff=diff(p[:n],y[:n],1e-10),
                           first_vote_diff=diff((p[:n]>.5).astype(int),(y[:n]>.5).astype(int)))
            if r.group=="A" and r.road in ["L","S09","S05"]:
                grid=t[(t.road=="L")&t.method.str.fullmatch(r"B\d{3}")&t.prefix_ok]
                for gate in ["positive_margin","confirmed","short_C","long_C","both_C"]:
                    ks=grid[grid[gate]].send.values.astype(int)
                    row[gate+"_tested"]=len(ks)
                    row[gate+"_alarm_hits"]=int(hit[ks-1].sum()) if len(ks) else None
            rows.append(row)
    table(rows,out/"shadow_cpu.csv")
    table(trace_pairs,out/"common_history.csv")
    return max(q["error"] for q in rows)


def ledger(out):
    torch.set_num_threads(1)
    t=pd.read_csv(result("evidence")/"all.csv",float_precision="round_trip")
    lookup=partitions(t,out)
    error=verify_shadow(t,lookup,out)
    return dict(n=len(t),independent_probe_max=error,physical=int(t.trajectory.nunique()),
                slots=int(t.ticks.sum()),raw_endpoints=int(t.ticks.sum()*100),unique_wire=t.wire_hash.nunique())
