"""Offline-only audit tables. Uses frozen physical events and full-precision clock."""
import csv
from collections import defaultdict
from hashlib import sha256
import sys

from cobra_r3_config import ROOT, GROUPS, G01, PACK, MiB, read, space, digest, write
from record_cobra_r3 import restore
from score_cobra_r3 import contact,index,AXIS,DT
from cobra_flex.patrol import command
import numpy as np


def summarize(path, row):
    d=restore(path,row["record"])
    start=row["hu"]
    n=(row["scored"]+99)//100
    nav=command(d["nav"][:n],read(G01)["geometry"]["wheel_radius_m"])
    wire=d["wire"][:n,0]
    real=(wire<nav)&(wire>0)
    assert int(real.sum())==row["nlimit"]
    moves=(d["applied"][:n]>0)&(d["issued"][:n]>=0)
    reduced=moves&real
    release=index((wire==nav)&moves&(np.cumsum(reduced)>0))
    early=index((wire==0)&(d["ref"][:n]>0))
    packet_delta=wire-nav
    s={k:v for k,v in row.items() if k not in ("record","actions","sensor","packets","prefix","sha")}
    s.update(timing_delay_s=row.get("delay",0.),phase_slot=row.get("phase",0.),bypass=start is None,
             effective_ticks=int(moves.sum()),first_normal_k=release,
             zero_after_release=(index((np.arange(n)>release)&(wire==0)) if release is not None else None),
             override=bool(d["override"].any()),packet_min_delta_rad_s=float(packet_delta[reduced].min()) if reduced.any() else None,
             min_limited_alpha=float(d["applied"][:n][reduced].min()) if reduced.any() else None,
             max_limited_alpha=float(d["applied"][:n][reduced].max()) if reduced.any() else None,
             limit_before_down=row["limit"]*.05<row["front_down"] if row["front_down"] and row["limit"] else None)
    assert early==row["zero"]
    if "raw" in d:
        x=d["raw"][:row["scored"]]
        tiles=d["tiles"][:row["scored"]]
        # Include the completed interval j, not k=j+1, in the pre-dispatch evidence.
        before=len(x) if start is None else min(len(x),100*(start+1))
        v=contact(x[:before],tiles[:before])
        on=x[:,19:23]>.01
        fail=index(~(on[:,:2].any(1)&on[:,2:].any(1)))
        s.update(prefix_steps=before,pre_dispatch_axes=v["both"],
                 pre_dispatch_max_gap_ms=max(v["gap_ms"]),pre_dispatch_tile_error=v["tile_error"],
                 irreversible_pre_dispatch_C_failure=not v["both"] or max(v["gap_ms"])>2 or v["tile_error"]>1e-4,
                 first_axis_gap_s=(fail+1)*.0005 if fail is not None else None)
    if "raw" in d and row["road"]=="L":
        x=d["raw"][:row["scored"]]
        for j,key in enumerate(("rl_mm","rr_mm")):
            s[key]=float((.30-float(x[:,5+j].max()))*1000)
        if row["confirm"] is not None:
            a=round(row["confirm"]/DT)-1
            speed=x[a:,7:10].astype(float)
            v=np.hypot(speed@AXIS,speed[:,1])
            yaw=abs(d["extra"][a:len(x),0])
            wheel=abs(x[a:,11:15])
            bad=(wheel.max(1)>.2)|(v>.01)|(yaw>.05)
            onset=np.flatnonzero(bad & ~np.r_[False,bad[:-1]])
            assert len(onset)==row["breaks"]
            s.update(speed_exit_steps=int((v>.01).sum()),yaw_exit_steps=int((yaw>.05).sum()),
                     wheel_exit_steps=int((wheel.max(1)>.2).sum()),out_ms=.5*bad.sum(),
                     worst_rad_s=float(wheel.max()),peak_v_mps=float(v.max()),
                     post_confirm_mm=1000*float((x[-1,:3].astype(float)-x[a,:3])@AXIS))
    if not s["behavior"]:
        s["failure"]=";".join(k for k,b in (
            ("truncated",not row["complete"]),("off_route",row["edge"] is not None),
            ("missed_HU",row["road"]=="L" and start is None),
            ("no_zero",row["road"]=="L" and early is None),
            ("lost",row["road"]=="L" and row["lost"]),
            ("unsupported",row.get("upstream") is False),("active_restart",row["redrive"] is not None),
            ("unconfirmed",row["road"]=="L" and row["confirm"] is None),
            ("hold_exit",bool(row["breaks"])),("false_stop",row["road"]!="L" and row["proposal"] is not None),
            ("incomplete_pass",row["road"]!="L" and row["recovery"] is None)) if b) or "other_gate"
    s["evidence_sha"]=row["record"]["sha"]
    s["intervention"]=bool(reduced.any() or early is not None)
    s["driver"]="HU_bypass" if start is None else "autonomous"
    s["active_dispatch_count"]=int((d["issued"][:n]>=0).sum())
    return s,{k:d[k] for k in ("x","rx","proposal","wire","stop")}


def compare(record, other):
    n=min(len(record["wire"]),len(other["wire"]))
    def neq(name,start=0,end=None,eps=0.):
        a=record[name][:n,start:end]
        b=other[name][:n,start:end]
        return index((abs(a-b)>eps).any(1))
    packets=[v["rx"][:n,2:].reshape(n,4,5) for v in (record,other)]
    differ=(np.abs(packets[0][:,:,0]-packets[1][:,:,0])>1e-8)
    for x in packets:
        differ&=(x[:,:,3]>0)&(x[:,:,4]>0)
    return {"first_imu_diff_j":neq("rx",0,2,1e-8),
            "first_wheel_diff_j":index(differ.any(1)),
            "first_feature_diff_j":neq("x",0,None,1e-8),
            "first_wire_diff_k":neq("wire"),"first_move_diff_j":neq("proposal",5,6,1e-8)}


def table(path,items):
    assert items and not path.exists()
    with path.open("x",newline="") as f:
        rows=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in items for k in r)))
        rows.writeheader()
        for r in items:
            rows.writerow({k:"NA" if r.get(k) is None else r[k] for k in rows.fieldnames})


def results(folder):
    records={}
    cars=[]
    stage=read((folder if (folder/"launch.json").exists() else folder.parent)/"launch.json")["cfg"]
    for row in read(folder/"vehicles.json"):
        s,d=summarize(folder,row)
        model=row.get("model",stage["model"])
        key=(row["um"],s["timing_delay_s"],s["phase_slot"],model)
        cars.append(dict(model=model,**{k:v for k,v in s.items() if k!="model"}))
        by=records.setdefault(key,{})
        assert row["road"] not in by and not s["override"]
        by[row["road"]]=s,d
    pairs=[]
    for (u,delay,phase,model),by in records.items():
        if "L" not in by:
            continue
        long,y=by["L"]
        for r in ("S05","S06","S07","U55","U65"):
            if r not in by:
                continue
            short,x=by[r]
            record=dict(grid=long["grid"],um=u,delay=delay,phase=phase,model=model,road=r,short=short["slot"],long=long["slot"],
                        behavior=long["behavior"] and short["behavior"],C=long["C"] and short["C"],
                        joint=long["success"] and short["success"],**compare(x,y))
            pairs.append(record)
    return cars,pairs


def training():
    updates=[]
    for stage,value in read(ROOT/"state.json")["results"].items():
        p=ROOT/stage
        c=read(p/"launch.json")["cfg"]
        if c["kind"]!="ppo":
            continue
        for path in sorted(p.glob("batch_*/update.json")):
            a=read(path)
            pure=p/f"pure_{a['index']:02d}/vehicles.json"
            s={k:v for k,v in a.items() if k not in ("vehicles","epochs")}
            epoch=a["epochs"][-1]
            s.update(stage=stage,stage_ok=value["ok"],epochs=len(a["epochs"]),**epoch)
            for label,rows in [("sample",a["vehicles"]),("pure",read(pure) if pure.exists() else [])]:
                s[label+"_ticks"]=sum(r["ticks"] for r in rows)
                for road in ("D","S05","S06","S07","L"):
                    q=[r for r in rows if r["road"]==road]
                    s[label+"_"+road]=[len(q),sum(r["behavior"] for r in q),sum(r["success"] for r in q)]
            for k,v in zip(("loss_penalty","redrive_penalty","protected","pass_score","progress","reg"),np.asarray([x["reward"] for x in a["vehicles"]]).sum(0)):
                s[k]=float(v)
            s.update(no_opportunity=sum(v["no_opportunity"] for v in a["vehicles"]),
                     post_loss=sum(v["after_loss"] for v in a["vehicles"]),
                     total_credit=sum(v["credited"] for v in a["vehicles"]))
            updates.append(s)
    return updates


def approach_prefixes():
    """Detect exact 5 s prefix collisions; retain positions even when a signal is ambiguous."""
    groups=defaultdict(lambda:defaultdict(set))
    for stage in read(ROOT/"state.json")["results"]:
        path=ROOT/stage
        cfg=read(path/"launch.json")["cfg"]
        if cfg["script"]!="sim_cobra_r3":
            continue
        partition={"validate":"V","held":"H","held_edge":"H"}.get(cfg["kind"],"development")
        for file in path.rglob("vehicles.json"):
            for r in read(file):
                assert r["ticks"]>=100
                key=(partition,r["um"])
                ref=f"{file.parent.relative_to(ROOT)}:{r['slot']}"
                groups["physics",r["prefix"]][key].add(ref)
                if "record" in r:
                    with np.load(file.parent/r["record"]["path"],allow_pickle=False) as arrays:
                        h=sha256(arrays["rx_0"][:100].tobytes()).hexdigest()
                    groups["received",h][key].add(ref)
    return [dict(signal=signal,sha=h,positions=len(keys),splits=len({k[0] for k in keys}),
                 vehicles=sum(map(len,keys.values())),locations=sorted(keys),
                 examples=[min(keys[k]) for k in sorted(keys)])
            for (signal,h),keys in sorted(groups.items())]


def cases_by_origin(rows):
    groups=defaultdict(dict)
    for r in rows:
        key=(r["stage"],r["grid"],r["model"],r["um"],r["timing_delay_s"],r["phase_slot"])
        assert r["road"] not in groups[key]
        groups[key][r["road"]]=r
    for (stage,grid,model,u,delay,phase),records in groups.items():
        roads=sorted(records)
        long=records.get("L")
        item=dict(stage=stage,grid=grid,um=u,delay=delay,phase=phase,model=model,roads="+".join(roads),
                  n=len(records),all_pass=all(t["behavior"] for t in records.values()),
                  all_strict=all(t["success"] for t in records.values()))
        for r in roads:
            a=records[r]
            item[r]=int(a["behavior"])
            if long and r not in ("L","D"):
                item["B"+r]=int(long["behavior"] and a["behavior"])
                item["J"+r]=int(long["success"] and a["success"])
        yield item


def epochs(stage):
    """Pull only control-rate fields. Never invent hypothetical braking labels."""
    folder=ROOT/stage
    for r in read(folder/"vehicles.json"):
        path=folder/r["record"]["path"]
        assert digest(path)==r["record"]["sha"]
        with np.load(path,allow_pickle=False) as z:
            d={k:z[k+"_0"] for k in ("labels","est","base","rx","applied","stop","ref","proposal","active","issued","wire")}
        yield r,d


def snapshots(stage, verified=None):
    for r,d in epochs(stage):
        y=d["labels"]
        p=d["est"]
        alert=r["alert"]
        detected=index(p[:,0]>=.5)
        acquired=index((p[:,1]>=.5)&(p[:,0]>=.5))
        # Rear proxy integrates only on real refreshes; uses the first observable period after t0.
        j_start=index(y[:,0]==1.)
        n=len(p)
        proxy=np.full(n,np.nan)
        if j_start is not None:
            proxy[j_start:]=np.cumsum(d["base"][j_start:,40])-d["base"][j_start,40]
        # Count a probe at proposal j only when the MOVE was issued at k=j+1.
        probes=np.r_[(d["applied"][1:]>0)&(d["applied"][1:]<.999)&(d["issued"][1:]>=0),False]
        if r["proposal"] is not None:
            probes[r["proposal"]:]=False
        ix={"HU":alert,"first_probe":index(probes),"STOP":r["proposal"],"pre_wire":r["zero"]}
        for label,j in ix.items():
            if j is None or j>=n:
                continue
            out=dict(stage=stage,slot=r["slot"],road=r["road"],um=r["um"],tag=r.get("tag"),
                     prefix_ok=None if verified is None else verified[r["slot"]],
                     alarm_j=alert,event=label,j=j,controlled=r["controlled"],detected_j=detected,
                     recovery_j=acquired,truth_s=r["front"] if r["road"]!="D" else None,
                     recovery_s=r["recovered_both"],anomaly=p[j,0],recovered=p[j,1],confidence=p[j,5],
                     rho_hat=p[j,2],s_hat=p[j,2]*154,stop_hat=p[j,3]*154,M_hat=p[j,4]*154)
            if out["truth_s"] is not None and detected is not None:
                out["onset_delta_s"]=detected*.05-out["truth_s"]
            if np.isfinite(y[j,2]):
                out.update(s_mm=y[j,2]*154,rho=y[j,2],s_error=(p[j,2]-y[j,2])*154,
                           rear_proxy_error=(proxy[j]-y[j,2])*154)
            if np.isfinite(y[j,7]):
                out.update(stop_mm=y[j,3]*154,M_mm=y[j,7]*154,stop_error=(p[j,3]-y[j,3])*154,
                           M_error=(p[j,4]-y[j,7])*154,optimistic=bool(p[j,4]>0>=y[j,7]))
            yield out


def errors(rows):
    group=defaultdict(list)
    for row in rows:
        if row["prefix_ok"] is False:
            continue
        group[row["stage"],row["event"]].append(row)
    for (name,event),q in group.items():
        out=dict(stage=name,event=event,n=len(q),under10=sum(r.get("s_error",0)<-10 for r in q),
                 optimism=sum(bool(r.get("optimistic"))for r in q))
        for k in ("s_error","rear_proxy_error","stop_error","M_error","onset_delta_s"):
            a=np.array([r[k] for r in q if r.get(k) is not None])
            out[k+"_n"]=len(a)
            if len(a):
                out.update({k+"_mae":abs(a).mean(),k+"_P90":np.quantile(abs(a),.9),k+"_bias":a.mean()})
        yield out


def scoreboard(stages):
    for stage in stages:
        vs=read(ROOT/stage/"vehicles.json")
        for road in sorted(set(v["road"] for v in vs)):
            q=[v for v in vs if v["road"]==road]
            yield dict(stage=stage,road=road,n=len(q),alert=sum(v["alert"] is not None for v in q),
                  real_zero=sum(v["zero"] is not None for v in q),bypass=sum(v["hu"] is None for v in q),
                  lost=sum(v["lost"]for v in q) if road=="L" else None,
                  safe=sum(v["safe"] for v in q) if road=="L" else None,
                  redrive=sum(v["redrive"] is not None for v in q),
                  behavior=sum(v["behavior"]for v in q),qualified=sum(v["C"] for v in q),
                  joint=sum(v["success"]for v in q))


def inspect(stages):
    prefix=[]
    totals=[]
    for stage in stages:
        vs=read(ROOT/stage/"vehicles.json")
        cfg=read(ROOT/stage/"launch.json")["cfg"]
        for r in vs:
            limits=set(r["load_fraction"])
            totals.append(dict(stage=stage,um=r["um"],road=r["road"],slot=r["slot"],
                start=r["alert"],first_C_s=r["first_C_s"],cause=r["first_C"],first_front=r["front"],
                front_load_s=r["wet"],peak_gap=max(r["gap_ms"]),gap_each=r["gap_ms"],duty_min=min(limits),
                first_dispatch_failure=r["pre_dispatch_failure"],both=r["both"],C=r["C"]))
        for u in sorted({r["um"]for r in vs}):
            q=[r for r in vs if r["um"]==u]
            # Compare exact physical prefixes with the long scene; never use one as the other's feature.
            long=next((r for r in q if r["road"]=="L"),None)
            if long is None:
                continue
            with np.load(ROOT/stage/long["record"]["path"]) as z:
                keys=("fingerprint","rx","base","est","proposal","wire","nav")
                w={k:z[k+"_0"] for k in keys}
            for r in q:
                if r is long:
                    continue
                with np.load(ROOT/stage/r["record"]["path"]) as z:
                    d={k:z[k+"_0"] for k in keys}
                n=min(len(w["rx"]),len(d["rx"]))
                def diff(k):
                    change=np.abs(w[k][:n].astype(float)-d[k][:n].astype(float))
                    return index((change.reshape(n,-1)>(0 if k in ("rx","nav","wire") else 1e-8)).any(1))
                mismatch={k:diff(k) for k in keys}
                ref=min([n]+[mismatch[k] for k in ("rx","nav") if mismatch[k] is not None])
                for k in ("base","est","proposal","wire"):
                    assert mismatch[k] is None or mismatch[k]>=ref,(stage,u,r["road"],mismatch)
                prefix.append(dict(stage=stage,um=u,grid=cfg["grid"],road=r["road"],**mismatch))
    return totals,prefix


def course_metrics():
    """Keep different development schedules separate from the five common nominal starts."""
    rows=[]
    for stage,value in read(ROOT/"state.json")["results"].items():
        folder=ROOT/stage
        cfg=read(folder/"launch.json")["cfg"]
        if cfg["kind"]!="ppo" or not value["ok"]:
            continue
        checkpoints=sorted(folder.glob("pure_*/vehicles.json"))
        rank=[]
        for i,file in enumerate(checkpoints):
            v=read(file)
            for tag in ("all","fixed"):
                data={(r["um"],r.get("delay",0),r.get("phase",0),r["road"]):r for r in v
                      if tag=="all" or (r["um"] in GROUPS["fixed"] and not r.get("delay") and not r.get("phase"))}
                long={k[:3]:r for k,r in data.items() if k[3]=="L"}
                paired=[(l,data[k+("S06",)]) for k,l in long.items() if k+("S06",) in data]
                bad=sum(r["lost"] or not r.get("upstream",False) for r in long.values())
                both=sum(l["behavior"] and s["behavior"] for l,s in paired)
                wrong=sum((r["redrive"] is not None) if k[-1]=="L" else
                          (r["proposal"] is not None or r["zero"] is not None) for k,r in data.items())
                held=sum(r["behavior"] for r in long.values())
                if tag=="all":
                    rank.append((bad,-both,wrong,-held,i))
                row=dict(stage=stage,index=i,group=tag,sha=read(folder/f"batch_{i:02d}/update.json")["sha"],
                         n=len(data),unsafe=bad,wrong=wrong,pairs=len(paired),B06=both,
                         safe=sum(r["safe"] for r in long.values()),L_hold=held,
                         redrive=sum(r["redrive"] is not None for r in long.values()))
                for road in ("D","S05","S06","S07","L"):
                    q=[r for r in data.values() if r["road"]==road]
                    row[road+"_pass"]=sum(r["behavior"] for r in q)
                    row[road+"_n"]=len(q)
                rows.append(row)
        for row in rows:
            if row["stage"]==stage:
                row["best"]=row["index"]==min(rank)[-1]
                row["latest"]=row["index"]==len(checkpoints)-1
    return rows


def fork_comparison():
    """Matched action evidence. Failed exact matches are rows, not training pairs."""
    parents={}
    for stage,receipt in read(ROOT/"state.json")["results"].items():
        path=ROOT/stage
        cfg=read(path/"launch.json")["cfg"]
        if not receipt["ok"] or cfg["kind"]!="fork":
            continue
        audited=read(ROOT/("audit_"+stage)/"done.json")[stage]
        for r in read(path/"vehicles.json"):
            i=r["slot"]
            spec=cfg["cases"][i]
            source=spec["origin"]
            if source not in parents:
                parents[source]=read(ROOT/source/"vehicles.json")
            ref=next(x for x in parents[source] if all(x.get(k,0)==r.get(k,0) for k in ("um","road","phase","delay")))
            proof=audited[i]
            valid=all(proof["same_parent"].values())
            j=proof["intervention_j"]
            item=dict(stage=stage,slot=i,origin=source,source_slot=ref["slot"],road=r["road"],um=r["um"],
                      tag=r["tag"],j=j,actions=spec["actions"],matched=valid,
                      rejected_fields=";".join(k for k,v in proof["same_parent"].items() if not v),
                      parent_pass=ref["behavior"],branch_pass=r["behavior"],
                      parent_loss=ref["lost"] if r["road"]=="L" else None,
                      branch_loss=r["lost"] if r["road"]=="L" else None)
            if not valid and not proof["same_parent"]["base"] and source!="mesh":
                old=restore(ROOT/source,ref["record"])["base"][:j+1]
                new=restore(path,r["record"])["base"][:j+1]
                item.update(base_delta_max=np.abs(old-new).max(),
                            base_diff_cols=sorted(set(np.nonzero(old!=new)[1].tolist())))
            if (valid and ref["proposal"]==j and "M_now_mm" in ref and "M_now_mm" in r
                    and r["proposal"]>=j):
                item.update(immediate_mm=ref["M_now_mm"],wait_mm=r["M_now_mm"],
                            loss_mm=ref["M_now_mm"]-r["M_now_mm"],wait_steps=r["proposal"]-j)
            yield item


def report():
    from seal_cobra_r3 import result, gate
    state=read(ROOT/"state.json")
    assert not state["active"]
    space(16*MiB,kind="close")
    PACK.mkdir(parents=True,exist_ok=True)
    stages=[]
    checks=[]
    predictions=[]
    development=[]
    forks=[]
    for stage,value in state["results"].items():
        if not value["ok"]:
            continue
        folder=ROOT/stage
        cfg=read(folder/"launch.json")["cfg"]
        kind=cfg["kind"]
        if kind in ("held","validate","reload"):
            result(stage)
            gate(stage,cfg)
            stages.append(stage)
            if kind=="held":
                checks.append(stage)
        if kind in ("held","validate","challenge","dev","fork","reload","contact"):
            development.append(stage)
            verified=None
            if kind=="fork":
                evidence=read(ROOT/("audit_"+stage)/"done.json")[stage]
                verified={e["slot"]:all(e["same_parent"].values()) for e in evidence}
            if kind in ("held","validate","challenge","fork"):
                predictions.extend(snapshots(stage,verified))
            if kind=="fork":
                for r in read(folder/"vehicles.json"):
                    forks.append(dict(stage=stage,prefix_ok=verified[r["slot"]],
                                      **{k:v for k,v in r.items() if k not in ("record","prefix","sensor","packets")}))
        if kind=="ppo":
            development.extend(str(p.parent.relative_to(ROOT)) for p in sorted(folder.glob("pure_*/vehicles.json")))
    cars=[]
    pairs=[]
    for st in stages:
        c,p=results(ROOT/st)
        cars.extend(dict(stage=st,**r) for r in c)
        pairs.extend(dict(stage=st,**r) for r in p)
    totals,prefix=inspect(checks)
    fits=[ROOT/name for name,r in state["results"].items() if r["ok"] and (ROOT/name/"brake_pairs.json").exists()]
    cost=[dict(fit=fits[-1].name,**q) for q in read(fits[-1]/"brake_pairs.json")]
    for name,items in (("cars",cars),("pairs",pairs),("origins",list(cases_by_origin(cars))),
            ("courses",course_metrics()),("wait_cost",cost),
            ("fork_pairs",list(fork_comparison())),
            ("estimate",predictions),("errors",list(errors(predictions))),("controlled",forks),
            ("ppo",training()),("approach",approach_prefixes()),("contacts",totals),("common_prefix",prefix),
            ("stages",list(scoreboard(development)))):
        table(PACK/(name+".csv"),items)


if __name__=="__main__":
    import fcntl
    from cobra_r3_config import LOCK
    with LOCK.open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report()
