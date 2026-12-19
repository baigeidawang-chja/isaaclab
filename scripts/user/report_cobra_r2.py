"""Offline-only audit tables. Uses frozen physical events and full-precision clock."""
import csv
from collections import defaultdict
from hashlib import sha256
import sys

from cobra_r2_config import ROOT, G01, PACK, MiB, read, space, digest, write
from record_cobra_r2 import restore
from score_cobra_r2 import contact,index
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
        for r in ("S08","S07"):
            if r not in by:
                continue
            short,x=by[r]
            record=dict(um=u,delay=delay,phase=phase,model=model,road=r,short=short["slot"],long=long["slot"],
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
                for road in ("D","S05","S07","S08","L"):
                    q=[r for r in rows if r["road"]==road]
                    s[label+"_"+road]=[len(q),sum(r["behavior"] for r in q),sum(r["success"] for r in q)]
            updates.append(s)
    return updates


def approach_prefixes():
    """Detect exact 5 s prefix collisions; retain positions even when a signal is ambiguous."""
    groups=defaultdict(lambda:defaultdict(set))
    for stage in read(ROOT/"state.json")["results"]:
        path=ROOT/stage
        cfg=read(path/"launch.json")["cfg"]
        if cfg["script"]!="sim_cobra_r2":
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


if __name__=="__main__":
    import fcntl
    from cobra_r2_config import DATA
    from seal_cobra_r2 import result
    with (DATA/".cobra_4g0.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not read(ROOT/"state.json")["active"]
        space(16*MiB,kind="close")
        PACK.mkdir(parents=True,exist_ok=True)
        for st in sys.argv[1:]:
            config,_=result(st)
            assert config["kind"] in ("held","held_edge","validate")
            cars,pairs=results(ROOT/st)
            table(PACK/(st+"_cars.csv"),cars)
            if pairs:
                table(PACK/(st+"_pairs.csv"),pairs)
        table(PACK/"ppo.csv",training())
        table(PACK/"approach.csv",approach_prefixes())
