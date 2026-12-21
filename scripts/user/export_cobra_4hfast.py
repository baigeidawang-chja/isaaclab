"""Generate a new compact review bundle from sealed runs. Never write to a vehicle log."""
from pathlib import Path
import csv
import json
import numpy as np
from run_cobra_4hfast import PACK, ID, REPO, ROOT, REG, read, sha, store, disk, identity, current
from analyze_cobra_4hfast import checked, analyze_slot, load_slot, AXIS, index, DT, TICK, read_radius

WHEELS=("FL","FR","RL","RR")


def plain(value):
    return value.item()


def write_table(path,rows):
    with path.open("x",encoding="utf-8") as f:
        table=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        table.writeheader()
        for row in rows:
            table.writerow({k:"NA" if row.get(k) is None else row[k] for k in table.fieldnames})


def audit_case(key,meta,rows,d):
    wire=d["wire"]
    x=d["raw"]
    n=len(rows)
    assert x.shape==(n*100,43)
    # At decision k use p[k]; position AFTER the issued packet is kept in separate columns.
    pos=x[99::100,:3].astype(float)@AXIS
    records=[]
    marks=[]
    for k,row in enumerate(rows):
        p=row["p"]
        sl=slice(100*k,100*k+100)
        r=dict(**key,k=k,t=k*TICK,phase=row["phase"],task=row["task"],s_pre=p[0],l_pre=p[1],psi_pre=p[2],
            original=row["original"],ref=row["ref"],ref_y=row["ref_y"],ref_psi=row["ref_psi"],ref_yaw=row["ref_yaw"],
            b1=row["b1"],nav=row["nav"],yaw_cmd=row["yaw"],source=row["src"],hu=row["hu_p"],
            move=row.get("proposed"),m3=row.get("m3"),s_post=pos[k],l_post=x[sl][-1,1],
            v_progress=(pos[k]-p[0])/TICK,wz_post=d["extra"][sl][-1,0],
            rear_max=x[sl,5:7].max(),front_max=x[sl,3:5].max())
        for j,name in enumerate(WHEELS):
            r["sent_"+name]=wire[k,j]
            r["s_"+name]=x[sl][-1,j+3]
            r["l_"+name]=d["extra"][sl][-1,j+1]
            r["w_"+name]=x[sl][-1,j+11]
        records.append(r)
        if row.get("mark"):
            m=row["mark"]
            assert m["sample"]<=m["arrival"]<=m["decision"]==k and row["phase"] in ("forward","trial","final")
            marks.append(dict(**key,record="observation",t=k*TICK,heading=p[2],demand=row["ref"],attempt=row["task"],**m))
    s=meta["summary"]
    j=meta["case"]["method"]
    status=("baseline_unassessed" if j=="B1" else "calibration" if j in ("left","right")
            else "reported_for_replan" if s["handled"] else "protection_unresolved" if s["zero"] is not None
            else "anomaly_passed" if marks and s["arrived"] else "normal_passed" if s["arrived"] else "attempt_failed")
    marks.append(dict(**key,record="assessment_offline",state=status,unobserved="unknown",
        actual_attempts=s["tried"],n_marks=len(marks)))
    return records,marks


def divergence(tag,name,left,right):
    a,u=left
    b,v=right
    n=min(len(a),len(b))
    def different(x,y):
        m=min(len(x),len(y))
        k=index((x[:m]!=y[:m]).reshape(m,-1).any(1))
        return None if k is None else int(k)
    coord=lambda rows:np.array([q["p"] for q in rows])
    wire=different(u["wire"],v["wire"])
    pre=100*(n if wire is None else wire)
    return dict(batch=tag,pair=name,common_ticks=n,first_wire_k=wire,
          pose_first_k=different(coord(a),coord(b)),rx_first_k=different(u["rx"],v["rx"]),
          same_before_wire=bool(np.array_equal(u["raw"][:pre],v["raw"][:pre])),
          before_wire_max_pos_mm=float(abs(u["raw"][:pre,:3]-v["raw"][:pre,:3]).max()*1000) if pre else None,
          first_wire_left=None if wire is None else u["wire"][wire].tolist(),
          first_wire_right=None if wire is None else v["wire"][wire].tolist(),
          common_proposals=all(x.get("proposed")==y.get("proposed") and x.get("m3")==y.get("m3") for x,y in zip(a,b)))


def brief(tag):
    folder,cfg=checked(tag)
    assert cfg["models"]==identity()
    rt=read(folder/"runtime.json")
    assert rt["full_config_equal"] and rt["source_USD_equal"] and not rt["iq_valid"]
    assert read(folder/"filters.json")["paths"]
    assert read(folder/"done.json")
    with np.load(folder/"settled.npz") as z:
        assert z["raw"].shape[0]==2000
    return folder,cfg


def export(dest):
    assert not current() and not dest.exists()
    disk(64<<20)
    tags=sorted([f.parent.name for f in ROOT.glob("*/exit.json")],key=lambda x:read(ROOT/x/"launch.json")["start"])
    manifest=dict(id=ID,root=str(ROOT),models=identity(),registration=read(REG),freeze=read(ROOT/"freeze.json"),runs={})
    dest.mkdir(parents=True)
    summaries=[]
    metrics=[]
    stops={}
    check=[]
    paths=[]
    with (dest/"events.jsonl").open("x") as events,(dest/"risk_records.jsonl").open("x") as risk:
        def line(f,x):
            print(json.dumps(x,default=plain,allow_nan=False),file=f)
        for tag in tags:
            folder=ROOT/tag
            end=read(folder/"exit.json")
            config=read(folder/"launch.json")
            logs=manifest["runs"][tag]=dict(exit=end,command=config["launcher"],launch=sha(folder/"launch.json"),
              start=config["start"],settings=config["settings"],offset=config["cases"][0]["offset"],series={})
            if not end["ok"]:
                continue
            folder,cfg=brief(tag)
            for i,c in enumerate(cfg["cases"]):
                meta,rows,d=analyze_slot(folder,i,c)
                name=c["name"]
                key=dict(batch=tag,case=name,slot=i)
                logs["series"][name]={f.name:sha(f) for f in sorted((folder/f"slot{i:02d}").iterdir())}
                assert read(folder/"done.json")[name]==dict(k=len(rows)-1,reason=rows[-1]["done"])
                summary=meta["summary"]
                summaries.append(dict(**key,offset=c["offset"],**summary))
                for s in meta["segments"]:
                    metrics.append(dict(**key,**s))
                stops[tag+"/"+name]=dict(stops=meta["stops"],contact=meta["contact"],old=meta["old"])
                for event in meta["events"]:
                    line(events,dict(**key,**event))
                line(events,dict(**key,event="end",t=len(rows)*TICK,reason=summary["end"]))
                records,marks=audit_case(key,meta,rows,d)
                for entry in marks:
                    line(risk,entry)
                if cfg["demo"] or name.startswith("dry"):
                    paths.extend(records)
                if cfg["demo"]:
                    assert c["offset"]==.01130 and cfg["settings"]==manifest["freeze"]["settings"]
                    assert all(cfg["sources"][p]==h for p,h in manifest["freeze"]["control"].items() if not p.endswith("run_cobra_4hfast.py"))
    for tag,pair,i,other,j in ([("main6retry","S"+str(i+1)+" B1/H",2*i,"main6retry",2*i+1) for i in range(6)] +
            [("main6retry","S5/S6 H",9,"main6retry",11),("main6retry","S5 H/no_side",9,"noSide",0),
             ("main6retry","S6 H/no_side",11,"noSide",1)]):
        check.append(divergence(tag,pair,load_slot(ROOT/tag,i),load_slot(ROOT/other,j)))
    write_table(dest/"prefix.csv",check)
    write_table(dest/"metrics.csv",metrics)
    write_table(dest/"cases.csv",summaries)
    write_table(dest/"tracks.csv",paths)
    store(dest/"stops.json",stops)
    store(dest/"manifest.json",manifest)
    print("verified",len(summaries),"slots",len(paths),"control rows in compact bundle",dest)


if __name__=="__main__":
    export(PACK)
