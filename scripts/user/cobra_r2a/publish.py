"""Produce a small audit bundle after the final permitted intervention."""
import csv
from campaign import *
from measure import *
from stages import selection


def harvest():
    index=[]
    waves=[]
    motion=[]
    tasks=[]
    events=[]
    contacts=[]
    phases=[]
    outcomes=[]
    marks=[]
    for folder in sorted(batches(),key=lambda f:read(f/"launch.json")["start"]):
        spec=read(folder/"launch.json")
        stage=spec["stage"]
        tag=folder.name
        result=read(folder/"exit.json")
        index.append(dict(tag=tag,stage=stage,model=spec["model"],slots=len(spec["cases"]),
                          start=spec["start"],end=result["at"],exit=result["code"],complete=result["ok"],
                          source=spec["argv"],command=spec["command"],reason=spec["reason"],
                          launch_sha256=result["launch"],end_sha256=result["done"]))
        if not result["ok"]:
            continue
        analysis=read(folder/"analysis.json")
        for i,(c,a) in enumerate(zip(spec["cases"],analysis,strict=True)):
            base=dict(batch=tag,model=spec["model"],slot=i,name=c["name"])
            contacts.append(dict(**base,**a.get("screen",a["contact"])))
            if stage in ("bench","seam"):
                waves+=a["phases"]
                continue
            if stage in ("maneuver","correction"):
                phases.extend({**base,**q} for q in a["phases"])
                v={q["phase"]:q for q in a["phases"]}
                u=v.get("parallel",{})
                motion.append({**base,**a["tests"],"end":a["result"],"behavior":a["behavior"],
                  "C":a["contact"]["C"],"severe":a["contact"]["severe"],
                  "heading_end_change_deg":v["change"]["heading_deg"] if "change" in v else None,
                  "abs_y_peak_m":max(q["y_peak_m"] for q in v.values()),
                  "parallel_m":u.get("ds_m"),"branch_y_end_m":u.get("y"),
                  "shift_occ_m":v.get("change",{}).get("s_span_m"),"return_occ_m":v.get("return",{}).get("s_span_m"),
                  "turn_time_s":v.get("change",{}).get("duration_s"),"branch_heading_error_deg":u.get("heading_peak_deg"),
                  "stage_hold":a["stage_stop"],"stop":a["stop"],"tail_data":a["tail"]})
            else:
                q=a["summary"]
                failure=q["first_failure"]
                if failure=="no_turn_permission":
                    failure=("replan_no_side" if c["method"]=="noSide" else q["done"])
                tasks.append({**base,**q,"r2a_failure":failure,"learning":"unchanged HU/Y/M3",
                              "offset_m":c["offset"],"first_handled":a["stops"][0]["handled"] if a["stops"] else None,
                              "latest_handled":a["stops"][-1]["handled"] if a["stops"] else None,
                              "severe":a["screen"]["severe"],
                              "strict_physical":bool(q["case_status"]=="PASS" and q["C"] and not a["screen"]["severe"])})
                phases.extend({**base,**q} for q in a["parts"])
                events.extend({**base,**q} for q in a["events"])
                outcomes.extend({**base,**q} for q in a["stops"])
                marks.extend({**base,**q} for q in a["marks"])
    return dict(index=index,bench=waves,maneuvers=motion,task_results=tasks,events=events,
                stops=outcomes,marks=marks,contact=contacts,phases=phases)


def decisions(rows):
    for batch in dict.fromkeys(v["batch"] for v in rows["task_results"]):
        group=[v for v in rows["task_results"] if v["batch"]==batch]
        for scene in dict.fromkeys(v["name"].split("_")[0] for v in group):
            data={r["name"].split("_")[1]:r for r in group if r["name"].startswith(scene+"_")}
            if "noSide" not in data:
                continue
            b,n,r=(data[role] for role in ("B1","noSide","R2A"))
            gain=not b["original_goal"] and r["original_goal"]
            yield dict(batch=batch,scene=scene,offset_m=b["offset_m"],B1=b["done"],B1_cross_s=b["cross"],
                B1_task=b["task"],noSide=n["done"],noSide_task=n["task"],R2A=r["done"],R2A_task=r["task"],
                R2A_arrival=r["original_goal"],R2A_attempts=r["attempts"],R2A_chain=r["exploration"],
                R2A_first_handled=r["first_handled"],R2A_all_handled=r["handled"],
                B1_loss_R2A_arrival=gain,noSide_loss_R2A_arrival=not n["original_goal"] and r["original_goal"],
                clean_triplet=not any(x["severe"] for x in data.values()),
                all_C=all(x["C"] for x in data.values()),R2A_strict=r["strict_physical"])


def deliver(folder):
    rows=harvest()
    rows["contrasts"]=list(decisions(rows))
    folder.mkdir(exist_ok=True,parents=True)
    for name,data in rows.items():
        if data:
            write_table(folder/(name+".csv"),[{k:"NA" if v is None else v for k,v in q.items()} for q in data])
    shutil.copyfile(REG,folder/"registration.json")
    shutil.copyfile(ROOT/"collision_shapes.json",folder/"collision_shapes.json")
    for f in ("qualification.json","regression.json","frozen.json","tests.txt","S5_pass.json"):
        if (ROOT/f).exists():
            shutil.copyfile(ROOT/f,folder/f)
    for d in batches():
        for f in ("launch.json","exit.json","analysis.json","runtime.json","done.json","pose.json","surface.json"):
            if (d/f).exists():
                shutil.copyfile(d/f,folder/(d.name+"_"+f))
    return rows


def finish():
    assert live() and not (ROOT/"waiting").exists() and not (ROOT/"closed.json").exists()
    assert all((d/"exit.json").exists() for d in batches())
    assert (PACK/"report_index.json").is_file()
    q=selection() if (ROOT/"qualification.json").exists() and read(ROOT/"qualification.json")["measured"] else None
    handoff=read(PACK/"report_index.json")
    assert handoff["run_id"]==ID and handoff["P0"]==bool(q)
    handoff.update(root=str(ROOT),review=str(PACK),models=identity(),model=q and q["model"],
        selected_version=q and q["label"],contact_qualified=bool(q and q["strict_C"]),
        qualification=q,time=stamp())
    if not q:
        handoff["qualification"]="BLOCKED"
    record=dict(handoff=handoff,code=sources(),disk=disk(),seconds_remaining=remaining(),
                package={p.name:sha(p) for p in PACK.iterdir() if p.is_file()})
    store(ROOT/"closed.json",record)
    atomic(EX/"A_result.json",handoff)
    announce("closed",complete=True,result=str(EX/"A_result.json"))
