"""Write the compact evidence package. Derive scores and trajectories from real end points."""
import csv
import json
import shutil
import shlex
from pathlib import Path
import numpy as np
from run_cobra_4hfast_r1 import ROOT, REG, PACK, REPO, checked, read, store, sha, ID, stamp, disk
from analyze_cobra_4hfast_r1 import data, load_slot, index
from analyze_cobra_4hfast import AXIS
from review_cobra_4hfast_r1 import assess
from shadow_cobra_4hfast_r1 import shadow, branch_rows, FIT
from recover_cobra_4hfast_r1 import development
from export_cobra_4hfast import write_table


def source_files(folder):
    return {str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def raw_index():
    runs = {}
    slots = []
    for receipt in sorted(ROOT.glob("*/launch.json"), key=lambda t:read(t)["start"]):
        folder = receipt.parent
        tag = folder.name
        config = read(receipt)
        end = read(folder/"exit.json")
        runtime = read(folder/"runtime.json")
        assert config["registration"] == sha(REG)
        assert runtime["clock"] == dict(physics=.0005, servo=.001, policy=.05, settle=1.)
        assert runtime["full_config_equal"] and runtime["source_USD_equal"] and not runtime["iq_valid"]
        if end["ok"]:
            checked(tag)
            done = read(folder/"done.json")
        else:
            assert tag=="pair"
            done = {}
        series = {}
        for i,c in enumerate(config["cases"]):
            name = c["name"]
            slot=folder/f"slot{i:02d}"
            series[name]=source_files(slot)
            # Test labels are never recomputed here. Read structural metadata only.
            with (slot/"control.jsonl").open() as f:
                ks = []
                for line in f:
                    last = json.loads(line)
                    ks.append(last["k"])
            n = len(ks)
            assert ks == list(range(n))
            count = 0
            for p in sorted(slot.glob("*.npz")):
                assert int(p.stem) == count
                with np.load(p,allow_pickle=False) as arr:
                    size = len(arr["wire"])
                    assert arr["raw"].shape == (size,100,43)
                    assert arr["tiles"].shape[:3] == (size,100,4)
                    assert arr["rx"].shape == (size,22)
                    assert arr["extra"].shape == (size,100,12)
                    count += size
            assert count==n and n<=20*c["timeout"]
            if end["ok"]:
                assert last["done"] and done[name] == dict(k=n-1,reason=last["done"])
            else:
                assert (name=="S4_B1")== (not bool(last["done"]))
            slots.append(dict(batch=tag,slot=i,name=name,method=c["method"],split=c["split"],offset_m=c["offset"],
                grade=config["grade"],limit_s=c["timeout"],ticks=n,physics=n*100,seconds=n*.05,
                last_writer=last["src"],terminal=last["done"] or "INTERRUPTED_NOT_SCORED",
                batch_ok=end["ok"],data=str(slot.relative_to(ROOT))))
        runs[tag]=dict(launch=sha(receipt),exit=sha(folder/"exit.json"),start=config["start"],end=end["at"],
            elapsed=end["elapsed"],ok=end["ok"],code=end["code"],args=config["args"],purpose=config["purpose"],
            files={p.name:sha(p) for p in folder.iterdir() if p.is_file()},series=series)
    return runs,slots


def records(batch,cars,summary,segments,events,risks,stops,contact,tracks,phases):
    for name,(c,o,d) in cars.items():
        key=dict(batch=batch,name=name)
        out=assess(c,o,d)
        x=d["raw"]
        p=x[:,:3].astype(float)@AXIS
        t=(np.arange(len(x))+1)*.0005
        route=(p-o[0]["p"][0])
        short=out["summary"]
        short.update(batch=batch,offset_mm=c["offset"]*1000,
               extra_path_m=short["path_m"]-route[-1],rear_entry=None,
               hu_s=next((e["t"] for e in out["events"] if e["event"]=="hu_takeover"),None),
               qualified=bool(short["case_status"]=="PASS" and short["C"]),
               after_stop_recovery="N/A" if out["stops"] else "original_route")
        if out["stops"]:
            entry=out["stops"][0]["entry"]
            if entry is not None:
                h=index(x[:,5:7].max(1)>=entry)
                short["rear_entry"]=t[h] if h is not None else None
        summary.append(short)
        segments.extend({**key, **v} for v in out["parts"])
        events.extend({**key, **v} for v in out["events"])
        risks.extend({**key, **v} for v in out["marks"])
        contact.append(dict(**key,**out["contact"]))
        stops[batch+"/"+name]=out["stops"]
        for phase in ("M3","supplement","stage","change","trial","return","final"):
            seq=[q for q in o if q["phase"]==phase]
            phases.append(dict(**key,phase=phase,executed=bool(seq),count=len(seq),
                result=("EXECUTED" if seq else "BLOCKED" if phase=="change" and short["done"]=="no_qualified_path"
                        else "NOT_RUN")))
        for k,q in enumerate(o):
            h=k*100+99
            wi=d["wire"][k]
            assert np.allclose(wi*300/np.pi,np.round(wi*300/np.pi),atol=1e-6)
            packet=np.rint(wi*300/np.pi).astype(int)
            row=dict(**key,k=k,t_send=.05*k,t_end=.05*(k+1),task=q["task"],phase=q["phase"],
                     issued=q["issued"],src=q["src"],pre_s=q["p"][0],pre_l=q["p"][1],pre_heading=q["p"][2],
                     original=q["original"],ref=q["ref"],nav=q["nav"],b1=q["b1"],hu=q["hu_p"],
                     Y=q.get("proposed"),M3=q.get("m3"),cap=q.get("adaptation"),
                     M1=packet[0],M2=packet[1],M3_wire=packet[3],M4=packet[2],
                     s=p[h],l=x[h,1],heading=x[h,10],front_mm=1000*(.30-float(x[h,3:5].max())),
                     rear_mm=1000*(.30-float(x[h,5:7].max())),progress=(p[h]-q["p"][0])/.05)
            for j,code in enumerate(("FL","FR","RL","RR")):
                row[code+"_s"]=x[h,3+j]
                row[code+"_l"]=d["extra"][h,1+j]
            tracks.append(row)


def compare_learn(dest):
    result=[]
    for group in ("validation","test"):
        with (FIT/(group+".csv")).open() as f:
            rows=list(csv.DictReader(f))
        for head in ("onset","violation"):
            def alerts(kind):
                return {a["name"]:a for a in rows if a["kind"]==kind and a["head"]==head}
            mlp=alerts("MLP")
            for kind in ("GRU","GRU_no_ref"):
                history=alerts(kind)
                assert len(history)==len(mlp)==30
                for name,m in mlp.items():
                    g=history[name]
                    assert g["positive"]==m["positive"]
                    def outcome(r):
                        if r["positive"]=="True":
                            return r["hit"]=="True"
                        return r["false_k"]=="NA"
                    result.append(dict(group=group,head=head,kind=kind,name=name,positive=m["positive"],
                       mlp_right=outcome(m),history_right=outcome(g),gain=int(outcome(g))-int(outcome(m))))
    write_table(dest/"paired_learning.csv",result)


def publish(tag):
    # Second pass in a new directory; never replace any receipt from the first pass.
    dest=ROOT/"export_audit" if (PACK/"manifest.json").exists() else PACK
    if (dest/"manifest.json").exists():
        dest=ROOT/("audit_"+stamp().replace(":","-"))
    dest.mkdir(exist_ok=True,parents=True)
    seal=read(ROOT/"frozen.json")
    assert read(FIT/"test_access.json")["seal"]==sha(ROOT/"frozen.json")
    launch=read(ROOT/tag/"launch.json")
    assert launch["settings"]["seal"]==sha(ROOT/"frozen.json")
    changed={}
    for path,h in seal["code"].items():
        assert launch["sources"][path]==h and sha(ROOT/"sources"/h)==h
        current=sha(REPO/path)
        if current!=h:
            # Only the offline receipt/normal completion path changed after this release.
            assert path in {"scripts/user/"+mod+"_cobra_4hfast_r1.py" for mod in ("export","freeze","recover")}
            changed[path]=dict(launch=h,analysis=current)
    runs,slots=raw_index()
    a=development()
    b=dict(branch_rows(tag))
    assert len(b)==14 and all(abs(c["offset"]-.01130)<1e-9 for c,_,_ in b.values())
    summary,segments,events,risks,contact,tracks,phases=[],[],[],[],[],[],[]
    stops={}
    for name,cars in (("development",a),(tag,b)):
        records(name,cars,summary,segments,events,risks,stops,contact,tracks,phases)
    shadow(tag,b,dest)
    compare_learn(dest)
    for filename,rows in (("metrics",summary),("segments",segments),("contact",contact),("tracks",tracks),
                          ("phase_status",phases),("slots",slots)):
        write_table(dest/f"{filename}.csv",rows)
    for filename,details in (("events",events),("risk_records",risks)):
        with (dest/f"{filename}.jsonl").open("x") as f:
            for item in details:
                print(json.dumps(item,allow_nan=False,ensure_ascii=False,default=lambda x:x.item()),file=f)
    store(dest/"stops.json",stops)
    for file in (REG, ROOT/"frozen.json",ROOT/"turning.csv",ROOT/"turn_qualification.json",
                 *(ROOT/"decision").glob("*.csv"),*FIT.glob("*.csv"),*FIT.glob("*.json")):
        if (dest/file.name).exists():
            assert sha(file)==sha(dest/file.name)
        else:
            shutil.copyfile(file,dest/file.name)
    commands=[" ".join([runs[t]["args"][0],shlex.join(runs[t]["args"][1:])]) for t in runs]
    store(dest/"manifest.json",dict(id=ID,root=str(ROOT),as_of=stamp(),runs=runs,registration=sha(REG),
        seal=sha(ROOT/"frozen.json"),models=seal["models"],weights={k:h for k,h in seal["learning"].items()
          if k.endswith(".pt")},original_development="4HFAST dev2 slots 2,3 verified against R0 manifest",
        python=read(ROOT/tag/"launch.json")["python"],simulation_commands=commands,space=disk()))
    store(dest/"run_validation.json",dict(starts=len(runs),successful_batches=sum(m["ok"] for m in runs.values()),
          scored_demo=len(b),scored_development=len(a),complete_slots=sum(bool(q["terminal"]!="INTERRUPTED_NOT_SCORED")
          for q in slots),lost=[q["name"] for q in slots if q["terminal"]=="INTERRUPTED_NOT_SCORED"],
          controls=sum(q["ticks"] for q in slots),formal_contact_pass=sum(q["C"] for q in summary if q["batch"]==tag),
          actual_explorations=sum(q["attempts"] for q in summary),blind=0,geometric_turn=seal["qualification"]))
    if dest!=PACK:
        files=[p for p in dest.iterdir() if p.name not in ("run_validation.json","manifest.json")]
        assert all(sha(p)==sha(PACK/p.name) for p in files)
        assert read(dest/"manifest.json")["runs"]==read(PACK/"manifest.json")["runs"]
        if (PACK/"run_validation.json").exists():
            assert sha(PACK/"run_validation.json")==sha(dest/"run_validation.json")
        else:
            shutil.copyfile(dest/"run_validation.json",PACK/"run_validation.json")
        receipt=(dest if (PACK/"export_receipt.json").exists() else PACK)/"export_receipt.json"
        store(receipt,dict(verified=[p.name for p in files],changed=changed,
              directory=str(dest),updated_exporter=sha(Path(__file__)),
              cause="FileExistsError on reserved fit/validation.json; no changes to simulation or scores"))
    print(dest, read(dest/"run_validation.json"))
