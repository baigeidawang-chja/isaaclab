"""Audit on-policy provenance and actual device data independently of model selection."""
from collections import Counter
from measure import *
from capacity import rates


def visits(folder):
    seen=Counter()
    audit=folder/"access.jsonl"
    if audit.exists():
        for line in audit.read_text().splitlines():
            r=json.loads(line)
            p=Path(r["path"])
            if not r["ok"]:
                assert p==Path("/nonexistent/oldHU.pt") and folder==ROOT
                seen["intentional_denial"]+=1
            elif p.name=="M3_42.pt":
                assert str(p) in read(REG)["assets"]
                seen["M3"]+=1
            elif p.suffix==".pth" and p.parent.name=="site-packages":
                seen["site"]+=1
            else:
                assert p.parent==ROOT/"weights"
                seen[p.stem]+=1
    return dict(seen)


def provenance():
    models={}
    batches={}
    updates=[]
    for meta in (ROOT/"weights").glob("*.json"):
        q=read(meta)
        assert sha(meta.with_suffix(".pt"))==q["sha"]
        models[meta.stem]=q
    for key,q in models.items():
        fit=q["stats"]
        if "episodes" not in fit:
            continue
        folder=ROOT/fit["tag"]
        cfg=read(folder/"launch.json")
        assert read(folder/"exit.json")["ok"] and cfg["stage"]=="train"
        assert fit["tag"] not in batches
        batches[fit["tag"]]=key
        assert cfg["weights"]=={q["parent"]:models[q["parent"]]["sha"]}
        slots=set()
        for e in fit["episodes"]:
            i=e["slot"]
            assert i not in slots
            slots.add(i)
            c=cfg["cases"][i]
            assert (c["group"],c["method"])==("train","C")
            assert c["name"]==e["name"]
            assert c.get("checkpoint",q["parent"])==q["parent"]
            assert round(c["offset"]*1e6) in read(REG)["split"]["train"]
            assert c["clock"]!="T"
        assert sum(e["n"] for e in fit["episodes"])==fit["decisions"]
        updates.extend(dict(batch=fit["tag"],version=key,**r) for r in fit["history"])
    return models,batches,updates


def audit(output=None):
    assets_now=assets()
    models,batches,updates=provenance()
    checks=[]
    totals=Counter()
    hours=0.
    for r in rates():
        tag=r["tag"]
        folder=ROOT/tag
        cfg=read(folder/"launch.json")
        e=read(folder/"exit.json")
        assert e["launch"]==sha(folder/"launch.json")
        assert cfg["models"]==assets_now and cfg["registration"]==sha(REG)
        opened=visits(folder)
        row=dict(batch=tag,success=e["ok"],stage=cfg["stage"],input_weights=json.dumps(cfg["weights"]),
                 admitted_by=batches.get(tag),opened=json.dumps(opened),raw_root=str(folder))
        checks.append(row)
        if not e["ok"]:
            assert tag not in batches
            continue
        assert e["done"]==sha(folder/"done.json")
        run=read(folder/"runtime.json")
        assert run["model"]=="A2" and run["knee"]==8 and run["servo"]=="LoadedServo"
        assert run["clock"]==dict(physics=.0005,servo=.001,policy=.05,settle=1.)
        assert run["iq_valid"] is False and np.allclose(run["explicit_limit"],.125)
        for name,h in cfg["weights"].items():
            assert h==models[name]["sha"] and opened.get(name,0)>0
        if cfg["weights"]:
            replay=read(folder/"replay.json")
            row.update(replay=len(replay),max_logp=max(v["lp_error"] for v in replay),
                       max_probability=max(v["p_error"] for v in replay))
        if r["stage"]=="train" and tag in batches:
            for name in ("active_steps","optimized_actor_samples","optimizer_steps","complete",
                         "altered_packets","training_slots","attempt_slots","second_brakes","severe_slots"):
                totals[name]+=r[name]
            hours+=r["wall_with_fit_s"]/3600.
        if cfg["stage"].endswith("test"):
            assert all(c["group"] in ("test","demo") for c in cfg["cases"])
            assert cfg["start"]>read(ROOT/"freeze.json")["when"]
    result=dict(at=stamp(),models=len(models),fits=len(batches),starts=len(checks),
                exits=sum(r["success"] for r in checks),**totals,train_hours=hours,root_access=visits(ROOT))
    if output:
        assert not any(not (p.parent/"exit.json").exists() for p in ROOT.glob("*/launch.json"))
        freeze=read(ROOT/"freeze.json")
        path=output
        path.mkdir(exist_ok=False)
        main=freeze["model"]
        lineage=[]
        while main:
            assert main not in lineage
            lineage.append(main)
            main=models[main]["parent"]
        result["ancestry"]=lineage[::-1]
        result["selected_updates"]=sum(models[k]["stats"].get("update_steps",0) for k in lineage)
        result["selected_samples"]=sum(models[k]["stats"].get("trial_decisions",models[k]["stats"].get("decisions",0)) for k in lineage)
        for name in ("freeze.json","split.json","qualification.json"):
            shutil.copyfile(ROOT/name,path/name)
        put(path/"audit.json",result)
        write_table(path/"access.csv",checks)
        write_table(path/"epochs.csv",updates)
        write_table(path/"weights.csv",[dict(model=k,time=q["time"],parent=q["parent"],sha=q["sha"],
                          argv=json.dumps(q["argv"]),batch=q["stats"].get("tag")) for k,q in models.items()])
    print(result)


if __name__=="__main__":
    audit(PACK/"evidence" if sys.argv[1:]==["--publish"] else None)
