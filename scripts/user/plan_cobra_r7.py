"""Frozen R7 decision gates. Never substitute a development score for selection."""
from cobra_r7_config import *
bind()
from metrics_cobra_r6 import paired, metrics, floors


def stage_path(tag):
    s=read(STATE)
    names=[k for k,v in s["results"].items() if v["ok"] and k.split("_retry")[0]==tag]
    if len(names)!=1:
        raise ValueError("Expected one successful stage: "+tag)
    p=ROOT/names[0]
    assert digest(p/"exit.json")==s["results"][p.name]["receipt"]
    return p


def result(tag, filename="vehicles.json"):
    p=stage_path(tag)
    assert digest(p/filename)==read(p/"exit.json")["hashes"][filename]
    return read(p/filename)


def checkpoint(tag):
    if tag=="Y":
        return BASELINE, SHA
    p=stage_path(tag)
    rec=result(tag,"done.json")
    assert rec["arm"]==tag[0] and rec["batch"]==int(tag[1:]) and rec["optimizer_steps"]>0
    assert digest(p/"policy.pt")==rec["sha"]!=SHA and digest(p/"restart.pt")==rec["restore_sha"]
    return str((p/"policy.pt").relative_to(ROOT)),rec["sha"]


def comparison(tag):
    y=result("DY")
    rows=result("D"+tag)
    a,b=[paired(y,rows,c) for c in ("nominal","joint")]
    assert a["joint"]["n"]==8 and b["joint"]["n"]==4
    attempt=a["joint"]["net"]>0
    if a["joint"]["base"]==8:
        attempt=a["joint"]["trial"]==8 and (b["joint"]["net"]>0 or
                 any(a[r+"_active"]["net"]>0 for r in ("S05","S07")))
    failures=[k for k in ("safe","S06_active","S05","S07","stop") if a[k]["net"]<0]
    if not attempt:
        failures.append("joint")
    if a["D"]["trial"]!=8 or a["D_false"]["trial"]:
        failures.append("dry")
    if a["restart"]["trial"]:
        failures.append("restart")
    for k in ("lost","restart"):
        if b[k]["gain"]:
            failures.append("comm_"+k)
    rank=[-a["joint"]["trial"],-a["shared_hold"]["net"],a["safe"]["drop"],a["S06_active"]["drop"],
          -a["stop"]["trial"],-b["joint"]["trial"],int(tag[0]=="C"),int(tag[1:]),tag[0]]
    return dict(tag=tag,eligible=not failures,rank=rank,reasons=failures,nominal=a,joint=b)


def stop_arm(arm):
    both=[comparison(arm+x)["nominal"] for x in ("02","04")]
    return (all(r["joint"]["net"]<=0 for r in both)
            and any(all(r[k]["net"]<=-2 for r in both) for k in ("safe","S06_active")))


def common():
    tags=[a+str(i).zfill(2) for i in (2,4) for a in "ABC"]
    return tags+[a+"08" for a in "ABC" if not stop_arm(a)]


def best(tags):
    options=[c for c in map(comparison,tags) if c["eligible"]]
    return min(options,key=lambda c:c["rank"])["tag"] if options else None


def stage_config(tag):
    assert panels()==read(REG)["panels"]
    kind="dev"
    batch=0
    group="D"
    parent=None
    if (ROOT/"nomination.json").exists():
        from run_cobra_r7 import hashes
        seal=read(ROOT/"nomination.json")
        assert seal["code"]==hashes() and seal["reg"]==digest(REG) and seal["model"]
        candidate=seal["model"]
        assert checkpoint(candidate)[1]==seal["sha"]
        order=["anchor","VY","V7","reload","H1Y","H17","H2Y","H27","H3Y","H37"]
        assert tag in order
        for pre in order[:order.index(tag)]:
            stage_path(pre)
        ref="Y" if tag.endswith("Y") else candidate
        if tag in ("anchor","reload"):
            kind=tag
            group="anchor"
        elif tag.startswith("V"):
            kind="validate"
            group="V"
        else:
            group=tag[:2]
            kind="held"
            assert read(ROOT/"reloaded.json")["ok"]
        if kind in ("reload","held"):
            assert read(ROOT/"selection.json")["pass"]
    else:
        assert (ROOT/"tests.json").exists() and read(ROOT/"tests.json")["ok"]
        stage_path("DY")
        if tag[0]=="D":
            ref=tag[1:]
            assert re.fullmatch("[ABC](02|04|08|10|12)",ref)
        else:
            assert re.fullmatch("[ABC](0[1-9]|1[012])",tag)
            arm=tag[0]
            batch=int(tag[1:])
            if batch>4:
                assert arm+"08" in common() or batch>8
            if batch>8:
                leader=best(common())
                assert leader and leader[0]==arm
                if batch>10:
                    assert comparison(arm+"10")["eligible"]
            ref="Y" if batch==1 else (leader if batch==9 else f"{arm}{batch-1:02d}")
            group=f"T{batch:02d}"
            kind="ppo"
            if ref!="Y":
                parent=stage_path(ref)/"restart.pt"
    model,sha=checkpoint(ref)
    cfg=dict(script="sim_cobra_r7",tag=tag,arm=tag[0] if kind=="ppo" else ref[0] if ref!="Y" else "A",
             kind=kind,model=model,sha=sha,grid=10,full=kind not in ("dev","ppo"),
             cases=panels()[group],seed=SPLIT_SEED,batch=batch,group=group)
    if parent:
        cfg.update(restore=str(parent.relative_to(ROOT)),restore_sha=digest(parent))
    return cfg
