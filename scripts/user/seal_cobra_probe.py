"""One-way arm selection and sealed replay. Does not import a trainer."""
from pathlib import Path
import sys
import pandas as pd
from run_cobra_probe_study import ROOT, ID, V2, ROBUST, USD, F0, MODULE, SCRIPTS, now, digest, read, write, stages, path
from round_cobra_probe import model, plan, runset, groups, chunks, read_stages, ROADS
from rank_cobra_probe import rank, pair_rows, timer_rank


def checks(arms):
    paths={F0,ROBUST,USD,ROOT/"preregistration.json"}
    paths.update((ROOT/"instructions.md",ROOT/"scope5.json",ROOT/"previous.json",
                  path("data5")/"demonstrations.csv",path("data5")/"recipe.json",
                  path("data5")/"auxiliary.csv",path("data5")/"paths.csv"))
    for s in stages():
        if s.startswith(("data","fit")):
            paths.add(path(s)/"hashes.json")
    for arm in arms.values():
        if arm.get("model"):
            p=Path(arm["model"])
            paths.update((p,p.parent/"recipe.json",p.parent/"training.csv"))
            if p!=F0:
                paths.add(p.with_name(p.stem+"_labels.csv"))
    paths.update(MODULE.glob("*.py"))
    paths.update(MODULE.glob("*.json"))
    paths.update(SCRIPTS.glob("*cobra_triad.py"))
    paths.update(SCRIPTS.glob("*cobra_probe*.py"))
    return {str(p):digest(p) for p in sorted(paths)}


def serial(arms):
    return {name:{k:str(v) if isinstance(v,Path) else v for k,v in arm.items()} for name,arm in arms.items()}


def commit(pathname,batches,**info):
    dst=ROOT/pathname
    assert not dst.exists() and not read(ROOT/"state.json")["active"] and not read(ROOT/"cpu.json")["active"]
    plans={s:read(ROOT/f"plan_{s}.json") for s in batches}
    data=dict(id=ID,time=now(),batches=batches,plans=plans,**info)
    write(dst,data)
    write(dst.with_suffix(".sha256"),digest(dst))
    print(pathname,digest(dst))


def candidates(entries,ablation,anchor_source):
    # entries: deployment label -> (fitting stage, base checkpoint name).
    assert 1<=len(entries)<=3
    arms={}
    seen={}
    for key,(stage,modelname) in entries.items():
        for seed in (42,43,44):
            name=modelname if seed==42 else modelname+str(seed)
            tag=key if seed==42 else key+str(seed)
            src=stage if seed==42 else stage+"seeds"
            arms[tag]=model(src,name)
            cfg=read(path(src)/"recipe.json")["models"][name]
            assert cfg["seed"]==seed
            seen[tag]=digest(path(src)/(name+"_labels.csv"))
            assert seen[key]==seen[tag]
    for name,(stage,label) in ablation.items():
        arms[name]=model(stage,label)
    fixed=timer_rank(read_stages("clockdev"))
    fixed.to_csv(ROOT/"clock_selection.csv",index=False)
    N=int(fixed.iloc[0].N)
    arms.update(F0={"model":F0},Rule=dict(mode="Rule"),Fixed=dict(mode="Rule",fixed=N))
    vg=groups("Vnew")
    primary=[*entries,"F0","Rule","Fixed"]
    rows=runset(vg,{name:arms[name] for name in primary})
    plan("validation",rows)
    anchors=read_stages(*anchor_source)
    anchors=anchors[anchors.group.isin(["A","Am","Ap","Ad"])].copy()
    anchors["method"]=anchors.method.replace({"R5M1":"M1","R5M2":"M2"})
    a0={}
    for name in entries:
        records=anchors[anchors.method==name]
        assert len(records)==16 and set(records.road)==set(ROADS)
        assert records.weight.eq(digest(Path(arms[name]["model"]))).all()
        assert not (records.teacher.any() or records.task.any())
        a0[name]=int(records.own.sum())
    commit("candidates.json",["validation"],arms=serial(arms),hashes=checks(arms),
           anchor=a0,order=list(entries),ablations=list(ablation),timer=N,labels=seen)


def freeze():
    src=ROOT/"candidates.json"
    assert digest(src)==read_text(src.with_suffix(".sha256"))
    cfg=read(src)
    for p,h in cfg["hashes"].items():
        assert digest(Path(p))==h
    df=read_stages("validation")
    assert not df.task.any() and not df.teacher.any()
    arms=cfg["arms"]
    order=cfg["order"]
    for name in order:
        assert set(df[df.method==name].weight)=={digest(Path(arms[name]["model"]))}
    ranked=rank(df,order,groups("Vnew"),cfg["anchor"])
    ranked.to_csv(ROOT/"ranking.csv",index=False)
    winner=ranked.iloc[0].method
    print(ranked.to_string(index=False))
    policy=arms[winner]
    task={winner+"Task":dict(policy,task=True)}
    systems={"B1":dict(mode="B1"),"Direct":dict(mode="HU"),"Probe":dict(mode="Probe")}
    main={name:arms[name] for name in [winner,"F0","Rule","Fixed"]}
    seeds={winner+str(k):arms[winner+str(k)] for k in (43,44)}
    peers={n:arms[n] for n in order if n!=winner}
    variants={k:arms[k] for k in cfg["ablations"]}
    variants["NoProbe"]=dict(policy,mode="NoProbe")
    primary={winner:policy}
    reload_groups=["A"]+groups("Vnew")
    plan("reload",runset(reload_groups,primary|task))
    batches=["reload"]
    hg=groups("Hnew")
    dg=groups("Hdelay",True)
    supplemental=[]
    for group in hg:
        extra={.0075:"S07",.0135:"P"}.get(abs(float(group[5:]))/10000)
        if extra:
            supplemental+=runset([group],primary|{"B1":systems["B1"]},[extra])
    assert len(supplemental)==8
    # Group potentially 75 s reference pairs in the same instance. This
    # limits padding without changing a single arm, duration, or denominator.
    vg=groups("Vnew")
    key=["S09","L"]
    delay=["D",*key]
    guard=["D","S05"]
    core={k:main[k] for k in (winner,"F0")}
    compare={k:main[k] for k in ("Fixed","Rule")}
    baseline={k:systems[k] for k in ("B1","Probe")}
    direct={"Direct":systems["Direct"]}
    batches+=chunks("mainheld",runset(hg,core)+runset(hg,compare,guard)+runset(dg,core,delay))
    batches+=chunks("latency",runset(hg+dg,baseline|compare,key)+runset(vg,baseline,key))
    batches+=chunks("systems",runset(hg,direct|task)+runset(hg,baseline,guard)+
                    runset(vg,{"B1":systems["B1"]},guard)+runset(vg,direct,key)+runset(dg,compare,["D"]))
    batches+=chunks("models",runset(hg,peers|seeds))
    batches+=chunks("ablate",runset(hg,variants))
    batches+=chunks("extra",runset(dg,peers|seeds|task|direct,delay)+runset(dg,baseline,["D"])+supplemental)
    batches+=chunks("known",runset(["V","H1","H2","Om","Op"],primary|task|{"B1":systems["B1"]}))
    all_arms=arms|variants|systems|task
    expected=runset(hg,main|systems|task|seeds|peers|variants)
    expected+=runset(dg,main|systems|task|seeds|peers,delay)+supplemental
    expected+=runset(vg,systems,key)+runset(vg,{"B1":systems["B1"]},guard)
    expected+=runset(["V","H1","H2","Om","Op"],primary|task|{"B1":systems["B1"]})
    entries=[row for s in batches[1:] for row in read(ROOT/f"plan_{s}.json")]
    ordered=lambda a: (a["group"],a["road"],a["method"])
    assert sorted(entries,key=ordered)==sorted([r.row() for r in expected],key=ordered)
    commit("freeze.json",batches,winner=winner,arms=serial(all_arms),hashes=checks(all_arms),
           model_sha=digest(Path(policy["model"])),candidates=digest(src),rank=digest(ROOT/"ranking.csv"))


def read_text(p):
    return p.read_text().strip()


def verify_reload():
    import numpy as np
    from evidence_cobra_probe import log, first
    cfg=read(ROOT/"freeze.json")
    winner=cfg["winner"]
    data=read_stages("reload")
    valid=read_stages("validation")
    checks=[]
    replay=read(path("audit_reload")/"done.json")
    original=read(path("audit_validation")/"done.json")
    for receipt in (replay,original):
        assert receipt["calls"]>0 and receipt["logit_max"]<1e-8 and receipt["packet_max"]<=1e-8
    for row in data[data.method==winner].itertuples():
        assert not row.task and not row.teacher and row.weight==cfg["model_sha"]
        if row.group=="A":
            continue
        prev=valid[valid.id==row.id].iloc[0]
        d,e=[log(s,row.id) for s in ("validation","reload")]
        n=min(len(d),len(e))
        def changed(cols):
            a,b=[x[cols].iloc[:n].fillna(-999.).values for x in (d,e)]
            return first(np.any(a!=b,axis=1))
        names=[c for c in d if c.endswith(("_encoder_rad_s","_feedback_valid","_fresh","_age_s"))]
        input_delta=changed(names+["imu_ax","imu_yaw"])
        action=changed(["decision","active"])
        nav=changed(["nav"])
        sent=changed(["M1","M2","M3","M4"])
        if action is not None:
            assert input_delta is not None and input_delta<=action or sent is not None and sent<action
        if sent is not None:
            assert nav is not None and nav<=sent or action is not None and action<sent
        checks.append(dict(id=row.id,wire=prev.wire_hash==row.wire_hash,
                           trajectory=prev.trajectory==row.trajectory,own=prev.own==row.own,
                           input_delta=input_delta,action=action,nav=nav,sent=sent))
    assert len(checks)==16
    assert set(data[data.task].method)=={winner+"Task"}
    write(ROOT/"verified_reload.json",dict(freeze=digest(ROOT/"freeze.json"),checks=checks,
           replay=replay,original=original,identical_physical_result=all(c["wire"] and c["own"] for c in checks),
           created=now()))
    print(sum(c["trajectory"] for c in checks),len(checks))


if __name__=="__main__":
    {"freeze":freeze,"verify":verify_reload}[sys.argv[1]]()
