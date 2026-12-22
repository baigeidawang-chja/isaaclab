"""Development-only admission decision and one-way freeze for R2B."""
from common import *
from scoring import scores, write_table, slots
from pairing import contrasts, tabulate, groups


def eligible(rows):
    gain=any(a["eligible_gain"] for a in rows if a["scene"] in ("S3","SR"))
    unsafe=any(a[key] for a in rows for key in ("short_loss","boundary_loss","rear_loss",
              "exit_loss","protection_loss"))
    unsafe|=any(a["road_loss"] for a in rows if a["scene"]=="S1")
    return bool(gain and not unsafe and tabulate(rows)["net"]>0 and all(a["admissible_prefix"] for a in rows))


def admit(rows,devsets):
    val=[a for a in rows if a["group"]=="val" and a["arm"]=="YL"]
    dev=[a for a in rows if a["group"] in devsets and a["arm"]=="YL"]
    faults=[]
    if not any(a["baseline_false"] and a["scene"] in ("S3","SR") for a in rows if a["group"]=="val"):
        faults.append("no_validation_unilateral_false_stop")
    if not any(a["eligible_gain"] for a in dev):
        faults.append("no_reproduced_timely_training_rescue")
    if not eligible(val):
        faults.append("no_validated_net_rescue_or_safety_loss")
    expected={f"val{i}_{s}_{t}" for i in range(3) for s in ROADS for t in "NELF"}
    if {v["key"] for v in val}!=expected:
        faults.append("no_full_selector_validation")
    return faults


def freeze():
    from learning import FIT,KINDS
    assert not (ROOT/"freeze.json").exists() and not list(slots(["test"]))
    cases=scores()
    assert all(c["split"]!="test" and c["clock"]!="T" for c in cases.values())
    assert all(c["name"] in cases for p,i,c in slots())
    methods=groups(cases)
    assert all(set(["B1","Y0","YP"])<=set(methods[f"val{i}_{s}_{t}"])
               for i in range(3) for s in ROADS for t in "NELF")
    rows=list(contrasts(cases))
    write_table(ROOT/"development_contrasts.csv",rows)
    write_table(ROOT/"development_cases.csv",list(cases.values()))
    summary={g+"_"+m:tabulate(a for a in rows if a["arm"]==m and a["group"]==g)
             for g in ("train","reserve","val") for m in ("YP","YC","YP2","YL")}
    selector=read(ROOT/"selector.json") if (ROOT/"selector.json").exists() else None
    faults=admit(rows,("train","reserve"))
    if (ROOT/"validation_selector.json").exists():
        selector=read(ROOT/"validation_selector.json")
    else:
        faults.append("abstain_on_validation")
    if selector is not None and selector["clean_rescues"]==0:
        faults.append("all_development_rescues_severe")
    allowed=not faults and selector is not None
    factor=selector["factor"] if allowed else .8
    test={}
    arms=["B1","Y0","YP"]+(["YL"] if allowed else [])
    # Each clock is fully independent. Two clocks per short batch fit
    # the measured 118-slot pilot, leaving T in a separate transfer batch.
    for block in ("NE","LF","T"):
        test["held"+block]=[dict(spec("test",i,s,t,m),factor=factor)
            for t in block for i in range(3) for s in ROADS for m in arms]
    store(ROOT/"test_plan.json",test)
    fit=read(FIT/"normalization.json")
    assert all(sha(FIT/f"{k}.pt")==fit["weights"][k] for k in KINDS)
    code=sources()
    for rel,h in code.items():
        dest=ROOT/"sources"/h
        if not dest.exists():
            shutil.copyfile(REPO/rel,dest)
        assert sha(dest)==h
    store(ROOT/"freeze.json",dict(at=stamp(),registered=sha(REG),models=identity(),code=code,
            test_plan=sha(ROOT/"test_plan.json"),fit=fit,summary=summary,physical_YL=allowed,
            selector=selector,reasons=faults,test_arms=arms,settings=SETTINGS,
            counts={k:len(v) for k,v in test.items()},bytes=disk(),
            hashes={str(q.relative_to(ROOT)):sha(q) for q in [REG,ROOT/"development_cases.csv",
              ROOT/"development_contrasts.csv",ROOT/"selector.json",ROOT/"selector_single.json",
              ROOT/"validation_selector.json",*FIT.glob("*"),*(ROOT/"reviews").glob("*.json")] if q.is_file()}))
    print(arms,faults,summary["val_YP"])


def execute(stage):
    if stage=="freeze":
        return freeze()
    from report import deliver
    return deliver()
