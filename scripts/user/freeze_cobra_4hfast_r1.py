"""Only the development split, 0 mm physical contrasts and the dry screen can affect admission."""
from run_cobra_4hfast_r1 import ROOT, REG, REPO, read, sha, store, stamp, sources, identity, checked
from shadow_cobra_4hfast_r1 import branch_rows, shadow, FIT


def freeze():
    assert not (ROOT/"frozen.json").exists() and not (FIT/"test_access.json").exists()
    for tag in ("retreat", "pilot", "train", "val", "solid", "flat"):
        checked(tag)
    from recover_cobra_4hfast_r1 import development
    cars = development()
    assert len(cars) == 9 and all(case["offset"] == 0 for case, _, _ in cars.values())
    dest = ROOT/"decision"
    dest.mkdir()
    table, cases = shadow("development", cars, dest)
    rows = {c["name"]: c for c in cases}
    val = read(FIT/"validation.json")
    adm = {}
    for kind in {v["kind"] for v in val}:
        timely = next(a["valid_common_hit"] for a in table if a["name"] == "S4_B1"
                      and a["head"] == "violation" and a["kind"] == kind)
        f = next(v for v in val if v["kind"] == kind and v["head"] == "violation")
        adm[kind] = dict(timely_S4=timely, fp=f["negative_FP"], missed=f["missed"])
    reduced = bool(rows["S3_R1"]["first_stop"] is not None and rows["S3_limited"]["first_stop"] is None
                   and rows["S3_limited"]["original_goal"])
    if reduced and rows["S4_limited"]["handled"] and any(a["timely_S4"] for a in adm.values()):
        raise RuntimeError("An eligible adaptation requires assist pairs before freeze")
    q = ROOT/"turn_qualification.json"
    audit = read(q)
    for p, h in audit["evidence"].items():
        assert sha(ROOT/p) == h
    qualified = all(audit["passed"].values()) and audit["measured_path_fit"] and audit["full_return_verified"]
    assert identity() == read(REG)["models"]
    seal = dict(at=stamp(), registration=sha(REG), models=identity(), learning={p.name:sha(p) for p in FIT.iterdir()},
                predictors="shadow only; no new brake or release authority", validation=val, development=adm,
                reduced_false_stop=reduced, qualification=audit["status"],
                decision={p.name:sha(p) for p in dest.iterdir()}, methods=["B1","R1","noSide"],
                settings=dict(dry_qualified=qualified, qualification=sha(q), readiness="envelope", correction=1),
                code={str(p.relative_to(REPO)):sha(p) for p in sources()},
                contact=dict(threshold_N=.01, min_fraction=.95, max_gap_ms=2, both_axles=1, residual=1e-4),
                parking=dict(speed=.01, yaw=.05, confirm_s=.5, hold_s=2, excursion_m=.02),
                periods=dict(physics=.0005, servo=.001, control=.05), public_demo_um=11300)
    store(ROOT/"frozen.json",seal)
    print(sha(ROOT/"frozen.json"), adm, reduced, seal["settings"])
