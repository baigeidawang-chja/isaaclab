"""Seal the commissioned settings and controller files before opening the public demo."""
import argparse
from run_cobra_4hfast import ROOT, CF, REPO, SCRIPT, REG, REVISIONS, identity, read, sha, store, current, stamp
from analyze_cobra_4hfast import checked, analyze_slot


def seal(last):
    assert not current() and not any(read(f)["demo"] for f in ROOT.glob("*/launch.json"))
    outcomes={}
    for name in ("dry1","dev1","dev2"):
        f,cfg=checked(name)
        dry=[analyze_slot(f,i,c)[0]["summary"] for i,c in enumerate(cfg["cases"]) if c["method"] in ("left","right")]
        assert len(dry)==2
        outcomes[name]=dry
    # Do not release manoeuvre control based on just a planned path or a single direction.
    if all(q["status"]=="PASS" for q in outcomes["dev2"]):
        raise RuntimeError("Dry qualification requires explicit transfer of measured footprint")
    f,cfg=checked(last)
    rev=cfg["launcher"][cfg["launcher"].index("--revision")+1]
    asserts=dict(REVISIONS[int(rev)],return_s=2.85,dry_qualified=False)
    assert not cfg["demo"] and cfg["settings"]==asserts
    controller={k:h for k,h in cfg["sources"].items() if k.startswith("source/") or k.endswith(
        ("sim_cobra_4hfast.py","run_cobra_4hfast.py"))}
    assert all(sha(REPO/k)==h for k,h in controller.items())
    store(ROOT/"freeze.json",dict(at=stamp(),revision=int(rev),settings=asserts,pilot=outcomes,
        last=last,control=controller,models=identity(),registration=sha(REG),offset=.01130,
        paths="dry gates failed: neither side released",goal=[2.3]*4+[5.60]*2,
        matrix=["S1..S6 B1 / H","S5..S6 no_side after entire main"],blind=False))
    print(sha(ROOT/"freeze.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    seal(parser.parse_args().source)
