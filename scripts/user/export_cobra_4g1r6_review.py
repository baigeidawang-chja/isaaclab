"""R6 post-selection adapter: R3's compact summary contains estimates inside x, not separately."""
import json
import numpy as np
import subprocess
from cobra_r6_config import *
bind()
import report_cobra_r6 as report
from audit_cobra_r4 import compact


def include_est(folder,r):
    v,q=original(folder,r)
    est=compact(folder,r,["est"])["est"]
    np.testing.assert_array_equal(q["x"][:,42:],est)
    q["est"]=est
    return v,q


original=report.summarize


def export():
    mount()
    assert not read(STATE)["closed"] and not read(STATE)["active"]
    pool=read(ROOT/"candidates.json")
    assert all(digest(REPO/p)==v for p,v in pool["code"].items())
    report.summarize=include_est
    report.export(PACK)
    bundle={"files":{},"registry":digest(REG),"git_status":subprocess.check_output(
        ["git","--no-optional-locks","status","-sb"],text=True)}
    for name in ("preregistration","supplement","roundA","candidates","winner","development","micro"):
        src=ROOT/(name+".json")
        bundle["files"][name]=digest(src)
        shutil.copyfile(src,PACK/src.name)
    bundle["export_adapter"]=digest(Path(__file__))
    bundle["note"]="R3 summarize omits separate est. Check x[:,42:] == est on every original vehicle array before using est. No new scoring."
    with (PACK/"export.json").open("x") as f:
        json.dump(bundle,f,indent=2)


if __name__=="__main__":
    export()
