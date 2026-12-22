"""Dry admission from signed wheel tests. No extrapolation of peak yaw to achievable steady authority."""
import numpy as np
from analyze_cobra_4hfast_r1 import data,dry_result
from run_cobra_4hfast_r1 import ROOT,sha,store,DRY
from export_cobra_4hfast import write_table


def qualify():
    rows=[]
    evidence={}
    for tag in ("pilot","flat","solid"):
        for i,(c,o,d,config) in enumerate(data(tag)):
            if c["method"] not in DRY:
                break
            m=dry_result(o,d,config["grade"])
            for f in list((ROOT/tag/f"slot{i:02d}").glob("*"))+[ROOT/tag/"launch.json",ROOT/tag/"runtime.json"]:
                evidence[str(f.relative_to(ROOT))]=sha(f)
            direction=1 if c["method"].endswith("L") else -1
            # Even a single diagonal in <2.35 m must reach atan(.32/2.35).
            # This is a path feasibility screen, never a qualifying manoeuvre itself.
            rows.append(dict(tag=tag,method=c["method"],**m,heading_screen=bool(
                direction*m["angle"]>=np.rad2deg(np.arctan2(.32,2.35)))))
    assert len(rows)==12
    if any(r["heading_screen"] for r in rows):
        raise RuntimeError("measure a full two-sided manoeuvre before certification")
    write_table(ROOT/"turning.csv",rows)
    store(ROOT/"turn_qualification.json",dict(grade=8,evidence=evidence,tests=rows,
         passed={side:bool(any(r["heading_screen"] for r in rows if r["tag"]=="pilot" and
                 r["method"].endswith(side[0].upper()))) for side in ("left","right")},
         measured_path_fit=False,full_return_verified=False,status="BLOCKED",
         reason="arc and counterrotation below geometric screen on both grades",
         planning=dict(dy=.32,longitudinal_limit=2.35,minimum_angle_deg=np.rad2deg(np.arctan2(.32,2.35)),
           old_budget_s=45,reverse_s=2.52/.05,latest_forward_s=(2*2.1+.60+.40)/.095)))


if __name__=="__main__":
    qualify()
