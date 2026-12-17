"""Start a clean revision for the training-only link-frame reset defect."""
import sys
from pathlib import Path
import shutil
from run_cobra_night import prepare, read, digest, stage, write, update, now, remaining


def revise(old, root):
    assert root.parent == old.parent
    assert remaining(old) > 2700+2700
    prior=read(old/"state.json")
    prepare(root,old/"instructions.md")
    new=read(root/"state.json")
    reused=("history","start","check","risk","rules")
    record=dict(date=now(),prior=str(old),reused=reused,
        defect="USD parent placement used as base_link during partial resets. Offset along normal 37.25 mm.",
        example="train_HP_02/physics_02.npy[7800,25]: z=0.027921 vs initial 0.063532 m.",
        affected="All seven PPO optimizations after first local reset. Retain as quarantined diagnostics only.",
        fix="Use initial physical base_link pose and velocity before settling in every slot for reset. Audit post-reset traces.",
        order="Fresh HP42, H, S and playback per original gates, stress once affected models frozen. Original wall budget; optional branches only with time.",
        preserved="No changes to material, USD, feedback, clocks, seeds, gates, rewards or optimizer.")
    for name in reused:
        entry=prior["stages"][name].copy()
        path=stage(old,name)
        assert digest(path/"hashes.json")==entry["seal"]
        entry["dir"]=str(path)
        entry["reused"]=True
        new["stages"][name]=entry
    new["revision"]=record
    for name in ("revision01.json",):
        shutil.copyfile(old/name,root/name)
    write(root/"revision02.json",record)
    write(root/"revision02.sha256",digest(root/"revision02.json"))
    update(root,new)


if __name__=="__main__":
    revise(*[Path(s).resolve() for s in sys.argv[1:]])
