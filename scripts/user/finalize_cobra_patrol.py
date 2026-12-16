"""Copy only review-sized products and verify physical provenance and Git visibility."""
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys

from run_cobra_patrol import MODULE, REPO, sha, snapshot


def save(path, obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))


def main(root):
    dest=REPO/"agent/results/cobra_flex"/root.name
    dest.mkdir(parents=True,exist_ok=True)
    analysis=root/"analysis"
    audits = ("actuator.py","baseline.json","review_servo.py","ground_stop_criteria.json",
              "protocol.py","timed_feedback.py","five_body_asset.py","motion_demand.json","slope_strip.json")
    with (analysis/"conditions.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(set(row["id"] for row in rows))==18
    assert all(row["logs_complete"]=="True" for row in rows)
    assert all((root/"analysis"/f"{m}_seal.json").exists() for m in ("dry","oil"))
    for m in ("dry","oil"):
        raw=root/(m+"_v2")
        hashes=json.loads((analysis/f"{m}_seal.json").read_text())
        assert all(sha(raw/f)==v for f,v in hashes.items())
    launches=[]
    for path in sorted(root.glob("*/launch.json")):
        launch=json.loads(path.read_text())
        result=json.loads((path.parent/"exit.json").read_text())
        final=path.parent.name.endswith("_v2") or path.parent.name in ("train","play")
        if final:
            for file in (*audits,"patrol.py","patrol.json","patrol_env.py"):
                assert sha(MODULE/file)==launch["hashes"][file], (file,path)
            assert result["code"]==0
        launches.append(dict(name=path.parent.name,included=final,command=launch["command"],
                             start=launch["start"],end=result["end"],exit_status=result["code"]))
    launches.sort(key=lambda x:x["start"])
    assert len([p for p in launches if p["name"]=="train"])==1
    assert len([p for p in launches if p["included"]])==9
    save(root/"launches.json",launches)
    src=root/"final_source"
    if not src.exists():
        save(root/"final_hashes.json",snapshot(src))
    versions={name:importlib.metadata.version(name) for name in ("numpy","torch","skrl","isaaclab","pandas","gymnasium")}
    versions.update(python=sys.version,sim=(REPO/"_isaac_sim/VERSION").read_text().strip(),
                    repo=(REPO/"VERSION").read_text().strip())
    save(root/"versions.json",versions)
    checks={"head":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "versions":versions,"raw":str(root),"frozen":{p:sha(MODULE/p) for p in audits},
            "conditions":len(rows),"independent_blind_tests":0,"checkpoint_sha256":sha(root/"train/agent.pt"),
            "complete":sum(r["completed"]=="True" for r in rows),"launches":len(launches),
            "excluded_launches":[p["name"] for p in launches if not p["included"]],
            "historical_defaults_changed":False,"git_remote_updated":False}
    assert checks["checkpoint_sha256"]==json.loads((root/"play/summary.json").read_text())["checkpoint_sha256"]
    assert "OK" in (root/"tests.txt").read_text().splitlines()[-5:]
    for relative in ("tests.txt","audit.json","preregistration.json","launches.json","versions.json","final_hashes.json"):
        shutil.copy2(root/relative,dest/relative)
    for f in analysis.iterdir():
        if f.suffix in (".csv",".json"):
            shutil.copy2(f,dest/f.name)
    for stage in ("train","play"):
        shutil.copy2(root/stage/"summary.json",dest/(stage+"_summary.json"))
    for stage in ("dry_v2","oil_v2","train","play"):
        shutil.copy2(root/stage/"runtime.json",dest/(stage+"_runtime.json"))
    for suffix in ("png","pdf"):
        assert len(list((root/"figures").glob("*."+suffix)))==8
    shutil.copytree(root/"figures",dest/"figures",dirs_exist_ok=True)
    save(dest/"validation.json",checks)
    files=[p for p in dest.rglob("*") if p.is_file() and p.name!="archive_manifest.json"]
    manifest={str(p.relative_to(dest)):sha(p) for p in files}
    save(dest/"archive_manifest.json",manifest)
    candidates=subprocess.check_output(["git","ls-files","--cached","--others","--exclude-standard","--",
                                        str(dest.relative_to(REPO))],cwd=REPO,text=True).splitlines()
    needed={str(p.relative_to(REPO)) for p in dest.rglob("*") if p.is_file()}
    assert needed.issubset(candidates), needed.difference(candidates)
    ignored=subprocess.run(["git","check-ignore","--no-index","--stdin"],cwd=REPO,
                          input="\n".join(sorted(needed))+"\n",capture_output=True,text=True)
    assert ignored.returncode==1,ignored.stdout
    assert all(sha(dest/k)==v for k,v in manifest.items())
    save(root/"delivery.json",dict(checks,review_files=len(needed),local_trackable=True))
    print(checks,len(needed))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    main(p.parse_args().root)
