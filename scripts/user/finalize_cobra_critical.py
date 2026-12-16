"""Verify the 4E-0 evidence, archive small artifacts and leave all physics logs in place."""
import argparse
import ast
from pathlib import Path
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from run_cobra_critical import check, read, sha, SPEC, ORDER, REPO, SCRIPTS, MODULE, USD
from summarize_cobra_critical import raw_data, save
from cobra_flex.patrol import CASES, Comparator, command, navigation


def legacy_audit(root):
    """Verify the extracted default reference expression and replay the old control logs, CPU only."""
    old=root.parents[1]/"cobra_flex_patrol_rl/20261216_4B4D_r1"
    hashes=read(old/"final_hashes.json")
    for file in ("patrol.json","patrol.py","patrol_ppo.py","slope_strip.json"):
        assert sha(MODULE/file)==hashes[file]
    source=old/"final_source"/"patrol_env.py"
    assert sha(source)==hashes[source.name]
    tree=ast.parse(source.read_text())
    assignment=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign)
                    and ast.unparse(n.targets[0])=="self.ref")
    current=ast.parse((MODULE/"patrol_env.py").read_text())
    functions={n.name:n for n in ast.walk(current) if isinstance(n,ast.FunctionDef)}
    assert ast.dump(assignment.value)==ast.dump(functions["task_reference"].body[0].value)
    assert ast.unparse(functions["terrain_config"].body[0])=="return slope_strip.settings()"
    records=[]
    for medium in ("dry","oil"):
        path=old/(medium+"_v2")
        runtime=read(path/"runtime.json")
        radius=runtime["source"]["wheels"]["front_left"]["radius_m"]
        for key,material in runtime["materials_min"].items():
            mu=[.10,.08,0.] if medium=="oil" and key.endswith("/strip") else [.8,.6,0.]
            np.testing.assert_allclose(material,[mu],atol=1e-6)
        for demand,policy in CASES:
            case=demand+"-"+policy
            log=pd.read_csv(path/(case+".csv"))
            packet=pd.read_csv(path/(case+"_driver.csv")).fillna("")
            k=np.arange(len(log))
            ref=np.where(k<60,0.,np.where((demand=="V2")&(k>=300),.2,.05))
            np.testing.assert_array_equal(ref,log.ref)
            nav=ref if policy=="B0" else navigation(ref,log.error.to_numpy())[1]
            rule=Comparator()
            actions=np.ones(len(log)) if policy=="B0" else np.array(
                [rule.action(policy,r,p) for r,p in zip(ref,packet.to_dict("records"))])
            np.testing.assert_allclose(nav,log.nav,atol=1e-10)
            np.testing.assert_allclose(actions,log.action,atol=1e-10)
            np.testing.assert_allclose(command(nav*actions,radius),log.sent,atol=1e-10)
            records.append(dict(id=case+"-"+medium,ticks=len(log),reference=True,
                                material=True,policy=True,packet=True))
    return pd.DataFrame(records)


def control_audit(root):
    clock=read(root/"clock.json")
    assert (clock["rear_step"]+599)//100 == clock["tick"]
    assert sha(root/"commands.csv")==clock["command_sha256"]
    assert all(sha(root/"anchor"/f)==v for f,v in clock["anchor"].items())
    commands=pd.read_csv(root/"commands.csv")
    assert len(commands)==1500
    rows=[]
    for group in ORDER:
        path=root/group
        check(root,group)
        assert read(path/"exit.json")["code"]==0 and not (path/"failure.txt").exists()
        assert all(sha(root/f)==v for f,v in read(path/"seal.json").items())
        init=read(path/"initial.json")
        run=read(path/"runtime.json")
        data=raw_data(path)
        for i,key in enumerate(SPEC["order"][group]):
            log=pd.read_csv(path/(key+".csv"))
            b=key.split("-")[1]
            np.testing.assert_array_equal(commands[b][:len(log)],log.ref)
            k=clock["tick"]
            if b in ("R","W"):
                # Check the actual log against a scalar, incremental cap replay.
                cap=log.v.iat[k-1]
                for j in range(k,len(log)):
                    if j>k+(10 if b=="W" else 0):
                        cap=min(.30,cap+.005)
                    assert abs(log.cap.iat[j]-cap)<1e-9
                    assert abs(log.v.iat[j]-min(cap,log.nav.iat[j]))<1e-9
            # Keep unsupported samples for audit only, never use them to score passage.
            wheel=data[:,i,3:7]
            row=pd.read_csv(path/"review/conditions.csv").iloc[i]
            valid=int(row.effective_steps)
            assert wheel[:valid].max()<7.8 and wheel[:valid].min()>-2.8
            assert np.abs(data[:valid,i,1]).max()<1.8
            if row.outcome=="edge_limited":
                assert np.abs(data[valid,i,1])>=1.8
                if valid<60000:
                    assert pd.isna(row.deficit30_m) and pd.isna(row.contact30)
            rows.append(dict(id=key,slot=i,batch=group,active_controls=len(log),
                             physics=len(log)*100,preflight=2000,
                             unused_sync_steps=len(wheel)-len(log)*100,
                             max_s=wheel[:valid].max(),min_s=wheel[:valid].min(),
                             discarded_physics=len(log)*100-valid,
                             collision_group=init["roots"][i],source=run["source"]["usd_sha256"]))
    frame=pd.DataFrame(rows)
    assert frame.id.nunique()==len(frame)==16
    frame.to_csv(root/"analysis/control_audit.csv",index=False)
    return frame


def interrupted_prefix(root):
    attempt=root/"O070_incomplete_143"
    if not attempt.exists():
        return None
    assert not (attempt/"done.json").exists() and not (attempt/"exit.json").exists()
    match=root/"O070"
    parts=sorted(attempt.glob("raw_*.npy"))
    ticks=int(parts[-1].stem[4:])
    raw=all(sha(f)==sha(match/f.name) for f in parts)
    original=read(attempt/"launch.json")
    retry=read(match/"launch.json")
    checks=dict(cmd=original["cmd"]==retry["cmd"],clock=original["schedule"]==retry["schedule"],
                runtime=sha(attempt/"runtime.json")==sha(match/"runtime.json"),
                settling=sha(attempt/"settling.npy")==sha(match/"settling.npy"),raw=raw)
    for name in SPEC["order"]["O070"]:
        before=pd.read_csv(attempt/(name+".csv"))
        after=pd.read_csv(match/(name+".csv"),nrows=ticks)
        checks[name]=len(before)==ticks and before.equals(after)
    return dict(attempt=str(attempt),launch=original,outer_exit_status=143,sim_exit_status=None,
                complete_ticks_per_slot=ticks,checks=checks,all_equal=all(checks.values()),
                classification="Interrupted before done.json; not scored, no trajectory splicing.",
                hashes={p.name:sha(p) for p in attempt.iterdir() if p.is_file()})


def main(root):
    legacy_audit(root).to_csv(root/"analysis/legacy.csv",index=False)
    controls=control_audit(root)
    retry=interrupted_prefix(root)
    out=root/"analysis"
    cond=pd.read_csv(out/"conditions.csv")
    assert set(cond.id)==set(controls.id)
    assert cond.logs_complete.all() and len(cond)==16
    assert all(cond.outcome.isin(["exit","censored75","edge_limited"]))
    assert (cond.loc[cond.outcome=="censored75","effective_steps"]==150000).all()
    actions=pd.read_csv(out/"actions.csv")
    prefixes=pd.read_csv(out/"prefix.csv")
    points=pd.read_csv(out/"point_audit.csv")
    pairs=pd.read_csv(out/"comparisons.csv")
    assert len(actions)==12 and len(prefixes)==24 and len(pairs)==8
    assert "OK" in (root/"tests.txt").read_text().splitlines()[-5:]
    dest=REPO/"agent/results/cobra_flex"/root.name
    dest.mkdir(parents=True,exist_ok=True)
    if retry:
        save(dest/"interruption.json",retry)
    (dest/"traces").mkdir(exist_ok=True)
    for group in ORDER:
        source=root/group
        for key in SPEC["order"][group]:
            df=pd.read_csv(out/(key+".csv"))
            keep=[c for c in df if not c.endswith(("iq_a","model_equivalent_current_a","model_current_valid",
                                                   "sample_time_estimated"))]
            df[keep].to_csv(dest/"traces"/(key+".csv"),float_format="%.10g",index=False,na_rep="NA")
        for name in ("runtime.json","contact_source.json","seal.json","review/gates.json"):
            shutil.copyfile(source/name,dest/(group+"_"+Path(name).name))
    for f in out.iterdir():
        if f.suffix in (".json",".csv") and f.stem not in set(cond.id):
            shutil.copyfile(f,dest/f.name)
    for name in ("clock.json","commands.csv","input_audit.json","preregistration.json","tests.txt",
                 "analysis_amendment.json","dry/analysis_error.txt","boundary_amendment.json","O075/boundary_error.txt"):
        if (root/name).exists():
            shutil.copyfile(root/name,dest/Path(name).name)
    assert all(len(list((root/"figures").glob("*."+suffix)))>=5 for suffix in ("png","pdf"))
    shutil.copytree(root/"figures",dest/"figures",dirs_exist_ok=True)
    final=root/"analysis_source"
    final.mkdir(exist_ok=True)
    files=[*SCRIPTS.glob("*cobra_critical*.py"),MODULE/"critical_passage.py",MODULE/"critical_passage.json",
           MODULE/"patrol_env.py"]
    for f in files:
        shutil.copyfile(f,final/f.name)
    save(dest/"analysis_versions.json",{str(f.relative_to(REPO)):sha(f) for f in files})
    tests=(root/"tests.txt").read_text().splitlines()
    audit=dict(head=read(root/"input_audit.json")["git rev-parse HEAD"].strip(),
        physical_starts=len(ORDER)+int(bool(retry)),physical_successes=len(ORDER),slots=controls.slot.size,
        total_slots=len(controls)+4*int(bool(retry)),retry_prefix_equal=retry and retry["all_equal"],
        controls=int(controls.active_controls.sum()),physics_steps=int(controls.physics.sum()),
        effective_steps=int(cond.effective_steps.sum()),reused=0,missing=0,
        qualified=int(cond.qualified.sum()),limited=int((~cond.qualified).sum()),
        contact_pass=int(cond.contact_ok.sum()),prefix_matches=int(prefixes.passed.sum()),
        action_differences=int(actions.effective.sum()),pre_action_match=int((actions.same_history & actions.same_feedback).sum()),
        priority_pairs=int(pairs.priority.sum()),exited=int(cond.all_exited.sum()),
        censored=int((cond.outcome=="censored75").sum()),edge_limited=int((~cond.geometry_ok).sum()),
        point_rows=int((points.status=="filtered").sum()),
        contact_reconstruction_N=float(points.net_z_error_max_N.max()) if "net_z_error_max_N" in points else None,
        flag_mismatches=int(points.flag_mismatches.sum()) if "flag_mismatches" in points else None,
        tests=next(x for x in tests if x.startswith("Ran ")),training=False,blind_tests=0,
        assessment="Development only; distinguish engineering, task and dry/contact gates",
        root=str(root),usd=sha(USD))
    save(dest/"validation.json",audit)
    manifest={str(f.relative_to(dest)):sha(f) for f in dest.rglob("*")
              if f.is_file() and f.name!="manifest.json"}
    save(dest/"manifest.json",manifest)
    assert all(sha(dest/p)==v for p,v in manifest.items())
    needed={str(f.relative_to(REPO)) for f in dest.rglob("*") if f.is_file()}
    shown=set(subprocess.check_output(["git","ls-files","--cached","--others","--exclude-standard","--",
                                      str(dest.relative_to(REPO))],cwd=REPO,text=True).splitlines())
    assert needed.issubset(shown),needed-shown
    save(root/"delivery.json",dict(audit,review_count=len(needed),review_manifest=sha(dest/"manifest.json")))
    print(read(root/"delivery.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    main(p.parse_args().root.resolve())
