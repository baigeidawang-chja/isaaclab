"""CPU-only reconstruction from sealed 4G-1R runs."""
from pathlib import Path
import sys
import numpy as np
import torch

from run_cobra_probe_study import ID, ROOT, V2, F0, Drive, digest, read, write, path, now


def fit_anchor(out):
    from anchor_cobra_probe import collect, fit
    from cobra_flex.grid_net import restore
    from cobra_flex.triad import encode
    # Only the three approved 4G-0 trajectories via sealed V2 sampling indices.
    idx=V2/"history_01"
    assert digest(idx/"demonstrations.csv")==read(idx/"hashes.json")["demonstrations.csv"]
    meta,f,u,refs=collect(["history"],.05)
    assert set(meta.id)=={"A-L-Q146","A-S09-R146","A-S09-R147"}
    write(out/"sources.json",refs)
    stats=fit(out,meta,f,u,"history",42,450,.05,{},run_id=ID)
    with torch.no_grad():
        z=encode(f,u,"history")
        a=restore(out/"history42.pt",stats["sha"])(z)
        b=restore(F0,digest(F0))(z)
        stats["anchor_logit_delta"]=float((a-b).abs().max())
        stats["anchor_action_changes"]=int((a.argmax(1)!=b.argmax(1)).sum())
    return stats


def execute(stage,out):
    if stage=="fitanchor":
        return fit_anchor(out)
    if stage=="summarydecisions5":
        from outcomes_cobra_probe import decision_evidence
        from run_cobra_probe_study import stages
        from report_cobra_probe import save
        names=[s[6:] for s in stages() if s.startswith("audit_") and (path(s)/"prefix.csv").exists()]
        arms,windows=decision_evidence(names)
        save(arms,out,"branches")
        save(windows,out,"switches")
        return dict(batches=[],sources=names,arms=len(arms),confirmed=int((arms.own&arms.prefix).sum()))
    if stage=="summaryinspections5":
        from inspect_cobra_probe import measured_sets
        return dict(batches=[],**measured_sets("fit5",out))
    if stage=="summarystrict":
        from report_cobra_probe import final_trials,save,explain_final,compare
        from qualify_cobra_probe import strict_pairs
        data=final_trials()
        compare(data,out)
        print("paired",len(data),flush=True)
        count=explain_final(data,out)
        print("prefix timing",count,flush=True)
        table,checks=strict_pairs(data)
        save(table,out,"qualification")
        save(checks,out,"exact")
        return dict(batches=[],rows=len(table),checks=len(checks),visible=count)
    if stage.startswith("summary"):
        from timing_cobra_probe import receive_audit
        from catalog_cobra_probe import catalog
        from run_cobra_probe_study import stages
        from score_cobra_grid import table
        detail=stage.startswith("summarycatalog")
        seen=set()
        for s in stages():
            if s.startswith("summary") and s.startswith("summarycatalog")==detail:
                seen.update(read(path(s)/"done.json")["batches"])
        pending=[s[6:] for s in stages() if s.startswith("audit_") and s[6:] not in seen]
        assert pending
        times=[]
        for name in pending:
            records=catalog(name) if detail else receive_audit(name)
            print(name,len(records),flush=True)
            times.extend(records)
        if detail:
            table(times,out/"sequences.csv")
            return dict(batches=pending,slots=len(times))
        table(times,out/"clocks.csv")
        return dict(batches=pending,slots=len(times),polls=sum(a["polls"] for a in times))
    if stage.startswith("audit_"):
        from audit_cobra_probe_replay import inspect_folder
        src=path(stage[6:])
        assert read(src/"registered.json")==read(ROOT/("plan_"+stage[6:]+".json"))
        stats=inspect_folder(src,out,Drive)
        from evidence_cobra_probe import branch_check, routes
        from score_cobra_grid import table
        checks=[branch_check(stage[6:],r) for r in routes(stage[6:]) if r.parent]
        if checks:
            table(checks,out/"prefix.csv")
        return dict(**stats,prefix_count=len(checks),rejected=sum(not c["admissible"] for c in checks))
    from learn_cobra_probe import execute as develop
    return develop(stage,out)


if __name__=="__main__":
    torch.set_num_threads(1)
    phase,target=sys.argv[1],Path(sys.argv[2])
    assert target.parent==ROOT and not read(ROOT/"state.json")["closed"]
    stats=execute(phase,target)
    write(target/"done.json",dict(study=ID,completed=now(),**stats))
    print(stats,flush=True)
