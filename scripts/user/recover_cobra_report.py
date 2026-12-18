"""Finish a completed 4G-1 aggregate whose final receipt hit duplicate id.
Read and validate the original output, never reclassify a vehicle or execute a policy.
"""
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time

import pandas as pd

from run_cobra_triad import (ROOT, ID, DATA, T0, now, budget, path, pause, read,
                             write, digest, stages, snapshot)


def validated_tables(src):
    lock = read(ROOT/"freeze.json")
    for filename, expected in lock["hashes"].items():
        assert digest(Path(filename)) == expected, filename
    stats = read(src/"statistics.json")
    assert stats["id"] == ID and stats["seal"] == digest(ROOT/"freeze.json")
    assert stats["winner"] == lock["winner"]
    assert read(src/"exit.json")["exit"] != 0
    assert "got multiple values for keyword argument 'id'" in (src/"console.txt").read_text()
    keys = ["batch","id"]
    def table(name):
        return pd.read_csv(src/(name+".csv"),float_precision="round_trip")
    frames = []
    batches = stages()
    jobs = table("jobs")
    assert set(jobs.stage) == set(batches)
    for stage, item in batches.items():
        folder = path(stage)
        assert item["exit"] == 0 and digest(folder/"hashes.json") == item["seal"]
        if item["physics"]:
            p = path("audit_"+stage)
            assert digest(p/"trials.csv") == read(p/"hashes.json")["trials.csv"]
            # Match qualify_cobra_triad.joined on input. Re-read its output
            # at round-trip precision, then require exact equality.
            a = pd.read_csv(p/"trials.csv")
            b = read(folder/"done.json")
            assert a.id.tolist() == b["names"] and a.ticks.tolist() == b["ticks"]
            frames.append(a)
    source = pd.concat(frames,ignore_index=True)
    d = table("all")
    assert len(frames) == stats["starts"] and len(d) == stats["total"] == len(source)
    # Short/long break count is deliberately NA when the first confirmation never occurred.
    for name in ("ind","hold"):
        source.loc[source[name+"_confirm_s"].isna(), name+"_hold_breaks"] = float("nan")
    pd.testing.assert_frame_equal(d[source.columns],source,check_dtype=False,check_exact=True)
    assert not d.duplicated(keys).any()
    assert stats["dispatch"] == d.mismatch_dispatch.sum() == 0 and stats["packet"] == d.packet_error.max() == 0
    assert stats["logit"] == d.logit_error.max() < 1e-8 and stats["hu"] == d.hu_err.max() < 1e-8
    for name, value in (("trajectories",d.trajectory.nunique()),("protocols",d.wire_hash.nunique()),
                        ("approaches",d.prefix_hash.nunique()),("actors",(d.calls>0).sum()),
                        ("calls",d.calls.sum()),("ticks",d.ticks.sum()),("epochs",len(table("models")))):
        assert stats[name] == value,name
    actions = table("actions")
    assert actions[keys].equals(d[keys]) and actions.nonnegative.all()
    assert not table("handoff").grant.any()
    assert len(table("pairings")) == ((d.teacher==0) & (d.method!="Initial")).sum()
    assert len(table("contrasts")) == table("paired_counts").query("scope != 'L'").n.sum()
    assert len(table("divergence")) == table("occlusion")[["stage","id"]].drop_duplicates().shape[0]
    for name in ("prefix","main","groups","first_errors","probes","replay","sources"):
        assert not table(name).empty
    return stats


def recover():
    assert __debug__ and os.path.ismount(DATA.parent) and not pause() and budget() > 120
    guard = (ROOT/"cpu.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    index = ROOT/"cpu.json"
    state = read(index)
    assert not state["closed"] and not state["active"] and "summary" not in stages()
    assert not read(ROOT/"state.json")["active"] and not read(ROOT/"state.json")["closed"]
    assert "summary_01" in state["failed"]
    src = ROOT/"summary_01"
    start = time.time()
    timestamp = now()
    stats = validated_tables(src)
    assert not pause()
    out = ROOT/"summary_02"
    out.mkdir()
    record = dict(stage="summary",dir=out.name,start=timestamp,t0=start,physics=False,
                  cmd=[sys.executable,*sys.argv],supervisor=os.getpid(),sources=snapshot(out/"snapshot"),
                  recovery="validated completed summary_01, duplicate-id writer error only")
    write(out/"launch.json",record)
    files = [*src.glob("*.csv"),src/"statistics.json"]
    for p in files:
        q = out/p.name
        shutil.copyfile(p,q)
        assert digest(q) == digest(p)
    done = dict(stats,completed=now(),receipt_source=src.name,summary_writer_failed=True)
    write(out/"done.json",done)
    write(out/"console.txt","Verified source rows, hashes, classifications and aggregate totals. No score changes.\n")
    write(out/"hashes.json",{p.name:digest(p) for p in out.iterdir() if p.is_file()})
    record.update(end=now(),seconds=time.time()-start,exit=0,seal=digest(out/"hashes.json"))
    write(out/"exit.json",record)
    state["stages"]["summary"] = record
    write(index,state)
    with (ROOT/"progress.jsonl").open("a") as f:
        print(json.dumps(dict(id=ID,now=now(),stage="summary",elapsed=time.time()-T0,
                             remaining=budget(),seal=record["seal"],details=done)),file=f)
    print(record["end"],record["seal"])


if __name__ == "__main__":
    recover()
