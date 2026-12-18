"""Read-only reproduction check on the old 4G-0 +/-10 mm settings."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from run_cobra_triad import REPO, OLD, path, read


def trajectory(folder, slot, ticks, key):
    done = read(folder/"done.json")
    assert done["names"][slot] == key and done["ticks"][slot] == ticks
    n = (ticks+49)//50
    data = [np.load(folder/f"raw_{k:04}.npy",mmap_mode="r")[:,slot]
            for k in range(50,n*50+1,50)]
    return np.concatenate(data)[:100*ticks]


def review(dest):
    o = pd.read_csv(REPO / "agent/results/cobra_flex/20261218_185710_4G0/case_data/evidence/all.csv")
    d = pd.read_csv(path("audit_known")/"trials.csv")
    m = d[d.group.isin(["Om","Op"]) & d.method.isin(["B1","Direct","DirectTask"])].copy()
    m["legacy"] = (m.group.map({"Om":"V","Op":"H"})+"-"+m.road+"-"
                   +m.method.map({"B1":"B1","Direct":"HU","DirectTask":"Task"}))
    x = m.merge(o,left_on="legacy",right_on="id",suffixes=("","_old"),validate="one_to_one")
    assert len(x)==24
    records = []
    diffs = []
    for r in x.itertuples():
        matched = r.trajectory == r.trajectory_old
        record = dict(id=r.id, old=r.legacy, old_batch=r.batch_old, identical=matched,
                      same_wire=r.wire_hash==r.wire_hash_old, send_k=r.send, old_k=r.send_old,
                      redrive_ticks=r.redrives, old_redrives=r.redrives_old,
                      short=r.short, old_short=r.short_old, long=r.long, old_long=r.long_old,
                      margin_mm=r.margin_mm, old_mm=r.margin_mm_old)
        if not matched:
            assert r.ticks == r.ticks_old
            earlier = trajectory(OLD/r.batch_old,r.slot_old,r.ticks,r.legacy)
            current = trajectory(path("known"),r.slot,r.ticks,r.id)
            delta = np.abs(earlier.astype(float)-current)
            assert np.isfinite(delta).all()
            for i, col in enumerate(delta.T):
                mismatch = np.flatnonzero(col)
                if not len(mismatch):
                    continue
                diffs.append(dict(id=r.id,column=i,n=len(mismatch),first=(mismatch[0]+1)*.0005,
                                  last=(mismatch[-1]+1)*.0005,peak=col.max(),
                                  at=(col.argmax()+1)*.0005))
        records.append(record)
    for name,rows in [("legacy.csv",records),("legacy_delta.csv",diffs)]:
        pd.DataFrame(rows).to_csv(dest / name, index=False,na_rep="NA",mode="x")
    print(pd.DataFrame(diffs).to_string(index=False))


def prefix_exception(dest):
    pair = []
    for stage, key in [("third","A-L-B1"), ("fourth","A-L-C4commands")]:
        folder = path(stage)
        done = read(folder / "done.json")
        slot = done["names"].index(key)
        log = pd.read_csv(folder/(key+".csv"),float_precision="round_trip")
        pair.append((trajectory(folder,slot,len(log),key),log))
    (a,c),(b,d) = pair
    fields = ["M1","M2","M3","M4"]
    assert np.array_equal(c[fields].values,d[fields].values)
    records = []
    for i, y in enumerate(np.abs(a.astype(float)-b).T):
        z = np.flatnonzero(y)
        x = np.flatnonzero(y>1e-6)
        if z.size:
            records.append(dict(column=i,n=z.size,first_change_s=(z[0]+1)*.0005,
                                first_above_1em6_s=(x[0]+1)*.0005 if x.size else None,
                                peak=y.max(),peak_s=(y.argmax()+1)*.0005))
    w = pd.DataFrame(records)
    w.to_csv(dest/"prefix_exception.csv",index=False,mode="x",na_rep="NA")
    print(w.sort_values("first_change_s").head())


if __name__ == "__main__":
    review(Path(sys.argv[1]))
    prefix_exception(Path(sys.argv[1]))
