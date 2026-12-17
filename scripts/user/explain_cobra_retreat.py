"""Read-only decomposition of first-confirmation exits, not a replacement gate."""
from pathlib import Path
import sys
from collections import Counter

import numpy as np
import pandas as pd

from analyze_cobra_retreat import Trace, N, a, csv, stage, read, digest, write
from run_cobra_retreat import now


def inspect(root, out):
    out.mkdir(exist_ok=False)
    events = []
    wheel_names = ("FL", "FR", "RL", "RR")
    rows = pd.read_csv(stage(root, "audit") / "all_trials.csv")
    for row in rows[rows.confirm_s.notna()].itertuples():
        path = stage(root, row.batch)
        tr = Trace(path, row.key)
        raw = tr.x[N:]
        v = raw[:, 7:10].astype(float)
        speed = np.hypot(v @ a.TANGENT, v[:, 1])
        u = tr.d.M1.to_numpy()[737:].repeat(100)
        load = tr.z[N:]
        geom = (raw[:, 3:7] < .30).all(1)
        low = load[:, :, 0] <= .01
        other = (load[:, :, 1:] > .01).any((1, 2))
        no_net = raw[:, 19:23] <= .01
        motion = ((speed > .01) | (abs(tr.y[N:]) > .05) |
                  (abs(raw[:, 11:15]) > .20).any(1))
        bad = low.any(1) | other | ~geom | motion | (u != 0)
        index = round(row.confirm_s * 2000) - 1
        after = a.runs(bad[index:])
        assert len(after) == row.interruptions
        for j, (left, right) in enumerate(after):
            k = index + left
            interval = slice(k, index + right)
            gaps = low[interval].any(0)
            names = "+".join(w for w, loss in zip(wheel_names, gaps) if loss)
            end = index + right - 1
            events.append(dict(id=row.id, event=j+1, start_s=(k+1)/2000, end_s=(end+1)/2000,
                duration_ms=(right-left)/2, missing=names or "none",
                moving=motion[interval].any(), up_loss=low[interval].any(),
                total_agrees=np.array_equal(no_net[interval], low[interval]),
                other=other[interval].any(), geometry_ok=geom[interval].all(), zero=(u[interval]==0).all(),
                max_wheel=abs(raw[interval, 11:15]).max(), peak_mm_s=speed[interval].max()*1000,
                min_net_sum=raw[interval, 19:23].sum(1).min(),
                min_up=load[interval, :, 0].min(),
                prev_min_up=load[k-1, :, 0].min(),
                next_min_up=load[end+1, :, 0].min() if end+1 < len(load) else None,
                forward_um=(tr.pos[N+end+1]-tr.pos[N+k])*1e6))
    table = pd.DataFrame(events)
    csv(out, "events", events)
    gaps = table[table.up_loss]
    stats = dict(source_sha=digest(Path(__file__)), input_sha=digest(stage(root,"audit")/"all_trials.csv"),
                 events=len(events), load_events=len(gaps), net_mask_equal=int(gaps.total_agrees.sum()),
                 short_le_1ms=int((gaps.duration_ms<=1).sum()), longest_ms=gaps.duration_ms.max(),
                 wheel_combinations=dict(Counter(gaps.missing)), duration_ms=dict(Counter(map(str,gaps.duration_ms))),
                 reentry=int((~gaps.geometry_ok).sum()), other=int(gaps.other.sum()),
                 moving=int(gaps.moving.sum()), peak_mm_s=gaps.peak_mm_s.max(),
                 max_abs_progress_um=abs(gaps.forward_um).max(), all_zero=bool(gaps.zero.all()),
                 output_sha=digest(out/"events.csv"), timestamp=now(), command=sys.argv)
    write(out/"summary.json", stats)
    print(stats)


if __name__ == "__main__":
    inspect(Path(sys.argv[1]), Path(sys.argv[2]))
