"""Supplementary, read-only checks. No dispatch, learning, ranking or rescoring."""
import argparse
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


def control(root, batch, car):
    return pd.read_csv(root / batch / (car + ".csv"), float_precision="round_trip")


def rows(root, table):
    stages = pd.read_csv(root / "summary_02/jobs.csv").set_index("stage").folder
    for (stage, vehicle), group in table.groupby(["stage", "id"], sort=False):
        s = control(root, stages[stage], vehicle)
        l = control(root, stages[stage], vehicle.replace("-S09-", "-L-"))
        for side, a, b in [("short", s, l), ("long", l, s)]:
            for r in group[group.which == side].itertuples():
                j = r.j
                dx = a.imu_ax.iat[j] - b.imu_ax.iat[j]
                dy = a.imu_yaw.iat[j] - b.imu_yaw.iat[j]
                assert abs(dx-r.dAx) < 1e-5 and abs(2*dy-r.dYaw) < 1e-6
                yield dict(stage=stage, id=vehicle, side=side, j=j, t_s=a.t.iat[j],
                           ax_m_s2=a.imu_ax.iat[j], yaw_rad_s=a.imu_yaw.iat[j],
                           dx_m_s2=dx, dyaw_rad_s=dy, scaled_dYaw=r.dYaw)


def corrections(all_cases):
    x = all_cases[all_cases.group.isin(["A","Am","Ap"]) & all_cases.road.ne("P")]
    keys = ["group","road"]
    for before, after in [("F0","F1"),("F1","F2"),("F2","T2"),("F2","C5"),("Q4","Q4b"),
                          ("Q4b","C4"),("F0","C4")]:
        left, right = [x[x.method.eq(m)].drop_duplicates(keys).set_index(keys) for m in (before,after)]
        for key in left.index.intersection(right.index):
            a, b = left.loc[key], right.loc[key]
            change = "retained" if a.own and b.own else "still failed" if not a.own and not b.own else (
                "fixed" if b.own else "regression")
            yield dict(before=a.id, after=b.id, group=key[0], road=key[1], before_k=a.send, after_k=b.send,
                       comparison=before+":"+after, change=change, before_reason=a.outcome, after_reason=b.outcome)


def keyrows(root, d):
    cols = ["t","ref","nav","imu_ax","imu_yaw","hu","new","active","logit_G","logit_P","logit_S",
            "chosen","pending","request","queued","denied","M1","M2","M4","M3","pos","dx"]
    cols.extend(w+"_"+channel for w in ("front_left","front_right","rear_left","rear_right")
                for channel in ("sample_time_s","receive_time_s","age_s","fresh","feedback_valid","encoder_rad_s"))
    for r in d[d.method.isin(["F0","F0Task"]) & d.road.isin(["S09","L"])].itertuples():
        c = control(root, r.batch, r.id)
        assert len(c) == r.ticks
        i = c.index
        # Audit actual changes, not predictions on the counterfactual inputs.
        flip = c.active & c.chosen.ne(c.chosen.shift())
        edges = np.flatnonzero(flip | c.new | c.request.diff().fillna(0).ne(0))
        mask = np.zeros(len(c), dtype=bool)
        for e in edges:
            mask[max(0,e-1):e+3] = True
        mask[127:164] = True
        part = c.loc[mask,cols].copy()
        part.insert(0, "j", i[mask])
        part.insert(0, "car", r.id)
        part.insert(0, "batch", r.batch)
        yield part


def diagnostics(root, table, name):
    jobs = pd.read_csv(root / "summary_02/jobs.csv").set_index("stage").folder
    records = []
    for stage, part in table.groupby("stage"):
        f = root / jobs["audit_" + stage] / (name + ".csv")
        if not f.exists() or f.stat().st_size < 3:
            continue
        a = pd.read_csv(f)
        m = a.loc[a["id"].isin(part.id)].copy()
        m.insert(0,"stage",stage)
        if name == "windows":
            m.loc[m.confirm_s.isna(), "hold_breaks"] = np.nan
        records.append(m)
    return pd.concat(records,ignore_index=True)


def emit(root, out):
    src = root / "summary_02"
    all_cases = pd.read_csv(src / "all.csv")
    occlusion = pd.read_csv(src / "occlusion.csv")
    assert (root / "freeze.json").exists()
    task = pd.read_csv(src / "main.csv")
    invalid = task.method.str.endswith("Task") != task.task
    assert invalid.sum() == 5
    assert task[invalid].batch.eq("reload_01").all() and task[invalid].group.eq("V").all()
    fixed = task[task.batch.eq("vtask_01")]
    assert fixed.task.all() and len(fixed) == 5
    assert set(fixed.id) == set(task[invalid].id)
    for r in task[invalid].itertuples():
        base = task[task.id.eq(r.id[:-4])].iloc[0]
        assert (r.trajectory, r.wire_hash) == (base.trajectory, base.wire_hash)
    # The five repeats are Pure even though their vehicle names say Task.
    # Require byte identity for all other duplicates before collapsing them.
    valid = task[~invalid].copy()
    assert (valid.groupby("id")[["trajectory","wire_hash","weight","task"]].nunique().values == 1).all()
    valid = valid.drop_duplicates("id",keep="last")
    assert valid.method.str.endswith("Task").eq(valid.task).all()
    out.mkdir(exist_ok=False, parents=True)
    for name in ("windows", "effects", "wheels", "progress","exits"):
        x = diagnostics(root,valid,name)
        x.to_csv(out / (name+".csv"),index=False,na_rep="NA")
    for name, frame in [("unique_policy",valid), ("mislabeled_repeats",task[invalid]),
                        ("imu_units",pd.DataFrame(rows(root,occlusion))),
                        ("corrections",pd.DataFrame(corrections(all_cases))),
                        ("keyframes",pd.concat(keyrows(root,valid)))]:
        f = out / (name + ".csv")
        frame.to_csv(f, index=False, na_rep="NA")
        print(name, len(frame), hashlib.sha256(f.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    emit(args.root, args.out)
