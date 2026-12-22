"""Offset-disjoint B1 learning. An independent test is only opened with a complete freeze receipt."""
import copy

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from run_cobra_4hfast_r1 import ROOT, REG, read, sha, store
from analyze_cobra_4hfast_r1 import data, contact, tangent
from cobra_flex.flow4h_r1.predict import Estimate, restore
from cobra_flex.flow4h_r1.signals import points, outcome
from export_cobra_4hfast import write_table

KINDS = ("MLP", "GRU", "GRU_no_ref")
FIT = ROOT / "fit"
HEADS = ("onset", "violation")


def collect(group):
    slots = []
    ids = read(REG)["split"][group]
    for tag in dict(train=["pilot", "train"], val=["val"], test=["testdata"])[group]:
        for c, rows, d, cfg in data(tag, test=group == "test"):
            if c["method"] != "collect":
                continue
            assert c["split"] == group and round(c["offset"]*1e6) in ids
            assert len(rows) == 300 and np.isfinite(d["raw"]).all()
            x = points(rows, d)
            y, labels = outcome(rows, d, tangent(8))
            slots.append((dict(tag=tag, **c, **labels, C=contact(d["raw"], d["tiles"])["C"],
                               positives=(y == 1).sum(0).tolist(), negatives=(y == 0).sum(0).tolist(),
                               masked=(y < 0).sum(0).tolist()), torch.from_numpy(x), y))
    assert len(set(c["name"] for c, _, _ in slots)) == len(ids)*10
    return slots


def windows(x, mean, scale):
    return ((x-mean)/scale).unfold(0, 40, 1).transpose(1, 2)


def dataset(slots, mean, scale):
    xs = torch.cat([windows(x, mean, scale) for _, x, _ in slots])
    ys = np.stack([y[39:] for _, _, y in slots])
    w = np.zeros(ys.shape, np.float32)
    # Equal class mass per head and equal total weight per car in that class.
    for j in range(2):
        for label in (0, 1):
            match = ys[:, :, j] == label
            cars = match.any(1).sum()
            assert cars > 0, (j, label)
            w[:, :, j] += match / match.sum(1, keepdims=True).clip(1) / (4*cars)
    return xs, torch.tensor(ys.clip(0).reshape(-1, 2), dtype=torch.float32), torch.from_numpy(
        w.reshape(-1, 2)*len(xs)*2)


def fit(kind, train, val):
    torch.manual_seed(42)
    model = Estimate(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    xs, ys, w = train
    vx, vy, vw = val
    losses = []
    best, saved, epoch_best = float("inf"), None, 0
    for epoch in range(1, 31):
        total = 0.
        model.train()
        for i in torch.randperm(len(xs)).split(256):
            opt.zero_grad()
            loss = bce(model(xs[i]), ys[i], weight=w[i])
            loss.backward()
            opt.step()
            total += loss.item()*len(i)
        model.eval()
        with torch.no_grad():
            validation = bce(torch.cat([model(i) for i in vx.split(256)]), vy, weight=vw).item()
        losses.append(dict(kind=kind, epoch=epoch, train=total/len(xs), validation=validation))
        if validation < best:
            best, epoch_best, saved = validation, epoch, copy.deepcopy(model.state_dict())
        if epoch - epoch_best >= 5:
            break
    model.load_state_dict(saved)
    print(kind, epoch_best, best, flush=True)
    return model.eval(), epoch_best, losses


@torch.inference_mode()
def probabilities(net, mean, scale, x):
    z = windows(x, mean, scale)
    p = torch.sigmoid(torch.cat([net(b) for b in z.split(261)])).numpy()
    return np.pad(p, ((39, 0), (0, 0)), constant_values=np.nan)


def first_window(y):
    pos = np.flatnonzero(y == 1)
    return np.split(pos, np.flatnonzero(np.diff(pos) > 1)+1)[0] if len(pos) else pos


def boundary(probs, slots):
    # One validation threshold per head. The comparison is on the first event only.
    return [float(min(p[idx, j].max() for p, (_, _, y) in zip(probs, slots)
                      if len(idx := first_window(y[:, j])))) for j in range(2)]


def score(kind, threshold, probs, slots):
    rows = []
    for p, (c, x, y) in zip(probs, slots):
        for j, label in enumerate(HEADS):
            ok = y[:, j] >= 0
            active = (p[:, j] >= threshold[j]) & ok
            mask = first_window(y[:, j])
            hit = mask[active[mask]]
            first = int(hit[0]) if len(hit) else None
            starts = c["violation_start"] if j else c["onsets"]
            ends = c["violations"] if j else c["confirm"]
            false = np.flatnonzero(active & (y[:, j] == 0))
            rows.append(dict(kind=kind, head=label, name=c["name"], group=c["split"], C=c["C"],
                 threshold=threshold[j], positive=bool(len(mask)), hit=bool(len(hit)), n_valid=int(ok.sum()),
                 n_positive=len(mask), false_k=int(false[0]) if len(false) else None,
                 alarm_k=first, first_valid_k=int(mask[0]) if len(mask) else None,
                 first_report_k=int(np.argmax(active)) if active.any() else None,
                 first_event_k=starts[0] if starts else None, confirmation_k=ends[0] if ends else None,
                 lead_start_ticks=starts[0]-first if first is not None else None,
                 lead_confirmation_ticks=ends[0]-first if first is not None else None,
                 send_lead_ticks=ends[0]-first-1 if first is not None else None,
                 last_control_k=None, y_stop_k=None))
    return rows


def summarize(rows):
    table = []
    for kind in KINDS:
        for head in HEADS:
            group = [r for r in rows if r["kind"] == kind and r["head"] == head]
            pos = [r for r in group if r["positive"]]
            neg = [r for r in group if not r["positive"] and r["n_valid"]]
            hits = [r for r in pos if r["hit"]]
            table.append(dict(kind=kind, head=head, positives=len(pos), negatives=len(neg),
                 missed=len(pos)-len(hits), negative_FP=sum(r["false_k"] is not None for r in neg),
                 positive_early_FP=sum(r["false_k"] is not None for r in pos),
                 min_lead_ticks=min((r["lead_confirmation_ticks"] for r in hits), default=None),
                 median_lead_ticks=float(np.median([r["lead_confirmation_ticks"] for r in hits])) if hits else None,
                 threshold=group[0]["threshold"]))
    return table


def learn(a):
    torch.set_num_threads(1)
    rows, losses = [], []
    if a.stage == "fit":
        tr, val = collect("train"), collect("val")
        FIT.mkdir()
        all_x = torch.cat([x for _, x, _ in tr])
        mean = all_x.mean(0)
        scale = all_x.std(0).clamp_min(.0001)
        train, valid = dataset(tr, mean, scale), dataset(val, mean, scale)
        write_table(FIT/"fit_index.csv", [c for c, _, _ in tr+val])
        for kind in KINDS:
            model, epoch, log = fit(kind, train, valid)
            losses.extend(log)
            pred = [probabilities(model, mean, scale, x) for _, x, _ in val]
            thresholds = boundary(pred, val)
            torch.save(dict(kind=kind, mean=mean, scale=scale, weights=model.state_dict(), epoch=epoch,
                            threshold=thresholds), FIT/f"{kind}.pt")
            rows.extend(score(kind, thresholds, pred, val))
        write_table(FIT/"loss.csv", losses)
        phase = "validation"
    else:
        seal = read(ROOT/"frozen.json")
        assert all(sha(FIT/k) == h for k, h in seal["learning"].items())
        store(FIT/"test_access.json", dict(seal=sha(ROOT/"frozen.json")))
        test = collect("test")
        write_table(FIT/"test_index.csv", [c for c, _, _ in test])
        for kind in KINDS:
            model, params = restore(FIT/f"{kind}.pt")
            pred = [probabilities(model, params["mean"], params["scale"], x) for _, x, _ in test]
            rows.extend(score(kind, params["threshold"], pred, test))
        phase = "test"
    write_table(FIT/(phase+".csv"), rows)
    table = summarize(rows)
    store(FIT/(phase+".json"), table)
    for row in table:
        print(row)
