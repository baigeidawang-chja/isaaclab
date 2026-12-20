"""Post-selection tables for this archive only. Reads physical records; never runs inference or training."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(folder, name, rows):
    with io.StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "NA" if row.get(k) is None else row[k] for k in writer.fieldnames})
        data = stream.getvalue().encode()
    if folder is None:
        assert Path(__file__).with_name(name + ".csv").read_bytes() == data, name
    else:
        with (folder / (name + ".csv")).open("xb") as out:
            out.write(data)


def subset(net, accept):
    digest = hashlib.sha256()
    for name, tensor in sorted(net.items()):
        if accept(name):
            arr = tensor.detach().cpu().numpy()
            digest.update(f"{name}:{arr.dtype}:{arr.shape}\n".encode())
            digest.update(arr.tobytes())
    return digest.hexdigest()


def provenance(root):
    pool = read(root / "candidates.json")
    win = read(root / "winner.json")
    assert sha(root / "candidates.json") == win["pool"]
    rows = []
    for name, expected in pool["hashes"].items():
        assert sha(root / name) == expected
        state = torch.load(root / name, weights_only=True, map_location="cpu")
        net = state["net"]
        assert "estimator.gru.weight_ih_l0" in net
        rows.append(dict(model=name, sha256=expected, schema=state["schema"], winner=name == win["model"],
                         parent=state["parent"], estimator_sha256=subset(net, lambda k: k.startswith("estimator.")),
                         normalizer_sha256=subset(net, lambda k: k.endswith(("scale", "center")))))
    assert len({r["normalizer_sha256"] for r in rows}) == 1
    return rows


def panels(root):
    groups = read(root / "preregistration.json")["groups"]
    f, a, b = [groups[k] for k in ("fixed", "A", "B")]
    tests = [
        ("A13", f + a, ["fixedY baseA", "fixedSuperA", "courseA/pure_00", "courseA/pure_01",
                        "finishA/pure_00", "fixRollA/pure_00"]),
        ("B13", f + b, ["fixedY baseB", "courseA/pure_00 firstB", "superB", "courseB/pure_00",
                        "courseB/pure_01", "fixRollB/pure_00", "fixRollB/pure_01"]),
        ("additional13", f + a, ["fixRollB/pure_00 regB", "lastSuper", "lastPPO/pure_00", "lastPPO/pure_01"]),
        ("all21", f + a + b, ["fixedY baseA baseB", "courseA/pure_00 firstB",
                              "fixRollB/pure_00 regB", "lastPPO/pure_01 regLast"]),
    ]
    out = []
    for name, group, models in tests:
        for model in models:
            data = [r for stage in model.split() for r in read(root / stage / "vehicles.json")
                    if r["um"] in group and not r.get("phase") and not r.get("delay")]
            by = {(r["um"], r["road"]): r for r in data}
            assert len(data) == len(by) == 5 * len(group)
            assert all(not r["controlled"] and r["complete"] for r in data)
            metrics = Counter()
            for u in group:
                for key in ("D", "S05", "S06", "S07", "L"):
                    metrics[key] += by[u, key]["behavior"]
                s, l = by[u, "S06"], by[u, "L"]
                metrics["safe"] += l["safe"]
                metrics["restart"] += l["redrive"] is not None
                metrics["B06"] += s["behavior"] and l["behavior"]
                metrics["active06"] += s["behavior"] and l["behavior"] and s["limit"] is not None
                metrics["J06"] += s["success"] and l["success"]
                metrics["D_false"] += by[u, "D"]["proposal"] is not None
            out.append(dict(panel=name, sources=model, positions=len(group), **metrics))
    return out


def extract(root):
    trace, links = [], []
    prefixes = defaultdict(set)
    for stage in ("H1Y", "H1R", "H2Y", "H2R", "timingY", "timingR"):
        folder = root / stage
        for r in read(folder / "vehicles.json"):
            assert r["complete"] and not r["controlled"]
            prefixes[r["prefix"]].add(r["um"])
            if r["road"] not in ("L", "S06") and r["behavior"]:
                continue
            path = folder / r["record"]["path"]
            assert sha(path) == r["record"]["sha"]
            with np.load(path, allow_pickle=False) as z:
                d = {k: z[k + "_0"] for k in ("est", "active", "proposal", "issued", "wire", "rx", "stop", "labels")}
            h, k = r["hu"], r["zero"]
            n = len(d["active"])
            end = min(n - 1, int(round(r["scored"] / 100)))
            loss = r["loss_s"] if r["road"] == "L" else None
            # Last recorded j for which dispatch would precede loss, not a safe braking deadline.
            last = None if loss is None else int(np.ceil(loss * 20 - 1e-9)) - 2
            tags = defaultdict(list)
            for tag, j in (("HU", h), ("first_limit", r["limit"]), ("proposal", r["proposal"]), ("zero", k),
                           ("last_prior_dispatch_proposal", last)):
                if j is not None:
                    tags[j].append(tag)
            if h is None:
                continue
            on = np.arange(n)
            valid = (on >= h) & (on < end)
            if last is not None:
                valid &= on <= last
            if r["proposal"] is not None:
                valid &= on <= r["proposal"]
            took = np.flatnonzero(valid)
            logits = d["proposal"][:, 0]
            probability = 1 / (1 + np.exp(-logits))
            if len(took):
                tags[int(took[probability[took].argmax()])].append("peak_pstop")
                tags[int(took[d["est"][took, 1].argmax()])].append("peak_recovery")
            if last is not None:
                for j in range(max(h, last - 5), last + 3):
                    tags[j].append("loss_window")
            for j in sorted(tags):
                if not 0 <= j <= end:
                    continue
                assert d["active"][j]
                p = d["est"][j]
                z = d["labels"][j]
                dispatched = j + 1 <= end and d["issued"][j + 1] == j
                new = d["rx"][j, 2:].reshape(4, 5)
                fresh = [(i, round(float(t), 6), round(float(rx), 6)) for i, (_, t, rx, v, f) in enumerate(new) if v and f]
                assert all(t <= rx <= .05*j + 1e-7 for _, t, rx in fresh)
                trace.append(dict(stage=stage, slot=r["slot"], um=r["um"], road=r["road"], events="+".join(tags[j]),
                         j=j, time_s=.05*j, new_packets_id_sample_receive=fresh,
                         recovery_hat=p[1], confidence=p[5], travel_hat_mm=p[2]*154, brake_hat_mm=p[3]*154,
                         margin_hat_mm=p[4]*154, p_stop=probability[j], proposed_stop=d["stop"][j],
                         proposed_ratio=d["proposal"][j, 5], k=j+1 if dispatched else None,
                         sent_at_k_rad_s=d["wire"][j+1, 0] if dispatched else None,
                         recovery_proxy=z[1] if np.isfinite(z[1]) else None, loss_s=loss,
                         min_rear_mm=r["margin_mm"] if r["road"]=="L" else None))
    assert all(len(x) == 1 for x in prefixes.values())
    with Path(__file__).with_name("cars.csv").open() as f:
        cars = {(c["stage"], c["slot"]): c for c in csv.DictReader(f)}
    fields = ("hu limit first_new_after_limit first_normal_k peak_recovery_j at_max_recovery "
              "at_max_distance_mm at_max_M_mm proposal zero at_stop_M_mm loss_s margin_mm confirm "
              "first_break redrive exit recovery outcome C contact_class").split()
    with Path(__file__).with_name("pairs.csv").open() as f:
        for pair in csv.DictReader(f):
            for side in ("short", "long"):
                car = cars[pair["stage"], pair[side]]
                assert pair["um"] == car["um"]
                pair.update({side+"_"+key: car[key] for key in fields})
            links.append(pair)
    return trace, links


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", nargs="?", type=Path, help="omit to check the archive in memory")
    args = parser.parse_args()
    if args.out is None:
        if not __debug__:
            raise RuntimeError("Checks require enabled assertions")
        assert read(args.root / "state.json")["closed"] and not (args.root / "lease").exists()
        receipt = read(Path(__file__).with_name("receipt.json"))
        manifest = args.root / "manifest.json"
        assert sha(manifest) == receipt["closure"]["manifest"]
        for path, spec in read(manifest).items():
            assert sha(args.root / path) == spec["sha"], path
        print("archive OK", flush=True)
    hashes = provenance(args.root)
    training = panels(args.root)
    clock, pairs = extract(args.root)
    for name, data in (("models", hashes), ("common_panels", training), ("failure_clock", clock), ("pair_events", pairs)):
        write(args.out, name, data)
        print(name, len(data))
