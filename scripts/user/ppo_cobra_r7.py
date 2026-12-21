"""R7: episode-paired returns, whole-car sequence minibatches, delay-aware PPO."""
import math
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from cobra_r7_config import OPT, ROOT, digest, guard_training, write, key
from cobra_flex.axis_gru import density, noise, load_policy
from cobra_flex.hybrid_gru import WARM
from ppo_cobra_r3 import rewards, credit, horizon, gae, version
from score_cobra_r3 import AXIS

COMPONENTS = "loss restart safe_margin passage progress cost entry confirm sustained strict pair".split()


def sustained(quality, bad):
    if len(quality) < 4000:
        return 0.
    return .5 * quality.mean() + .5 * math.exp(-bad.sum() * .0005 / .10)


def stability(d):
    s = d["score"]
    parts = np.zeros((len(d["rx"]), 4))
    if not s.get("safe") or s["redrive"] is not None or not s["complete"]:
        return parts
    k, n = s["zero"], s["scored"]
    x = d["raw"][:n]
    vel = x[:, 7:10].astype(float)
    speed = np.hypot(vel @ AXIS, vel[:, 1])
    yaw = np.abs(d["extra"][:n, 0]).astype(float)
    wheel = np.abs(x[:, 11:15]).max(1)
    e = np.maximum.reduce([speed / .01, yaw / .05, wheel.astype(float) / .20])
    quality = 1. - np.clip(e - 1., 0., 1.)
    # Match the original threshold comparisons, including their float32 wheel semantics.
    bad = (speed > .01) | (yaw > .05) | (wheel > .20)
    parts[k+10:k+50, 0] = .5 / 40 * quality[(k+10)*100:(k+50)*100].reshape(40, 100).mean(1)
    if s["confirm"] is not None:
        c = round(s["confirm"] / .0005)
        parts[(c-1)//100, 1] = .5
        parts[-1, 2] = sustained(quality[c:], bad[c:])
        if s["behavior"]:
            assert not bad[c:].any() and n - c >= 4000
            parts[-1, 3] = 2.5
    assert 0 <= parts.sum() <= 4.5 + 1e-12
    return parts


def returns(episodes, modified):
    pairs = {}
    rows = []
    for i, d in enumerate(episodes):
        s, case = d["score"], d["case"]
        guard_training(case["um"])
        parts = np.pad(rewards(d), ((0, 0), (0, 5)))
        if modified and case["road"] == "L":
            k = s["zero"]
            if s["safe"] and s["redrive"] is None:
                parts[:, 2] = 0.
                parts[k, 2] = .5
                if s["behavior"]:
                    parts[-1, 2] += np.clip(s["margin_mm"]/25, 0., 1.)
            parts[:, 6:10] = stability(d)
        rows.append(parts)
        if case["road"] in ("S06", "L"):
            u, road, delay, phase = key(case)
            pair = pairs.setdefault((d["version"], u, s["grid"], delay, phase), {})
            assert road not in pair
            pair[road] = i
    assert len(pairs) == 16
    counts = Counter()
    for pair_id, pair in enumerate(pairs.values()):
        assert set(pair) == {"S06", "L"}
        short, long = [episodes[pair[r]]["score"] for r in ("S06", "L")]
        passed = short["behavior"] and short["hu"] is not None and short["limit"] is not None
        protected = long["safe"] and long["redrive"] is None
        bonus = float(passed) * (.5 * protected + 1.5 * long["behavior"])
        counts[bonus] += 1
        for i in pair.values():
            d = episodes[i]
            d["score"]["pair_id"] = pair_id
            valid = np.flatnonzero(d["issued"][:horizon(d)] >= 0)
            if modified and len(valid):
                rows[i][valid[-1], -1] = bonus
    return rows, {str(v): counts[v] for v in (0., .5, 2.)}


def sequences(net, episodes, cfg, out):
    current = version(net)
    for d in episodes:
        d["version"] = current
    old, counts = returns(episodes, False)
    new, _ = returns(episodes, True)
    chosen = old if net.arm == "A" else new
    tapes, detail = [], {}
    for i, (d, parts) in enumerate(zip(episodes, chosen)):
        s = d["score"]
        j, r = credit(d, parts)
        k = j + 1
        s.update(effective=len(j), credited=parts[k].sum(0).tolist(),
                 components=parts.sum(0).tolist(), first_loss_id=None)
        if d["case"]["road"] == "L" and s["lost"]:
            assert horizon(d) == len(d["issued"])
            s["first_loss_id"] = int(j[-1]) if len(j) else None
        detail[f"old{i}"] = old[i]
        detail[f"new{i}"] = new[i]
        if not len(j):
            continue
        assert np.array_equal(d["dispatched_axes"][k], d["proposal"][j, 11:13])
        y = d["proposal"][j]
        x = d["x"][j[0]-WARM+1:j[-1]+1]
        assert len(x) == len(j)+WARM-1 and np.isfinite(x).all()
        adv = gae(r, y[:, 2], 0., OPT["gamma"], OPT["lam"])
        phase = np.zeros(len(j), dtype=int)
        stops = np.flatnonzero(y[:, 3])
        if len(stops):
            phase[stops[0]] = 1
            phase[stops[0]+1:] = 2
        tapes.append((x, y, adv, adv+y[:, 2], phase))
        detail[f"credit{i}"] = np.column_stack((j, k, r, adv, adv+y[:, 2], phase))
    assert len(tapes) >= 2
    with (out/"returns.npz").open("xb") as f:
        np.savez_compressed(f, **detail)
    pad = lambda values: torch.nn.utils.rnn.pad_sequence([torch.as_tensor(v) for v in values], batch_first=True)
    x, y, adv, target, phase = map(pad, zip(*tapes))
    length = torch.tensor([len(t[1]) for t in tapes])
    mask = torch.arange(y.shape[1])[None, :] < length[:, None]
    weight = mask.double()/length[:, None]/len(tapes)
    center = (weight*adv).sum()
    norm = ((adv-center).square()*weight).sum().sqrt()
    assert norm > 0 and abs(weight.sum().item()-1) < 1e-12
    phase_weights = [float(weight[phase == i].sum()) for i in range(3)]
    return (x, y, (adv-center)/(norm+1.e-8), target, mask, weight), phase_weights, counts


def optimizer(net):
    groups = {}
    for name, p in net.named_parameters():
        if p.requires_grad:
            root = name.split(".")[0]
            g = root if root in ("core", "value") else "actor"
            groups.setdefault(g, []).append(p)
    assert set(groups) == {"value", "actor", "core"}
    return torch.optim.Adam([dict(params=params, lr=OPT["lr_"+g], name=g)
                             for g, params in groups.items()], eps=1.e-5)


def mini_batches(lengths, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths))
    # Randomize small length strata, then alternate into equal-size car groups.
    order = sorted(order, key=lambda i: int(lengths[i])//128, reverse=True)
    return [order[::2], order[1::2]]


def update(net, episodes, cfg, out):
    opt = optimizer(net)
    before = version(net)
    halve = False
    if cfg.get("restore"):
        path = ROOT/cfg["restore"]
        assert digest(path) == cfg["restore_sha"]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["version"] == before
        opt.load_state_dict(saved["opt"])
        torch.set_rng_state(saved["rng"])
        halve = saved["halved"]
        if not halve and saved["early"] >= 2:
            for g in opt.param_groups:
                if g["name"] != "value":
                    g["lr"] *= .5
            halve = True
    tapes, mass, pairs = sequences(net, episodes, cfg, out)
    x, y, adv, target, mask, weight = tapes
    initial = {n: p.detach().clone() for n, p in net.named_parameters()}

    def replay(idx):
        valid = mask[idx]
        w = weight[idx][valid]
        w = w/w.sum()
        proposal = y[idx][valid]
        lo, mu, v, axis, _ = net.outputs(x[idx])
        lo, mu, v, axis = (a[:, WARM-1:][valid] for a in (lo, mu, v, axis))
        lp, ent = density(net, lo, mu, axis, proposal[:, 3].bool(), proposal[:, 4], proposal[:, 7])
        return lp-proposal[:, 6], ent, v, w, valid

    with torch.no_grad():
        logdiff, _, value, _, _ = replay(slice(None))
        ratio_err = (logdiff.exp()-1).abs().max().item()
        v_err = (value-y[mask][:, 2]).abs().max().item()
        assert ratio_err < 1.e-7 and v_err < 1.e-8, (ratio_err, v_err)
    epochs = []
    for e in range(OPT["epochs"]):
        steps = []
        for idx in mini_batches(mask.sum(1), [cfg["seed"], cfg["batch"], e, 77]):
            opt.zero_grad(set_to_none=True)
            logdiff, ent, v, w, valid = replay(idx)
            ratio = logdiff.exp()
            a = adv[idx][valid]
            clip = OPT["clip"]
            actor = -w @ torch.minimum(ratio*a, ratio.clamp(1-clip,1+clip)*a)
            critic = w @ F.smooth_l1_loss(v, target[idx][valid], reduction="none")
            noise_ent = [w @ h for h in ent]
            cost = actor + OPT["vf"]*critic - sum(f*h for f,h in zip(OPT["entropy"], noise_ent))
            assert torch.isfinite(cost)
            cost.backward()
            params = [p for p in net.parameters() if p.requires_grad]
            assert all(p.grad is not None for p in params)
            grad = torch.nn.utils.clip_grad_norm_(params, OPT["grad"], error_if_nonfinite=True)
            heads = {k: float(p.grad.norm()) for k,p in net.named_parameters() if p.grad is not None}
            opt.step()
            with torch.no_grad():
                net.logstd.clamp_(math.log(.01), math.log(.10))
                if net.split:
                    net.axis_logstd.clamp_(math.log(.05), math.log(.60))
            steps.append(dict(cars=idx, policy=actor.item(), value=critic.item(), entropy=[h.item() for h in noise_ent],
                              clip=float(w@((ratio-1).abs()>clip).double()), gradient=grad.item(), gradients=heads))
        with torch.no_grad():
            diff, _, _, w, _ = replay(slice(None))
            kl = (w @ (diff.exp()-1.-diff)).item()
            assert math.isfinite(kl)
        epochs.append(dict(steps=steps, kl=kl))
        if kl > OPT["kl"]:
            break
    changes = {k: float((v.detach()-initial[k]).norm()) for k,v in net.named_parameters()}
    assert all(math.isfinite(v) for v in changes.values()) and changes["core.weight_ih_l0"] > 0
    assert all(not v for k,v in changes.items() if k.startswith(("initial.", "estimator.")))
    if net.split:
        assert changes["axis.weight"] > 0
    early = (1 + (saved["early"] if cfg.get("restore") else 0)) if epochs[0]["kl"] > OPT["kl"] else 0
    result = dict(arm=net.arm, batch=cfg["batch"], version=version(net), parent=before,
                  optimizer_steps=sum(len(e["steps"]) for e in epochs), epochs=epochs, halved=halve,
                  rates={g["name"]:g["lr"] for g in opt.param_groups}, changes=changes,
                  sigma=net.logstd.exp().item(), axis_sigma=net.axis_logstd.exp().item() if net.split else None,
                  ratio_error=ratio_err, value_error=v_err, phases=mass, pair_outcomes=pairs, parts=COMPONENTS,
                  effective=int(mask.sum()), stop=int(y[mask][:,3].sum()), credited_cars=len(x),
                  floor=int((y[mask][:,5]==.05).sum()), ceiling=int((y[mask][:,5]==1.).sum()))
    assert result["version"] != before
    torch.save(dict(net=net.state_dict(), schema="4G1R7", arm=net.arm, batch=cfg["batch"],
                    parent=cfg["sha"]), out/"policy.pt")
    torch.save(dict(opt=opt.state_dict(), rng=torch.get_rng_state(), early=early, halved=halve,
                    version=result["version"], noise_seed=[cfg["seed"], cfg["batch"]]), out/"restart.pt")
    assert version(load_policy(out/"policy.pt", net.arm)) == result["version"]
    result.update(sha=digest(out/"policy.pt"), restore_sha=digest(out/"restart.pt"))
    write(out/"credit.json", [d["score"] for d in episodes])
    print("PPO", net.arm, result["batch"], result["effective"], result["optimizer_steps"], flush=True)
    return result
