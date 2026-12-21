"""Post-decision audit. No result or expected answer is passed back into the planner."""
from dataclasses import asdict
from hashlib import sha256
import json

import replay
from flow4h.exploration.memory import contradictions
from flow4h.exploration.paths import Road
from flow4h.exploration.ranking import cost
from flow4h.risk_marking.adapter import snapshot
from . import expected
from .experiment import simulate
from .upper import Rules
from .world import WORLDS


def encode(value):
    return (json.dumps(value, default=asdict, sort_keys=True, allow_nan=False,
                       ensure_ascii=False, indent=2) + "\n").encode()


def check_starts(t):
    """Reconcile the independent, delivered upper packets against the actual start ledger."""
    m = t.mission
    seen = set()
    illegal = []
    nonces = {r["permit"].nonce for leg in t.legs for r in leg.rows if r["permit"]}
    tasks = {m.origin[1]} | {r["permit"].task for leg in t.legs for r in leg.rows if r["permit"]}
    for tick, req, grant in m.starts:
        related = [(k, msg) for k, msg in t.receipts if msg.request == req and k <= tick
                   and msg.scope == req.scope and msg.goal == req.goal and msg.source == "test_upper"]
        approved = [k for k, msg in related if msg.kind == "approve" and msg.grant == grant
                    and req.at < msg.at <= k < tick and grant.start <= k < grant.end]
        began = any(k == tick == msg.at and msg.grant == grant and msg.kind == "start"
                    for k, msg in related)
        cancelled = any(msg.kind == "cancel" for _, msg in related)
        confirmed = {r["evidence"] for r in m.log if r["kind"] == "confirmation"
                     and r["task"] == req.scope[1] and r["tick"] <= req.at}
        allowed = any(now == req.at and o.path.key == req.key and o.path.side == req.side
                      and o.reason is None for now, options, _ in m.decisions for o in options)
        if not (approved and began and not cancelled and allowed and req in m.requests
                and req.key not in seen and grant.request == req and req.goal == m.goal
                and req.scope[0] == m.origin[0] and req.version == m.target.version
                and grant.source == "test_dispatch" and grant.start <= tick < grant.end
                and grant.task not in tasks and grant.nonce not in nonces
                and confirmed == {"exit", "stopped", "back_closed"}):
            illegal.append(tick)
        nonces.add(grant.nonce)
        tasks.add(grant.task)
        seen.add(req.key)
    return illegal


def trajectory(leg):
    steps = [asdict(snapshot(leg.rows[i])) for i in (0, 79, 80, 100, 101, 180, 181, 182, 183, 184)
             if i < len(leg.rows)]
    a = leg.journal.view()["attempts"][0]
    s = a["sections"][-1]
    return dict(task=leg.scope, route=leg.route, base_tick=leg.base, ticks=len(leg.rows),
                first_sample=leg.base, local_reverse_ticks=replay.reverses(leg.rows),
                local_control=steps, local_m3_calls=leg.m3, evidence=s["evidence"],
                passage=s["passage"], end=a["ended"], physical=a["physical"],
                journal_sha256=sha256(leg.journal.dumps().encode()).hexdigest())


def measure(t, label, method, road, table, traces):
    m = t.mission
    illegal = check_starts(t)
    overflow = max(0, len(m.starts)-2)
    if illegal or overflow or t.errors or not m.terminal:
        raise AssertionError((label, method, illegal, overflow, t.errors, m.state))
    rounds = []
    exposure = 0
    extra = 0.
    for tick, options, evidence in m.decisions:
        accepted = next((r for r in m.requests if r.at == tick and r.key), None)
        started = next((k for k, r, _ in m.starts if r == accepted), None)
        rejects = {o.path.side: o.reason for o in options if o.reason}
        rounds.append(dict(tick=tick, including_reference=len(options), side_candidates=len(options)-1,
                           eligible=len(options)-len(rejects), rejected=rejects,
                           selected=accepted.side if accepted else None))
        for o in options:
            p = o.path
            selected = accepted is not None and accepted.key == p.key and accepted.side == p.side
            # F and D0 have already run. Their diagnostics cannot affect the choice.
            # C is a 1-D reference. A lateral score for it would misdescribe the original alert.
            stats = cost(p, road, evidence) if p.wheels and p.side != "C" else None
            center = [q for q in t.queries if q["task"] == m.origin[1] and q["tick"] <= tick]
            if o.metrics and o.metrics != stats:
                raise AssertionError("score changed during audit")
            if selected and started is not None:
                exposure += int(stats.R > 0.)
                extra += p.extra
            geometry = None
            if p.points:
                data = asdict(p)
                geometry = sha256(encode(data)).hexdigest()
                table["geometries"].setdefault(geometry, data)
            table["rows"].append(dict(case=label, method=method, tick=tick, side=p.side,
                offset_m=p.offset, geometry=geometry, key=p.key, reason=o.reason,
                length_m=p.length if p.points else None, extra_m=p.extra if p.points else None,
                min_clearance_m=p.margin, first_reject_s=p.first_reject_s, selected=selected,
                rank_used=o.rank, used_J=o.metrics is not None, audit=stats,
                reference_1d=center[-1] if center and p.side == "C" else None,
                available_attempts=[e.attempt for e in evidence]))
    events = m.log
    def times(kind):
        return [x["tick"] for x in events if x["kind"] == kind]
    starts = [k for k, _, _ in m.starts]
    order = "".join(r.side for _, r, _ in m.starts)
    new = [leg.base for leg in t.legs[1:] if leg.rows]
    changed = [leg.base+79 for leg in t.legs[1:] if len(leg.rows) > 79]
    clashes = list(contradictions(t.evidence))
    row = dict(case=label, method=method, first=m.first, snapshot=t.initial, rounds=rounds,
               suggestions=times("request_shift_and_approach"), approvals=times("approved"),
               starts=starts, actual_starts=len(starts), order=order, arrivals=times("ENTER"),
               prior_alert_reentries=exposure, planned_extra_m=extra, first_new_samples=new,
               first_discriminating_samples=changed, pass_at=times("pass_confirmed"),
               goal_requested_at=times("request_goal"), goal_completed_at=times("goal_confirmed"),
               new_goal_task=m.goal_task, terminal=m.state, reason=m.reason, end_tick=m.now,
               replan_at=times("request_replan"), over_budget=overflow, unauthorized=len(illegal),
               physical="NOT_EVALUATED", conflicts_after_replay=len(clashes), isolated=t.isolated)
    traces.append(dict(case=label, method=method, steps=events, requests=m.requests, receipts=t.receipts,
                       starts=m.starts, legs=[trajectory(a) for a in t.legs], queries=t.queries,
                       evidence=t.evidence, cross_journal_conflicts=clashes, isolated=t.isolated,
                       observations=[r for r in t.frames if r[3] is not None]))
    return row


def compare():
    table = dict(rows=[], geometries={}, units="m, rad, global 20 Hz tick",
                 wheels=["FL", "FR", "RL", "RR"], default_road=Road())
    paired, traces, variants = [], [], []
    forks = {}
    for name, orders in expected.ORDER.items():
        signatures = set()
        for method, order in zip(("F", "D0", "M"), orders):
            t = simulate(WORLDS[name], method)
            signatures.add(t.initial)
            row = measure(t, name, method, Road(), table, traces)
            if row["order"] != order or (row["terminal"] == "DONE") != (name != "E5"):
                raise AssertionError((name, method, row))
            if name in ("E3", "E4"):
                leg = t.legs[1]
                if name == "E3":
                    forks[method] = t.frames, leg.rows
                else:
                    frames, rows = forks.pop(method)
                    marker = next(i for i, (a, b) in enumerate(zip(frames, t.frames)) if a != b)
                    control = leg.base + next(i for i, (a, b) in enumerate(zip(rows, leg.rows)) if a != b)
                    if (marker, control) != (expected.SIDE[-1], expected.SIDE[-1]+1):
                        raise AssertionError((method, marker, control))
                    forks[method] = dict(first_marker=marker, first_old_control=control,
                                         E3=frames[marker], E4=t.frames[marker])
            paired.append(row)
        if len(signatures) != 1:
            raise AssertionError("unequal public initial conditions")
    checks = [("E1", "E1", Rules()), ("E2", "E2", Rules()),
              ("E7_mid", "E4", Rules(road=Road(lateral=(-.4, .291)))),
              ("E7_stale", "E4", Rules(fault="stale_pose")),
              ("E8_no_exit", "E3", Rules(confirmations=("stopped", "back_closed")))]
    checks += [("E9_"+fault, "E3", Rules(fault=fault)) for fault in
               ("cancel_start", "cancel_after", "expired", "duplicate", "foreign", "deny")]
    checks += [("E10_"+name, name, Rules()) for name in ("E3", "E4")]
    for label, name, rules in checks:
        mirror = label.startswith("E10_")
        t = simulate(WORLDS[name], first="R" if mirror else "L", flip=mirror, rules=rules)
        variants.append(measure(t, label, "M", rules.road, table, traces))
    return dict(paired=paired, variants=variants, forks=forks), table, traces
