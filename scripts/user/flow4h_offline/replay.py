"""synthetic_offline. Deterministic inputs, no imported observations or labels."""
from flow4h.authority import Ack, Control, Evidence, Permit, Registry
from flow4h.coordinator import Coordinator, Limits
from flow4h.proposals import Frame

CAR = ("A", "forward", "run1")
CASES = ("expiry", "cancel", "close", "missing_ack")


def feedback(k):
    t = k / 20
    return (0.981, .01) + sum(((v, t, t, 1, 1) for v in (1, 2, 3, 4)), ())


def frame(k, ratio=None, *, scope=CAR, interrupt=False, nav=.2, ref=.2, override=None):
    active = ratio is not None
    proposal = (0.,) * 7 if not active else (0., .1, .2, float(ratio == 0), 0., ratio, -.3)
    return Frame(scope, k, feedback(k), nav, ref, active, active, proposal, override, interrupt)


def receiver(event):
    if event and event.stop and event.replan:
        return Ack(event, event.scope, event.at, event.event_id + "/ack")
    return None


def grant(scope=CAR, start=180, end=184, nonce="once", new="back"):
    v, task, run = scope
    return Permit("test_dispatch", v, task, new, f"{v}/{task}/1/ack", nonce,
                  "reverse", start, end, run)


def evidence(k, scope=CAR):
    return {kind: Evidence(scope, kind, k, k + 1, True) for kind in ("ready", "clear")}


def inputs(k, case="expiry", offset=0, scope=CAR):
    j = k - offset
    stop = j >= 100 and (case != "missing_ack" or j == 100)
    ratio = None if j < 80 else (0. if stop else .6)
    f = frame(k, ratio, scope=scope, interrupt=stop)
    events = {}
    if case != "missing_ack":
        events["reply"] = receiver
    if j >= 161:
        events.update(evidence(k, scope))
    if j > 180:
        events.pop("ready")
    if j == 180:
        events["permit"] = grant(scope, k, k + (12 if case == "close" else 4))
    if 180 <= j <= 183:
        events["p"] = .5 if j == 181 or (case == "close" and j >= 182) else .8
    if (case == "cancel" and j == 181) or (case == "close" and j == 184):
        events["control"] = Control(scope, "back", k, case, "once")
    return f, events


def play(case="expiry", *, end=186, offset=0, scope=CAR, registry=None, limits=Limits(),
         edit=None):
    flow = Coordinator(registry if registry is not None else Registry(), scope, limits)
    rows = []
    for k in range(end + offset + 1):
        f, events = inputs(k, case, offset, scope)
        if k == 103 + offset and case != "missing_ack":
            events["reply"] = rows[100 + offset]["response"]
        if edit:
            f = edit(f, events)
        rows.append(flow.step(f, **events))
    return flow, rows


def action(sent):
    return sent.plan.action if sent else None


def reverses(rows):
    return tuple(r["tick"] for r in rows if r["sent"] and min(r["sent"].wire) < 0)
