"""Synthetic protocol loop. Ground truth is resolved only by world.feedback()."""
from dataclasses import dataclass, replace
from hashlib import sha256

from flow4h.authority import Registry
from flow4h.exploration.memory import Survey, read
from flow4h.exploration.mission import Mission
from flow4h.risk_marking.events import Route, encode
from risk4h2a.fixtures import collect
from .approach import Approach
from .upper import Upper, Rules


CENTER = Route("ramp", "slope_local", "v1", "up", "straight_test")
NAV = ("A", "nav0", "run")
GOAL = "inspection"


def domain(side, version="v1"):
    return replace(CENTER, path="ramp/" + side, lane=side, version=version)


def digest(obj):
    return sha256(encode(obj).encode()).hexdigest()


def survey(scope, route, base, *, centers, frame=CENTER):
    return Survey(scope, route, frame, base, base+100, base+101, (1.477, 1.6387),
                  centers, .020, 0., .003, "synthetic_wheel_survey", "surveyed_translation")


def earlier(kind):
    """A prior 4H-0 protective episode and its real 4H-2A side journal."""
    if kind == "none":
        return None
    route = domain("L", "v0" if kind == "wrong_version" else "v1")
    scope = ("A", "past_left", "past_run")
    journal, trace = collect("close", scope=scope, route=route)
    if trace.errors:
        raise AssertionError(trace.errors)
    # Independent fixture measurement, not a lateral projection of rho.
    return journal, survey(scope, route, -200, centers=(.24, .10))


@dataclass
class Trial:
    mission: Mission
    legs: list
    frames: list
    evidence: list
    isolated: list
    queries: list
    errors: list
    initial: str
    receipts: list


def query_leg(leg, now):
    cutoff = (now-leg.base)/20
    q = leg.journal.query(leg.scope[0], leg.route, 1.35, 2., as_of=cutoff)
    return dict(task=leg.scope[1], local_to_global=leg.base, tick=now,
                route=leg.route.path, status=q["status"], revision=q["revision"],
                observed=q["observed_m"], anomaly=q["anomaly_m"], inferred=q["inferred_m"],
                ids=[r for h in q["hints"] for r in h["events"]])


def simulate(world, method="M", first="L", rules=Rules(), *, flip=False, upper_type=Upper,
             switch="on", stop_before_start=False, withhold_journal=False):
    """No score, case name, switch of hidden terrain or future packet goes into Mission."""
    if switch not in ("on", "off", "fault"):
        raise ValueError("unknown_observer_switch")
    authority = upper_type(rules)
    registry = Registry()
    m = Mission(NAV, GOAL, CENTER, method=method, first=first, reverse_input=flip)
    leg = Approach(NAV, CENTER, 0, registry, world.initial)
    legs = [leg]
    frames, evidence, isolated, queries, errors = [], [], [], [], []
    prior = earlier(world.historical)
    if prior:
        try:
            evidence.append(read(*prior, CENTER, NAV[0], 0, 0))
        except ValueError as exc:
            isolated.append(str(exc))
    initial = digest([repr(rules), repr(evidence), repr(isolated), NAV, GOAL, first])
    receipts = []
    side = "C"
    for now in range(850):  # guard against a test driver regression only
        # An upper-layer termination cannot truncate an existing original replay.
        # Finish its post-cancellation/expiry tail without consulting the selector.
        if m.terminal and side == "C" and not leg.done:
            view = leg.step(now)
            if leg.errors:
                raise AssertionError(leg.errors[0])
            frames.append((now, side, view.state, None, m.state, len(m.starts)))
            if leg.done:
                queries.append(query_leg(leg, now))
            continue
        if m.terminal or (switch != "on" and leg.done):
            break
        site = authority.site(m, now)
        messages = authority.events(m, now) if switch == "on" else ()
        if switch in ("on", "fault"):
            if stop_before_start and any(msg.kind == "start" for msg in messages):
                break
            receipts.extend((now, msg) for msg in messages)
            m.begin(now, site, messages)
            if m.terminal:
                frames.append((now, side, None, None, m.state, len(m.starts)))
                break
            if m.state == "OBSERVE" and m.scope != leg.scope:
                # No old queue or nonce crosses this boundary. A new local sensor clock starts.
                side = m.plan.side
                authority.level = m.plan.offset
                leg = Approach(m.scope, domain(side), now, registry)
                legs.append(leg)
        view = None
        marker = None
        if not leg.done:
            k = now-leg.base
            exploring = side != "C" or world.initial == "probe"
            answer = None
            if exploring and k == 79:
                signed_start = any(g.task == leg.scope[1] and at < now for at, _, g in m.starts)
                answer = world.feedback(side, k, signed_start)
            view = leg.step(now, blocked=answer)
            if leg.errors:
                raise AssertionError(leg.errors[0])
            if k == 79:
                # Local arrival visible only after the coordinator and observer have run.
                marker = leg.journal.view()["attempts"][0]["sections"][0]["evidence"]
            if leg.done:
                queries.append(query_leg(leg, now))
                if side != "C" and k >= 101:
                    # Independent synthetic lateral readings, only on completed parallel segments.
                    measured = {"L": (.24, .10), "R": (-.10, -.24)}[side]
                    mapping = survey(leg.scope, leg.route, leg.base, centers=measured)
                    evidence.append(read(leg.journal, mapping, CENTER, NAV[0], now, 0))
        elif m.state == "PASS" and m.pass_received:
            leg.confirm(now)
            if side != "C":
                # Refresh only this attempt after the independent result, never a past decision.
                evidence[-1] = read(leg.journal, evidence[-1].survey, CENTER, NAV[0], now, 0)
            queries.append(query_leg(leg, now))
        if switch != "off":
            permit = leg.rows[-1]["permit"]
            try:
                # A failed post-control read drops this observation, never a control tick.
                if switch == "fault" and view is not None and view.tick in (100, 180):
                    raise RuntimeError("synthetic_exploration_failure")
                m.finish(site, view=view, journal=None if withhold_journal else leg.journal,
                         route=leg.route,
                         evidence=tuple(evidence), back_nonce=permit.nonce if permit else None)
            except RuntimeError as exc:
                if switch != "fault":
                    raise
                errors.append((now, str(exc)))
        frames.append((now, side, view.state if view else None, marker, m.state, len(m.starts)))
    else:
        raise AssertionError("unterminated exploration")
    return Trial(m, legs, frames, evidence, isolated, queries, errors, initial, receipts)
