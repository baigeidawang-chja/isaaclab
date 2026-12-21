"""Only already-visible 4H-2A evidence with an explicit, independent wheel survey."""
from dataclasses import dataclass
from math import hypot, isfinite

from ..risk_marking.events import Route
from ..risk_marking.geometry import cover


@dataclass(frozen=True)
class Survey:
    scope: tuple  # vehicle, original task generation, run
    route: Route
    target: Route
    base: int  # local step zero in the shared clock
    measured: int
    arrived: int
    window: tuple  # local s interval actually surveyed on the parallel portion
    centers: tuple  # projected left/right wheel tracks in target l, not a rho estimate
    width: float
    ds: float  # s_target = s_local + ds
    error: float
    source: str
    mapping: str
    reference: str = "wheel_centers"
    straight: bool = True


@dataclass(frozen=True)
class Patch:
    span: tuple
    lateral: tuple
    kind: str
    refs: tuple


@dataclass(frozen=True)
class Evidence:
    attempt: str
    previous: bool
    center: float
    patches: tuple
    refs: tuple
    inferred: tuple
    revision: int
    survey: Survey
    conflict: bool
    passage: str
    states: tuple


def _finite(x):
    return type(x) in (float, int) and isfinite(x)


def read(journal, survey, target, vehicle, now, round_start):
    """Project a single approach journal. No transform implies no cross-path evidence."""
    if type(survey) is not Survey:
        raise ValueError("no_lateral_survey")
    m = survey
    if (type(m.scope) is not tuple or len(m.scope) != 3 or m.scope[0] != vehicle
            or type(target) is not Route or m.target != target or type(m.route) is not Route):
        raise ValueError("foreign_domain")
    if any(getattr(m.route, f) != getattr(target, f)
           for f in ("frame", "version", "direction", "conditions")):
        raise ValueError("incomparable_route")
    if (m.source != "synthetic_wheel_survey" or m.reference != "wheel_centers"
            or m.mapping != "surveyed_translation" or m.straight is not True):
        raise ValueError("unverified_mapping")
    if (not all(type(k) is int for k in (m.base, m.measured, m.arrived, now, round_start))
            or not m.base <= m.measured <= m.arrived <= now):
        raise ValueError("survey_time")
    if (type(m.centers) is not tuple or len(m.centers) != 2 or type(m.window) is not tuple
            or len(m.window) != 2 or not all(_finite(v) for v in (*m.centers, *m.window,
                                                                  m.ds, m.width, m.error))
            or m.centers[0] <= m.centers[1] or m.width <= 0 or m.error < 0):
        raise ValueError("invalid_survey")
    lo, hi = m.window
    if lo >= hi:
        raise ValueError("invalid_window")
    # Use the actual immutable public query for both spatial coverage and alerts.
    cut = (now - m.base) / 20
    q = journal.query(vehicle, m.route, lo, hi, as_of=cut)
    attempts = journal.view(cut)["attempts"]
    if (len(attempts) != 1 or tuple(attempts[0]["scope"]) != m.scope
            or q["attempts"] != 1 or not q["observed_m"]):
        raise ValueError("no_matched_track")
    attempt = attempts[0]["attempt_id"]
    if any(ref["attempt"] != attempt for ref in q["references"]):
        raise ValueError("foreign_attempt")
    # Do not extrapolate a lateral measurement into the inferred entry interval.
    refs = tuple(sorted({r for h in q["hints"] for r in h["events"]}))
    warn = any(h["protection"] or h["evidence"] in ("CONFLICT_REVIEW", "PENDING")
               for h in q["hints"])
    patches = []
    for l in m.centers:
        a, b = l - m.width/2, l + m.width/2
        for x, y in q["observed_m"]:
            span = x + m.ds, y + m.ds
            patches.append(Patch(span, (a, b), "observed", (attempt,)))
            if q["conflicts"] or m.error:
                e = m.error
                patches.append(Patch((span[0]-e, span[1]+e), (a-e, b+e), "uncertain",
                                     (attempt, *refs)))
        if warn:
            for x, y in q["anomaly_m"]:
                patches.append(Patch((x + m.ds, y + m.ds), (a, b), "risk", (attempt, *refs)))
    # Preserve separately the one-dimensional inference outside the surveyed wheel span.
    # It carries no lateral footprint, so it can never contribute to a risk overlap.
    estimates = []
    for hint in q["hints"]:
        entry = hint["entry"]
        if entry and entry["point_m"] < entry["front_m"]:
            extra = journal.query(vehicle, m.route, entry["point_m"], entry["front_m"], as_of=cut)
            estimates.extend(extra["inferred_m"])
    return Evidence(attempt, m.base < round_start, sum(m.centers)/2, tuple(patches), refs,
                    tuple(sorted(set(estimates))), q["revision"], m, bool(q["conflicts"]),
                    q["references"][-1]["passage"], tuple(h["evidence"] for h in q["hints"]))


def contradictions(evidence):
    """Return the two IDs and the measured intersection of each cross-journal conflict."""
    for alert in evidence:
        for passed in evidence:
            if (passed.attempt == alert.attempt or passed.survey.target != alert.survey.target
                    or passed.survey.scope[0] != alert.survey.scope[0]
                    or passed.passage not in ("NORMAL_ONCE", "ANOMALY_PASSED")):
                continue
            for a in alert.patches:
                if a.kind != "risk":
                    continue
                for b in passed.patches:
                    if b.kind != "observed":
                        continue
                    s = max(a.span[0], b.span[0]), min(a.span[1], b.span[1])
                    l = max(a.lateral[0], b.lateral[0]), min(a.lateral[1], b.lateral[1])
                    if s[0] < s[1] and l[0] < l[1]:
                        yield Patch(s, l, "uncertain", (alert.attempt, passed.attempt))


def _clip(u, v, s, lateral=None):
    """Linear wheel-center segment, clipped in its own [0,1] length parameter."""
    low, high = 0., 1.
    for i, span in enumerate((s, lateral)):
        if span is None:
            continue
        d = v[i]-u[i]
        if d == 0:
            if not span[0] <= u[i] < span[1]:
                return None
        else:
            a, b = (span[0]-u[i])/d, (span[1]-u[i])/d
            low, high = max(low, min(a, b)), min(high, max(a, b))
    return (low, high) if low < high else None


def _measure(intervals):
    return sum(b-a for a, b in cover(intervals, 0., 1.)[0])


@dataclass(frozen=True)
class TrackScore:
    risk: float
    coverage: float
    unknown: float
    uncertainty: float
    gain: float
    evidence_ids: tuple
    status: str


def track_score(path, side, evidence, width, window):
    """Length-weighted front+rear, union before adding length, separately per side."""
    total = risk = known = unsure = gain = 0.
    ids = set()
    conflict = False
    clashes = tuple(contradictions(evidence))
    for axle in (side, side+2):
        line = [w[axle] for w in path.wheels]
        for u, v in zip(line, line[1:]):
            length = hypot(v[0]-u[0], v[1]-u[1])
            total += length
            pieces = {"risk": [], "observed": [], "uncertain": []}
            for item in evidence:
                for patch in item.patches:
                    a, b = patch.lateral
                    part = _clip(u, v, patch.span, (a-width/2, b+width/2))
                    if part:
                        pieces[patch.kind].append(part)
                        ids.update(patch.refs)
            for patch in clashes:
                a, b = patch.lateral
                part = _clip(u, v, patch.span, (a-width/2, b+width/2))
                if part:
                    pieces["uncertain"].append(part)
                    ids.update(patch.refs)
                    conflict = True
            risk += length * _measure(pieces["risk"])
            known += length * _measure(pieces["observed"])
            unsure += length * _measure(pieces["uncertain"])
            visible = _clip(u, v, window)
            if visible:
                _, gaps = cover(pieces["observed"], *visible)
                gain += length * sum(b-a for a, b in gaps)
    if not total:
        raise ValueError("no_planned_wheel_track")
    status = "UNKNOWN" if known == 0 else "OBSERVATIONS"
    if conflict or any(e.conflict and e.attempt in ids for e in evidence):
        status = "CONFLICT_REVIEW"
    return TrackScore(risk/total, known/total, max(0., 1.-known/total), unsure/total,
                      gain/total, tuple(sorted(ids)), status)
