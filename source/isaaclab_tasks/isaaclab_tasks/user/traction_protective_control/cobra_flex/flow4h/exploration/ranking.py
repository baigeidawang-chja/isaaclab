"""Frozen comparison rules. Inputs are public geometry and already acquired evidence."""
from dataclasses import dataclass
from math import isfinite
from .memory import track_score, TrackScore

SCALE_M = 1.


def score(R, D, N, U, G):
    if not all(type(x) in (float, int) and isfinite(x) and 0 <= x <= 1
               for x in (R, D, N, U, G)):
        raise ValueError("invalid_normalized_term")
    return 4*R + D + N + U - .5*G


@dataclass(frozen=True)
class Metrics:
    left: TrackScore
    right: TrackScore
    previous: int
    R: float
    D: float
    N: float
    U: float
    G: float
    J: float
    scale_m: float = SCALE_M


def cost(path, road, evidence):
    # Only the straight, parallel observation portion may acquire new records.
    window = path.points[path.segments[-1].start_index][0], path.points[-1][0]
    a, b = (track_score(path, i, evidence, road.wheel_width, window) for i in (0, 1))
    count = len({e.attempt for e in evidence if e.previous
                 and abs(e.center - path.offset) <= 1.e-6})
    terms = ((a.risk+b.risk)/2, min(1., path.extra/SCALE_M), min(count/2., 1.),
             (a.uncertainty+b.uncertainty)/2, (a.gain+b.gain)/2)
    return Metrics(a, b, count, *terms, score(*terms))


@dataclass(frozen=True)
class Option:
    path: object
    reason: str | None
    rank: float | None
    metrics: Metrics | None


def choose(paths, road, evidence, *, method="M", first="L", tried=(), requested=()):
    """Hard gates precede any score. Neither baseline reads risk for ranking."""
    if method not in ("F", "D0", "M") or first not in ("L", "R"):
        raise ValueError("invalid_comparison")
    order = (first, "R" if first == "L" else "L")
    options = []
    visited = set()
    for path in sorted(paths, key=lambda p: ("C", *order).index(p.side)):
        reason = path.reason
        if not reason:
            if path.side not in order or not path.key or path.key in visited:
                reason = "duplicate_geometry"
            elif path.key in tried:
                reason = "already_started"
            elif path.key in requested:
                reason = "already_requested"
        visited.add(path.key)
        metrics = rank = None
        if reason is None:
            if method == "M":
                metrics = cost(path, road, evidence)
                rank = metrics.J
            elif method == "D0":
                rank = path.length
            else:
                rank = float(order.index(path.side))
        options.append(Option(path, reason, rank, metrics))
    legal = [o for o in options if not o.reason]
    pick = min(legal, key=lambda o: (o.rank, order.index(o.path.side)), default=None)
    return pick, tuple(options)
