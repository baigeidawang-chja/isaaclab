"""Straight-path geometry for synthetic_offline observations in metres."""
from dataclasses import dataclass
import math

B = 0.154


@dataclass(frozen=True)
class Bounds:
    """Absolute error bounds. Only rho is dimensionless."""
    front_m: float
    rho: float
    geom_m: float
    sync_m: float
    source: str
    includes_geometry: bool = False


def _number(value):
    if type(value) in (float, int):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError("invalid_number")


def project(s, *, reference="front", offset_m=None, offset_source=None,
            straight=True, unit="m"):
    """Convert a known reference to the front projection on the same path."""
    if unit != "m":
        raise ValueError("wrong_unit")
    if straight is not True:
        raise ValueError("invalid_geometry")
    s = _number(s)
    if reference == "front":
        if offset_m is not None or offset_source is not None:
            raise ValueError("unexpected_offset")
        return s
    if reference != "body":
        raise ValueError("unknown_reference")
    if offset_m is None or not isinstance(offset_source, str) or not offset_source.strip():
        raise ValueError("missing_offset_basis")
    return _number(s + _number(offset_m))


def estimate(front_m, rho, *, bounds=None):
    """One time-aligned pair. The caller selects the forward anomaly episode."""
    displacement = _number(rho)
    if not 0 <= displacement <= 1.6:
        raise ValueError("rho_out_of_domain")
    point = _number(front_m) - B * displacement
    if bounds is None:
        return point, None
    if (not isinstance(bounds, Bounds) or type(bounds.includes_geometry) is not bool
            or not isinstance(bounds.source, str) or not bounds.source.strip()):
        raise ValueError("invalid_error_basis")
    front, ratio, geometry, sync = map(
        _number, (bounds.front_m, bounds.rho, bounds.geom_m, bounds.sync_m))
    if min(front, ratio, geometry, sync) < 0:
        raise ValueError("negative_error_bound")
    error = front + B * ratio + (0. if bounds.includes_geometry else geometry) + sync
    return point, (_number(point - error), _number(point + error))


def cover(intervals, lo, hi):
    """Clip half-open segments to [lo, hi), then return their union and its gaps."""
    lo, hi = _number(lo), _number(hi)
    if lo >= hi:
        raise ValueError("invalid_query")
    clipped = []
    for span in intervals:
        if not isinstance(span, (tuple, list)) or len(span) != 2:
            raise ValueError("invalid_segment")
        start, end = map(_number, span)
        if start > end:
            raise ValueError("reversed_segment")
        a, b = max(lo, start), min(hi, end)
        if a < b:
            clipped.append((a, b))

    union, gaps = [], []
    cursor = lo
    for a, b in sorted(clipped):
        if a > cursor:
            gaps.append((cursor, a))
        if union and a <= cursor:
            union[-1] = (union[-1][0], max(cursor, b))
        else:
            union.append((a, b))
        cursor = max(cursor, b)
    if cursor < hi:
        gaps.append((cursor, hi))
    return tuple(union), tuple(gaps)
