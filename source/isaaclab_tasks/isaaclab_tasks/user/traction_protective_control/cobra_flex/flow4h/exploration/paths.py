"""Public, straight-corridor synthetic geometry in m, rad and integer control ticks.

Candidate coordinates are suggestions only. A quintic shift ends at zero heading
and curvature. The last station is a probe limit, never a predicted terrain exit.
"""
from dataclasses import dataclass
from math import atan, cos, fsum, hypot, isfinite, sin, sqrt


@dataclass(frozen=True, slots=True)
class Pose:
    s: float
    l: float
    at: int
    end: int
    version: str = "v1"
    reference: str = "axle_midpoint"
    yaw: float = 0.
    source: str = "synthetic_pose"


@dataclass(frozen=True, slots=True)
class Road:
    """Independent fixture dimensions. No inference of body width from wheel track."""
    version: str = "v1"
    lateral: tuple[float, float] = (-.40, .40)
    longitudinal: tuple[float, float] = (-.30, 2.30)
    offsets: tuple[float, float] = (.17, -.17)
    forbidden: tuple = ()  # closed (s_min, s_max, l_min, l_max) rectangles
    front: float = .12
    rear: float = .11
    half_width: float = .10
    track: float = .14
    wheel_width: float = .02
    wheel_half_length: float = .03
    wheelbase: float = .154
    margin: float = .02
    max_curvature: float = 1.5
    max_heading: float = .52
    source: str = "synthetic_geometry"


@dataclass(frozen=True, slots=True)
class Segment:
    name: str
    start_index: int
    end_index: int
    length: float
    margin: float


@dataclass(frozen=True, slots=True)
class Candidate:
    side: str
    offset: float | None
    key: str  # destination identity, independent of approach name and starting l
    reason: str | None
    length: float = 0.
    extra: float = 0.
    margin: float | None = None
    points: tuple = ()   # axle midpoint (s,l,yaw)
    wheels: tuple = ()   # four (s,l) pairs per station, FL FR RL RR
    segments: tuple = ()
    first_reject_s: float | None = None
    curvature_bound: float | None = None


_SHIFT = 1.20
_STEP = .025
_PARTS = (("shift", 0, 48), ("parallel", 48, 54), ("approach", 54, 80))


def _finite(n):
    return type(n) in (float, int) and isfinite(n)


def _numbers(values, count):
    return type(values) is tuple and len(values) == count and all(_finite(v) for v in values)


def _invalid(p, road, now):
    if type(p) is not Pose or p.source != "synthetic_pose":
        return "missing_pose"
    if (any(type(t) is not int or t < 0 for t in (p.at, p.end, now))
            or not p.at <= now < p.end):
        return "stale_pose"
    if p.reference != "axle_midpoint":
        return "unknown_reference"
    if not all(_finite(v) for v in (p.s, p.l, p.yaw)) or p.yaw != 0.:
        return "invalid_pose_or_nonparallel"
    if type(road) is not Road or road.source != "synthetic_geometry":
        return "missing_geometry"
    if not isinstance(road.version, str) or not road.version.strip() or p.version != road.version:
        return "version_mismatch"
    for interval in (road.lateral, road.longitudinal):
        if not _numbers(interval, 2) or interval[0] >= interval[1]:
            return "invalid_boundary"
    if type(road.forbidden) is not tuple or any(
            not _numbers(rect, 4) or rect[0] >= rect[1] or rect[2] >= rect[3]
            for rect in road.forbidden):
        return "invalid_exclusion"
    dims = (road.front, road.rear, road.half_width, road.track, road.wheel_width,
            road.wheel_half_length, road.wheelbase, road.max_curvature, road.max_heading)
    if (not all(_finite(v) and v > 0 for v in dims)
            or not _finite(road.margin) or road.margin < 0):
        return "invalid_dimensions"
    if not _numbers(road.offsets, 2):
        return "missing_offsets"
    return None


def _station(pose, target, d):
    if d >= _SHIFT:
        return pose.s + d, target, 0.
    u = d / _SHIFT
    delta = target - pose.l
    ramp = u**3 * (10. + u * (-15. + 6.*u))
    slope = delta * 30. * u**2 * (1. - u)**2 / _SHIFT
    return pose.s + d, pose.l + delta*ramp, atan(slope)


def _axles(road):
    return tuple((x * road.wheelbase / 2, y * road.track / 2)
                 for x in (1., -1.) for y in (1., -1.))


def _wheels(point, centers):
    s, l, yaw = point
    c, h = cos(yaw), sin(yaw)
    return tuple((s + x*c - y*h, l + x*h + y*c) for x, y in centers)


def _footprints(road, centers):
    """Body and four independent wheel rectangles, relative to the axle midpoint."""
    yield "body", -road.rear, road.front, -road.half_width, road.half_width
    dx, dy = road.wheel_half_length, road.wheel_width / 2
    for name, (x, y) in zip(("FL", "FR", "RL", "RR"), centers):
        yield "wheel_" + name, x - dx, x + dx, y - dy, y + dy


def _clearance(road, shapes, a, b, yaw_mid, angle_bound):
    """Conservative swept box over [a.s,b.s], including all unsampled rotations.

    Centre s and l are monotone on each cell. The Euclidean motion of a corner
    due to rotation is at most its radius times the maximum yaw change from
    mid-cell. Axis-aligned bounds may reject more space than the true sweep.
    """
    c, h = cos(yaw_mid), sin(yaw_mid)
    low, high = sorted((a[1], b[1]))
    gap, reason = float("inf"), None
    for part, x0, x1, y0, y1 in shapes:
        pad = road.margin + hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1))) * angle_bound
        # cos(atan(slope)) >= 0; account for both signs of sin(yaw_mid).
        s0 = a[0] + x0*c - max(y0*h, y1*h) - pad
        s1 = b[0] + x1*c - min(y0*h, y1*h) + pad
        l0 = low + y0*c + min(x0*h, x1*h) - pad
        l1 = high + y1*c + max(x0*h, x1*h) + pad
        edge = min(s0 - road.longitudinal[0], road.longitudinal[1] - s1,
                   l0 - road.lateral[0], road.lateral[1] - l1)
        if edge < gap:
            gap, reason = edge, part + "_boundary"
        for start, stop, left, right in road.forbidden:
            separation = max(start - s1, s0 - stop, left - l1, l0 - right)
            if separation < gap:
                gap, reason = separation, part + "_forbidden"
    return gap, reason if gap <= 0 else None


def _candidate(pose, road, side, target, key, reason):
    delta = abs(target - pose.l)
    # max q' = 15/8, max |q''| = 10/sqrt(3). Both |dyaw/ds| and
    # geometric curvature are bounded by |d²l/ds²| in the shift.
    bound = delta * (10. / sqrt(3.)) / _SHIFT**2
    if not reason and bound > road.max_curvature:
        reason = "curvature_bound"
    if not reason and atan(delta * 1.875 / _SHIFT) > road.max_heading:
        reason = "heading_bound"
    first = pose.s if reason else None
    points = tuple(_station(pose, target, i * _STEP) for i in range(81))
    centers = _axles(road)
    wheels = tuple(_wheels(point, centers) for point in points)
    shapes = tuple(_footprints(road, centers))
    parts = []
    for name, start, end in _PARTS:
        lengths, margins = [], []
        for i in range(start, end):
            a, b = points[i], points[i + 1]
            yaw_mid = _station(pose, target, (i + .5)*_STEP)[2]
            error = bound * _STEP / 2 if name == "shift" else 0.
            gap, issue = _clearance(road, shapes, a, b, yaw_mid, error)
            if issue and reason is None:
                reason, first = issue, a[0]
            lengths.append(hypot(b[0] - a[0], b[1] - a[1]))
            margins.append(gap)
        parts.append(Segment(name, start, end, fsum(lengths), min(margins)))
    length = fsum(segment.length for segment in parts)
    return Candidate(side, target, key, reason, length, max(0., length - 2.),
                     min(segment.margin for segment in parts), points, wheels,
                     tuple(parts), first, bound)


def generate(pose, road, now):
    """Return C as a goal reference and L/R proposals, including hard rejections."""
    error = _invalid(pose, road, now)
    if error:
        return tuple(Candidate(side, None, "", error) for side in ("C", "L", "R"))
    keys = set()
    paths = []
    for side, target in zip(("C", "L", "R"), (0., *road.offsets)):
        # Public destination grid, one micrometre. Names cannot create new geometry.
        key = f"{road.version}:{round((pose.s + 2.)*1e6)}:{round(target*1e6)}"
        if side == "C":
            reason = "reference_only"
        elif key in keys:
            reason = "duplicate_geometry"
        elif (side == "L") != (target > 0):
            reason = "wrong_offset_side"
        else:
            reason = None
        keys.add(key)
        paths.append(_candidate(pose, road, side, target, key, reason))
    return tuple(paths)
