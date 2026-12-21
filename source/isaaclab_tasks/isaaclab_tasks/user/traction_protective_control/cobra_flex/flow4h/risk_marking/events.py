"""Typed input and append-only journal. Times are seconds, distances are metres."""
from dataclasses import asdict, dataclass
import json
import math

from .adapter import ControlView
from .geometry import Bounds

EST = ("anomaly", "recovered", "rho", "brake_B", "margin_B", "confidence",
       "running_peak_B", "movement_B")
SCOPE = tuple[str, str, str]  # vehicle, original forward generation, run


@dataclass(frozen=True, slots=True)
class Route:
    path: str
    frame: str
    version: str
    direction: str
    conditions: str
    lane: str = "center"

    def __post_init__(self):
        if not all(isinstance(v, str) and v.strip() for v in asdict(self).values()):
            raise ValueError("incomplete_route")


@dataclass(frozen=True, slots=True)
class Message:
    scope: SCOPE
    uid: str
    at: float
    arrived: float


@dataclass(frozen=True, slots=True)
class Start(Message):
    route: Route
    source: str = "synthetic_dispatch"


@dataclass(frozen=True, slots=True)
class Rebase(Message):
    """Explicit change of coordinate domain within this approach."""
    route: Route
    source: str = "synthetic_dispatch"


@dataclass(frozen=True, slots=True)
class Location(Message):
    route: Route
    s: float | None
    valid: bool = True
    reference: str = "front"
    offset_m: float | None = None
    offset_source: str | None = None
    straight: bool = True
    unit: str = "m"
    bounds: Bounds | None = None
    source: str = "synthetic_navigation"


@dataclass(frozen=True, slots=True)
class Estimate(Message):
    route: Route
    values: tuple
    valid: bool = True
    source: str = "synthetic_estimator"


@dataclass(frozen=True, slots=True)
class Result(Message):
    kind: str  # progress, passed, false_stop
    source: str = "synthetic_upper"


_SOURCES = {Start: "synthetic_dispatch", Rebase: "synthetic_dispatch",
            Location: "synthetic_navigation", Estimate: "synthetic_estimator",
            Result: "synthetic_upper", ControlView: "4H-0"}
_TYPES = {cls.__name__: cls for cls in _SOURCES}


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def micros(t):
    if type(t) not in (float, int) or not math.isfinite(t) or t < 0:
        raise ValueError("invalid_time")
    v = round(t * 1_000_000)
    if abs(t - v / 1_000_000) > 1e-12:
        raise ValueError("sub_microsecond_time")
    return v


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _prepare(msg, now):
    cls = type(msg)
    if cls not in _SOURCES:
        raise TypeError("unsupported_evidence")
    if (type(msg.scope) is not tuple or len(msg.scope) != 3
            or not all(type(v) is str and v.strip() for v in msg.scope)):
        raise ValueError("invalid_scope")
    ctl = cls is ControlView
    uid = f"4H0:{msg.tick}" if ctl else msg.uid
    if not isinstance(uid, str) or not uid.strip() or (not ctl and uid.startswith("4H0:")):
        raise ValueError("invalid_evidence_id")
    occurred = micros(msg.at)
    arrived = micros(msg.at if ctl else msg.arrived)
    effective = micros(now)
    if not occurred <= arrived <= effective:
        raise ValueError("noncausal_evidence")
    if hasattr(msg, "route") and type(msg.route) is not Route:
        raise ValueError("invalid_route")
    if cls is Location and msg.bounds is not None and type(msg.bounds) is not Bounds:
        raise ValueError("invalid_bounds")
    if cls is Estimate and type(msg.values) is not tuple:
        raise TypeError("invalid_estimate")
    payload = asdict(msg)
    reason = None
    try:
        encode(payload)
    except ValueError:
        reason = "nonfinite"
    if not ctl and msg.source != _SOURCES[cls]:
        reason = "untrusted_source"
    if ctl and (type(msg.tick) is not int or msg.tick * 50000 != occurred):
        reason = "bad_control_time"
    if cls in (Estimate, Location) and effective - occurred > 200000:
        reason = "stale_sample"
    return dict(uid=uid, type=cls.__name__, source=_SOURCES[cls] if ctl else msg.source,
                occurred_s=msg.at, arrived_s=arrived / 1e6, effective_s=now,
                payload=_clean(payload), rejected=reason)


def _decode(kind, payload):
    data = dict(payload)
    data["scope"] = tuple(data["scope"])
    if "route" in data:
        data["route"] = Route(**data["route"])
    if data.get("bounds") is not None:
        data["bounds"] = Bounds(**data["bounds"])
    if kind == "Estimate":
        data["values"] = tuple(data["values"])
    return _TYPES[kind](**data)


class Journal:
    """Store facts as canonical JSON. Views are freshly derived and caller-owned."""

    def __init__(self):
        self._rows = []
        self._seen = {}
        self._time = -1

    def push(self, msg, now):
        row = _prepare(msg, now)
        key = msg.scope, row["uid"]
        # A retransmission at a later processing time has the original identity.
        payload = dict(row["payload"])
        payload.pop("arrived", None)
        identity = encode((row["type"], payload))
        known = self._seen.get(key, set())
        if identity in known:
            return "duplicate"
        if micros(now) < self._time:
            raise ValueError("effective_time_regressed")
        if known:
            row["rejected"] = "id_conflict"
        row["revision"] = len(self._rows) + 1
        line = encode(row)
        self._seen.setdefault(key, set()).add(identity)
        self._time = micros(now)
        self._rows.append(line)
        return row["rejected"] or "recorded"

    def records(self, as_of=None):
        cutoff = None if as_of is None else micros(as_of)
        for line in self._rows:
            row = json.loads(line)
            if cutoff is not None and micros(row["effective_s"]) > cutoff:
                break
            yield row

    def view(self, as_of=None):
        from .ledger import materialize
        return materialize(self.records(as_of))

    def query(self, vehicle, route, lo, hi, *, as_of=None):
        from .query import intersect
        return intersect(self.view(as_of), vehicle, route, lo, hi)

    def dumps(self):
        return encode(dict(schema="risk4h2a/v1", mode="synthetic_offline",
                           units=dict(distance="m", time="s", rho="B"),
                           records=list(self.records()), view=self.view())) + "\n"

    @classmethod
    def loads(cls, text):
        def invalid(value):
            raise ValueError("nonstandard_json")
        data = json.loads(text, parse_constant=invalid)
        if data["schema"] != "risk4h2a/v1" or data["mode"] != "synthetic_offline":
            raise ValueError("unknown_archive")
        result = cls()
        for row in data["records"]:
            msg = _decode(row["type"], row["payload"])
            status = result.push(msg, row["effective_s"])
            if status == "duplicate":
                raise ValueError("duplicate_record")
            replayed = json.loads(result._rows[-1])
            # Only the loss of a non-finite numeric value is irreversible in strict JSON.
            if row["rejected"] == "nonfinite" and _has_null(row["payload"]):
                replayed["rejected"] = "nonfinite"
                result._rows[-1] = encode(replayed)
            if encode(replayed) != encode(row):
                raise ValueError("inconsistent_record")
        if encode(data) != result.dumps().strip():
            raise ValueError("inconsistent_archive")
        return result


def _has_null(value):
    if isinstance(value, dict):
        return any(_has_null(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_null(v) for v in value)
    return value is None
