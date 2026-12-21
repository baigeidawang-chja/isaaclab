"""Pure numeric conversion and the independent forward replay. No transport."""
from dataclasses import dataclass
import math

UNIT = math.tau / 600
RADIUS = 0.037245
Scope = tuple[str, str, str]  # vehicle, forward task, continuous run
Wire = tuple[float, float, float, float]


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def decode(motors: tuple) -> Wire:
    """T11 integer M1,M2,M3,M4 -> physical FL,FR,RL,RR in rad/s."""
    if len(motors) != 4 or any(type(n) is not int or abs(n) > 1800 for n in motors):
        raise ValueError("invalid_motor_units")
    return tuple(motors[i] * UNIT for i in (0, 1, 3, 2))


def forward(nav, ratio):
    if not finite(nav) or nav < 0 or not finite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("invalid_forward")
    units = min(1800, math.floor(nav * ratio / RADIUS / UNIT + .5))
    return decode((units,) * 4)


def recovery(p):
    if not finite(p) or not 0 <= p <= 1:
        raise ValueError("invalid_probability")
    return "R" if p > .5 else "H"


@dataclass(frozen=True)
class Frame:
    scope: Scope
    tick: int
    rx: tuple
    nav: float
    ref: float
    hu_active: bool = False
    active: bool = False
    proposal: tuple = (0.,) * 7
    override: float | None = None  # effective action if externally overridden
    interrupt: bool = False  # explicit stop AND replan intent, never inferred from wire


@dataclass(frozen=True)
class Plan:
    source: str
    task: str
    issued: int
    action: str
    ratio: float | None
    nonce: str | None = None


@dataclass(frozen=True)
class Sent:
    plan: Plan
    wire: Wire


def dispatch(plan, nav):
    if plan.source == "M3":
        if plan.action not in ("R", "H") or plan.ratio is not None:
            raise ValueError("invalid_reverse_channel")
        units = -int(.05 / RADIUS / UNIT) if plan.action == "R" else 0
        return Sent(plan, decode((units,) * 4))
    return Sent(plan, forward(nav, plan.ratio))


@dataclass(frozen=True)
class Raw:
    frame: Frame
    stop: bool
    b1_idle: bool
    sent: Sent
    queued: Plan


class Forward:
    """Record upstream decisions regardless of changes in task authority."""

    def __init__(self):
        self.pending = None

    def step(self, f):
        if (type(f.proposal) is not tuple or len(f.proposal) != 7
                or not all(finite(x) for x in f.proposal)
                or not finite(f.ref) or f.ref < 0
                or any(type(x) is not bool for x in (f.active, f.hu_active, f.interrupt))
                or (not f.active and f.override is not None)):
            raise ValueError("invalid_forward_frame")
        task = f.scope[1]
        bypass = Plan("B1", task, -1, "BYPASS" if task else "IDLE", 1.)
        sent = dispatch(self.pending or bypass, f.nav)
        new = bypass
        if f.active:
            ratio = f.proposal[5] if f.override is None else f.override
            if not finite(ratio) or not (ratio == 0 or .05 <= ratio <= 1):
                raise ValueError("invalid_forward_ratio")
            action = "MOVE" if ratio else ("STOP" if f.interrupt else "PAUSE")
            new = Plan("4G", task, f.tick, action, ratio)
        self.pending = new
        return Raw(f, f.active and new.ratio == 0, not any(forward(f.nav, 1.)), sent, new)
