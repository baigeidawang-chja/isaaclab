"""Test-only messages, receipt identity and one-shot task bookkeeping."""
from dataclasses import dataclass
from .proposals import Scope


def name(x):
    return type(x) is str and bool(x.strip())


def tick(x):
    return type(x) is int and x >= 0


@dataclass(frozen=True)
class Event:
    scope: Scope
    sequence: int
    at: int
    event_id: str
    stop: bool = True
    replan: bool = True


@dataclass(frozen=True)
class Ack:
    event: Event
    scope: Scope
    at: int
    ack_id: str
    source: str = "test_mission"


@dataclass(frozen=True)
class Permit:
    source: str
    vehicle: str
    revoked: str
    task: str
    ack: str
    nonce: str
    direction: str
    start: int
    end: int
    run: str


@dataclass(frozen=True)
class Evidence:
    scope: Scope
    kind: str
    at: int
    end: int
    value: bool
    source: str = "test_upper"


@dataclass(frozen=True)
class Control:
    scope: Scope
    task: str
    at: int
    kind: str  # cancel / close
    nonce: str | None = None
    source: str = "test_dispatch"


def evidence(item, scope, kind, k):
    if item is None:
        return "UNKNOWN"
    if (type(item) is not Evidence or item.source != "test_upper" or item.scope != scope
            or item.kind != kind or type(item.value) is not bool
            or not tick(item.at) or not tick(item.end) or item.at >= item.end):
        return "INVALID"
    if k < item.at:
        return "FUTURE"
    if k >= item.end:
        return "EXPIRED"
    return "YES" if item.value else "NO"


class Registry:
    """One registry per replay fleet. Never reset used IDs when changing runs."""

    def __init__(self):
        self.tasks = set()
        self.nonces = set()
        self.cancelled = set()
        self.active = {}

    def start(self, scope):
        if type(scope) is not tuple or len(scope) != 3:
            raise ValueError("invalid_scope")
        vehicle, task, run = scope
        if not name(vehicle) or not name(run) or (task != "" and not name(task)):
            raise ValueError("invalid_identity")
        if vehicle in self.active:
            raise ValueError("vehicle_busy")
        if task:
            if (vehicle, task) in self.tasks:
                raise ValueError("task_reuse")
            self.tasks.add((vehicle, task))
        self.active[vehicle] = scope


class Authority:
    def __init__(self, registry, scope):
        registry.start(scope)
        self.registry = registry
        self.scope = scope
        self.event = self.ack = self.anchor = self.permit = None
        self.accepted = None
        self.latest = 0
        self.ended = None

    def request(self, k):
        v, task, _ = self.scope
        seq = self.event.sequence + 1 if self.event else 1
        self.event = Event(self.scope, seq, k, f"{v}/{task}/{seq}")
        return self.event

    def receive(self, reply, k):
        e = self.event
        if type(reply) is not Ack or reply.source != "test_mission" or reply.scope != self.scope:
            return "ack_origin"
        if not e or reply.event is not e or reply.ack_id != e.event_id + "/ack":
            return "ack_event"
        if self.ack or e.sequence <= self.latest:
            return "ack_replay"
        if not tick(reply.at) or reply.at != k or e.at != k:
            return "ack_time"
        if not (self.scope[1] and e.scope == self.scope and e.stop and e.replan) or self.ended:
            return "ack_ineligible"
        self.latest = e.sequence
        self.ack = reply
        self.anchor = k + 1
        return None

    def check(self, p, k, *, admission=False):
        v, old, run = self.scope
        if type(p) is not Permit:
            return "permit_missing" if p is None else "permit_invalid"
        if (p.source, p.vehicle, p.revoked, p.run) != ("test_dispatch", v, old, run):
            return "permit_origin"
        if not self.ack or p.ack != self.ack.ack_id or k < self.anchor:
            return "permit_ack"
        if p.direction != "reverse":
            return "permit_direction"
        if not name(p.task) or p.task == old:
            return "task_reuse"
        if not name(p.nonce):
            return "nonce_invalid"
        if admission and (v, p.nonce) in self.registry.nonces:
            return "nonce_replay"
        if (v, p.nonce) in self.registry.cancelled:
            return "permit_cancelled"
        if not tick(p.start) or not tick(p.end) or not self.anchor <= p.start < p.end:
            return "permit_interval"
        if k < p.start:
            return "permit_early"
        if k >= p.end:
            return "permit_expired"
        if self.ended:
            return "ended"
        if admission:
            if (v, p.task) in self.registry.tasks:
                return "task_reuse"
            if self.permit:
                return "permit_busy"
        elif p is not self.permit or self.accepted is None or k < self.accepted:
            return "not_accepted"
        return None

    def accept(self, p, k):
        error = self.check(p, k, admission=True)
        if error:
            raise ValueError(error)
        self.registry.tasks.add((p.vehicle, p.task))
        self.registry.nonces.add((p.vehicle, p.nonce))
        self.permit, self.accepted = p, k

    def control(self, c, k):
        """Cancellation can also invalidate a nonce before a late grant arrives."""
        if (type(c) is not Control or c.source != "test_dispatch" or c.scope != self.scope
                or c.kind not in ("close", "cancel")
                or not (name(c.task) or c.task == self.scope[1] == "")):
            return "control_invalid"
        if self.permit and (c.task, c.nonce) != (self.permit.task, self.permit.nonce):
            return "control_mismatch"
        if not tick(c.at) or c.at != k:
            self.ended = "control_time"
            return self.ended
        if not self.permit and c.kind == "cancel" and name(c.nonce) and c.task != self.scope[1]:
            self.registry.cancelled.add((self.scope[0], c.nonce))
            return "permit_cancelled"
        if not self.permit and (c.task != self.scope[1] or c.nonce is not None):
            return "control_mismatch"
        self.ended = "closed" if c.kind == "close" else "cancelled"
        if c.kind == "cancel" and c.nonce is not None:
            self.registry.cancelled.add((self.scope[0], c.nonce))
        return None
