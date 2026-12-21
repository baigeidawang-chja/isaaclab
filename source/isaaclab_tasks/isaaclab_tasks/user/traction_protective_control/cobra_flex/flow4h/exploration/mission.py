"""Finite upper-layer requests. This module cannot issue grants or actuator commands."""
from dataclasses import asdict, dataclass
from ..risk_marking.events import Route
from .paths import generate, Pose, Road
from .ranking import choose
from ..risk_marking.adapter import ControlView

WAIT = 8
OBSERVE_LIMIT = 210
MAX_STARTS = 2


def _name(value):
    return type(value) is str and bool(value.strip())


def _tick(k):
    return type(k) is int and k >= 0


@dataclass(frozen=True)
class Site:
    pose: Pose | None
    road: Road | None
    clear: bool | None
    version: str
    domain: Route


@dataclass(frozen=True)
class Request:
    scope: tuple
    goal: str
    uid: str
    at: int
    kind: str
    key: str = ""
    version: str = ""
    side: str = ""


@dataclass(frozen=True)
class Grant:
    request: Request
    task: str
    nonce: str
    start: int
    end: int
    source: str = "test_dispatch"


@dataclass(frozen=True)
class Message:
    scope: tuple
    goal: str
    sequence: int
    at: int
    kind: str
    source: str = "test_upper"
    request: Request | None = None
    grant: Grant | None = None
    back_task: str | None = None
    ack: str | None = None
    task: str | None = None


class Mission:
    """One instance lives for the entire original goal, including both possible retries."""

    def __init__(self, scope, goal, target, *, method="M", first="L", reverse_input=False):
        if type(target) is not Route:
            raise ValueError("missing_target_domain")
        self.target = target
        version = target.version
        if (type(scope) is not tuple or len(scope) != 3 or
                not all(_name(x) for x in (*scope, goal, version))):
            raise ValueError("invalid_mission")
        self.scope, self.goal, self.version = scope, goal, version
        self.method, self.first, self.reverse_input = method, first, reverse_input
        self.origin = scope
        self.now, self.sequence = -1, 0
        self.state, self.reason, self.deadline = "OBSERVE", None, OBSERVE_LIMIT
        self.tried, self.requested = set(), set()
        self.tasks, self.nonces = {scope[1]}, set()
        self.requests, self.starts, self.decisions, self.log = [], [], [], []
        self.request = self.grant = self.plan = None
        self.goal_task = None
        self._reset_segment(0)

    def _reset_segment(self, base):
        self.base = base
        self.event = self.ack = self.back = self.closed_at = None
        self.revoked = self.old_zero = self.retreat = self.moved = self.zero_after = False
        self.confirmed = set()
        self.proof_seen = False
        self.route = None

    @property
    def terminal(self):
        return self.state in ("DONE", "REPLAN")

    def _record(self, kind, **data):
        self.log.append(dict(tick=self.now, kind=kind, task=self.scope[1], **data))

    def _enter(self, state, limit=WAIT):
        self.state, self.deadline = state, self.now + limit
        self._record(state)

    def abort(self, reason):
        if not self.terminal:
            self.state, self.reason = "REPLAN", reason
            self._record("request_replan", reason=reason, goal=self.goal)
            self.grant = None

    def _request(self, kind, path=None):
        uid = f"{self.goal}/{len(self.requests)+1}"
        self.request = Request(self.scope, self.goal, uid, self.now, kind,
                               path.key if path else "", self.version, path.side if path else "")
        self.requests.append(self.request)
        self._record(kind, uid=uid, side=self.request.side)
        self._enter("BID" if path else "GOAL")

    def _geometry_valid(self, site):
        if (not site or site.clear is not True or site.version != self.version
                or site.domain != self.target):
            return False
        if not site.road or site.road.version != self.version:
            return False
        return any(p == self.plan and p.reason is None
                   for p in generate(site.pose, site.road, self.now))

    def _valid_grant(self, g):
        return (type(g) is Grant and g.source == "test_dispatch" and g.request == self.request
                and _name(g.task) and _name(g.nonce) and _tick(g.start) and _tick(g.end)
                and self.request.at < g.start <= self.now < g.end)

    def _message_valid(self, msg):
        if (type(msg) is not Message or msg.source != "test_upper" or msg.goal != self.goal
                or not _tick(msg.at) or msg.at > self.now or not _tick(msg.sequence)
                or msg.sequence == 0 or (msg.kind != "cancel" and msg.sequence <= self.sequence)):
            return False
        return (msg.scope == self.scope or
                (self.grant and msg.scope == self.grant.request.scope
                 and (msg.grant == self.grant or msg.kind == "cancel")))

    def begin(self, now, site, messages=()):
        """Pre-control phase. No new proposals here. Cancellations dominate starts."""
        if self.terminal:
            return
        if not _tick(now) or now != self.now+1:
            self.abort("clock_error")
            return
        self.now = now
        self.pass_received = False
        visible = []
        for msg in messages:
            if self._message_valid(msg):
                visible.append(msg)
            else:
                self._record("ignored_message")
        visible.sort(key=lambda m: m.sequence)
        for msg in visible:
            if (msg.kind == "cancel" and self.request and msg.request == self.request
                    and msg.at > self.request.at
                    and (msg.grant is None or msg.grant == self.grant or
                         (self.grant is None and type(msg.grant) is Grant
                          and msg.grant.request == self.request))):
                self.abort("cancelled")
                return
        if self.grant and not self._valid_grant(self.grant):
            self.abort("permission_expired")
            return
        if self.state in ("BID", "APPROVED", "SHIFT", "ENTER") and not self._geometry_valid(site):
            self.abort("geometry_or_clearance_lost")
            return
        if self.now >= self.deadline:
            self.abort("timeout_" + self.state.lower())
            return
        if self.state == "ENTER":
            self.scope = (self.origin[0], self.grant.task, self.origin[2])
            self._reset_segment(now)
            self._enter("OBSERVE", OBSERVE_LIMIT)
        for msg in visible:
            if self.terminal:
                return
            if msg.sequence <= self.sequence:
                self._record("replayed_sequence")
                continue
            self.sequence = msg.sequence
            self._receive(msg, site)

    def _receive(self, msg, site):
        k, kind = self.now, msg.kind
        if self.state == "VERIFY":
            if (kind in ("exit", "stopped", "back_closed") and msg.scope == self.scope
                    and msg.back_task == self.back and msg.ack == self.ack and msg.at > self.closed_at):
                self.confirmed.add(kind)
                self._record("confirmation", evidence=kind, at=msg.at, sequence=msg.sequence)
                return
        elif self.state == "PASS":
            if kind == "pass" and msg.scope == self.scope and msg.at > self.closed_at:
                self.pass_received = True
                return
        elif (self.request and msg.request == self.request and msg.scope == self.request.scope
              and self.request.at < msg.at <= k):
            if self.state == "BID":
                if kind == "deny":
                    self._enter("RETRY")
                    return
                if kind == "approve":
                    g = msg.grant
                    if (not self._valid_grant(g) or g.task in self.tasks or g.nonce in self.nonces
                            or not self._geometry_valid(site)):
                        self.abort("invalid_grant")
                        return
                    self.tasks.add(g.task)
                    self.nonces.add(g.nonce)
                    self.approved_at = k
                    self.grant = g
                    self._record("approved", side=self.request.side, nonce=g.nonce, at=msg.at,
                                 valid=(g.start, g.end), next_task=g.task)
                    self._enter("APPROVED")
                    return
            if self.grant and msg.grant == self.grant and msg.at == k:
                if self.state == "APPROVED" and kind == "start" and k > self.approved_at:
                    if (not self._valid_grant(self.grant) or not self._geometry_valid(site)
                            or self.request.key in self.tried or len(self.tried) >= MAX_STARTS):
                        self.abort("invalid_start")
                        return
                    self.tried.add(self.request.key)
                    self.starts.append((k, self.request, self.grant))
                    self._record("started", side=self.request.side, nonce=self.grant.nonce)
                    self._enter("SHIFT")
                    return
                if self.state == "SHIFT" and kind == "arrived" and k > self.starts[-1][0]:
                    self._enter("ENTER")
                    return
            if (self.state == "GOAL" and kind == "goal_complete" and _name(msg.task)
                    and msg.task not in self.tasks):
                self.goal_task = msg.task
                self.tasks.add(msg.task)
                self.state, self.reason = "DONE", "synthetic_goal_complete"
                self._record("goal_confirmed", new_task=msg.task)
                return
        self._record("ignored_receipt", message=kind, sequence=msg.sequence)

    def _control(self, v):
        if (type(v) is not ControlView or v.scope != self.scope
                or self.base + v.tick != self.now or self.state not in ("OBSERVE", "PROTECT")):
            self.abort("foreign_or_mistimed_control")
            return
        if v.event_id:
            if (v.event_id != v.protection_id or v.event_id != f"{v.scope[0]}/{v.scope[1]}/{v.sequence}"
                    or v.protection_at != v.at or self.ack):
                self.abort("invalid_protection")
                return
            self.event = v.event_id
            self.state = "PROTECT"
            self._record("protection", event=self.event)
        if self.event:
            if v.ack_id == self.event + "/ack" and v.ack_at == v.protection_at:
                self.ack = v.ack_id
            if self.ack and v.revoked and v.protection_id == self.event:
                self.revoked = True
                self.old_zero |= v.first_zero_at is not None
            if (self.revoked and self.old_zero and v.authorized and v.back_task
                    and v.handoff_at == v.at and v.sent_zero):
                self.retreat, self.back = True, v.back_task
                self.tasks.add(self.back)
                self._record("handoff", back=self.back)
            if self.retreat and v.authorized and v.back_task == self.back:
                if v.reverse:
                    self.moved, self.zero_after = True, False
                elif self.moved and v.sent_zero:
                    self.zero_after = True
        if v.ended:
            self.grant = None
            self.request = None
            self.closed_at = self.now
            if v.ended != "closed":
                self.abort("upstream_" + v.ended)
            elif not self.event and v.protection_id:
                self.abort("missed_protection")
            elif not self.event:
                self._enter("PASS")
            elif not (self.revoked and self.old_zero and self.retreat and self.moved
                      and self.zero_after and self.back == v.back_task):
                self.abort("recovery_incomplete")
            else:
                self._enter("VERIFY")

    def finish(self, site, *, view=None, journal=None, route=None, evidence=(), back_nonce=None):
        """After the old controller and journal. Return no actuator data."""
        if self.terminal:
            return
        if (type(route) is not Route or
                any(getattr(route, key) != getattr(self.target, key)
                    for key in ("version", "frame", "direction", "conditions"))):
            self.abort("invalid_route")
            return
        if self.route is None:
            if self.scope == self.origin and route != self.target:
                self.abort("origin_mismatch")
                return
            self.route = route
        if self.route != route:
            self.abort("route_changed")
            return
        if view is not None:
            if view.authorized:
                if not _name(back_nonce):
                    self.abort("missing_back_nonce")
                    return
                self.nonces.add(back_nonce)
            self._control(view)
        if self.state == "PASS" and self.pass_received:
            if not journal:
                self.abort("passage_missing")
                return
            visible = journal.view((self.now - self.base)/20)
            match = [a for a in visible["attempts"] if tuple(a["scope"]) == self.scope]
            if (len(match) == 1 and match[0]["sections"][-1]["route"] == asdict(route)
                    and match[0]["sections"][-1]["passage"] in
                    ("NORMAL_ONCE", "ANOMALY_PASSED")):
                self._record("pass_confirmed")
                self._request("request_goal")
            else:
                self.abort("passage_unconfirmed")
        elif self.state in ("VERIFY", "RETRY") and len(self.confirmed) == 3:
            self._propose(site, journal, route, evidence)

    def _propose(self, site, journal, route, evidence):
        if journal is None or route is None or route.version != self.version:
            self.abort("missing_risk_record")
            return
        # Validate the exact linked event, even if there is no lateral mapping.
        visible = journal.view((self.now-self.base)/20)
        self.proof_seen = any(tuple(a["scope"]) == self.scope and a["ack_id"] == self.ack
                              and a["back_task"] == self.back and a["ended"] == "closed"
                              and any(e["id"] == self.event and s["route"] == asdict(route)
                                      for s in a["sections"] for e in s["events"])
                              for a in visible["attempts"])
        if not self.proof_seen:
            self.abort("missing_risk_record")
            return
        self._record("recovery_confirmed", protected=self.event, count=len(self.tried))
        if len(self.tried) >= MAX_STARTS:
            self.abort("budget_exhausted_after_recovery")
            return
        if (not site or site.clear is not True or site.version != self.version
                or site.domain != self.target):
            self.abort("clearance_or_version_unknown")
            return
        if self.method == "M" and any(
                e.survey.target != self.target or e.survey.scope[0] != self.scope[0]
                or e.survey.arrived > self.now for e in evidence):
            self.abort("incompatible_memory")
            return
        paths = generate(site.pose, site.road, self.now)
        if self.reverse_input:
            paths = tuple(reversed(paths))
        pick, options = choose(paths, site.road, evidence, method=self.method, first=self.first,
                               tried=self.tried, requested=self.requested)
        self.decisions.append((self.now, options, evidence))
        if not pick or not site.road or site.road.version != self.version:
            self.abort("no_eligible_candidate")
            return
        self.plan = pick.path
        self.requested.add(self.plan.key)
        self._request("request_shift_and_approach", self.plan)
