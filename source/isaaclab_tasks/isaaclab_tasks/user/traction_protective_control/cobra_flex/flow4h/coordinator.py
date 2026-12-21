"""One 50 ms synthetic timeline per scope. No actuator or physical outcome model."""
from dataclasses import dataclass
from .authority import Authority, evidence, tick
from .history import History
from .proposals import Forward, Frame, Plan, dispatch, recovery


@dataclass(frozen=True)
class Limits:
    ack: int | None = None
    handoff: int | None = None

    def __post_init__(self):
        for n in (self.ack, self.handoff):
            if n is not None and (not tick(n) or n == 0):
                raise ValueError("invalid_timeout")


class StandIn:
    """Check the input boundary of Agent.step. No network, encoder or odometry."""

    def __init__(self):
        self.calls = 0

    def step(self, x, full, anchor, *, probability):
        if self.calls == 0:
            if (full is None or len(x) != 40 or x != full[-40:]
                    or anchor < 40 or anchor + 60 > len(full)):
                raise ValueError("bad_warmup")
        elif len(x) != 1 or full is not None:
            raise ValueError("bad_increment")
        if any(len(row) != 31 for row in x):
            raise ValueError("bad_width")
        action = recovery(probability)
        self.calls += 1
        return action


class Coordinator:
    """Provide a shared Registry for all vehicles and task generations in a replay."""

    def __init__(self, registry, scope, limits=Limits()):
        self.book = Authority(registry, scope)
        self.scope = scope
        self.limits = limits
        self.history = History(scope)
        self.context = None
        self.forward = Forward()
        self.model = StandIn()
        self.next_tick = 0
        self.pending = self.previous = self.last_known = None
        self.last_ready = None
        self.first_zero = self.first_diff = self.first_wire_diff = None
        self.requested = False
        self.guard_from = None
        self.fault = None
        self._latest = {}
        self._conflicts = {}
        self._approved = None
        self._released = False

    def step(self, frame, *, reply=None, permit=None, ready=None, clear=None,
             control=None, p=None):
        """reply may be an independent same-tick receiver(event) or a delivered ACK."""
        if self.fault:
            raise ValueError("fault_latched")
        try:
            if type(frame) is not Frame or frame.scope != self.scope:
                raise ValueError("scope_mismatch")
            if not tick(frame.tick) or frame.tick != self.next_tick:
                raise ValueError("clock_error")
            return self._step(frame, reply, permit, ready, clear, control, p)
        except Exception as exc:
            # Reject the in-flight action before exposing any result for this tick.
            self.fault = dict(expected=self.next_tick, received=getattr(frame, "tick", None),
                              reason=str(exc), denied=self.pending, sent=None)
            self.pending = self.previous = None
            self.book.ended = "fault"
            self._release()
            if isinstance(exc, (TypeError, ArithmeticError)):
                raise ValueError(str(exc)) from exc
            raise

    def _release(self):
        active = self.book.registry.active
        if not self._released:
            del active[self.scope[0]]
            self._released = True

    def _evidence(self, item, kind, k):
        status = evidence(item, self.scope, kind, k)
        if status in ("YES", "NO", "EXPIRED"):
            prior = self._latest.get(kind)
            if prior and item.at == prior.at and item != prior:
                self._conflicts[kind] = item.at
            if prior and (item.at < prior.at or self._conflicts.get(kind) == item.at):
                return "REPLAY"
            self._latest[kind] = item
        return status

    def _step(self, f, reply, offer, ready, clear, control, p):
        k, task, b = f.tick, self.scope[1], self.book
        self.history.append(self.scope, k, f.rx, self.previous)
        raw = self.forward.step(f)
        if p is not None:
            recovery(p)  # reject invalid inputs even when no inference is permitted
        candidate = self.pending if k else raw.sent.plan
        sent = queued = action = call = None
        reasons, denied = [], []
        stop = self._evidence(ready, "ready", k)
        rear = self._evidence(clear, "clear", k)
        if stop == "YES":
            self.last_ready = ready
        if control is not None and not b.ended:
            error = b.control(control, k)
            if error:
                reasons.append(error)

        event, ack = self._interrupt(f, raw, reply, reasons)
        a = b.anchor
        revoked = a is not None and k >= a
        waiting = self.guard_from is not None and k >= self.guard_from
        complete = a is not None and self.history.ready(a)
        self._permission(k, revoked, candidate, complete, stop, rear, offer, reasons)
        if b.ended:
            state = "CLOSED" if b.ended == "closed" else "BLOCKED"
            reasons.append(b.ended)
            self._release()
        elif b.permit:
            state, sent, queued, action, call = self._recover(f, candidate, clear, p)
        elif not task:
            state = "IDLE"
            if (not f.nav and not f.ref and not f.active and candidate == raw.sent.plan
                    and candidate.source == "B1" and candidate.action == "IDLE"):
                sent = dispatch(candidate, f.nav)
                queued = raw.queued
            else:
                reasons.append("no_task")
        else:
            state, sent, queued = self._forward(f, candidate, raw, waiting, revoked, reasons)

        if candidate and sent is None:
            denied.append(("dequeue", candidate))
        if queued != raw.queued:
            denied.append(("forward_enqueue", raw.queued))
            if b.permit:
                reasons.append("old_enqueue_revoked")
        if p is not None and not call:
            reasons.append("no_m3_call")
        wire = sent.wire if sent else None
        if sent:
            self.last_known = (k, sent)
        if wire != raw.sent.wire and self.first_wire_diff is None:
            self.first_wire_diff = k
        different = sent != raw.sent or queued != raw.queued
        if different and self.first_diff is None:
            self.first_diff = k
        # Preserve the exact admitted object separately from the in-flight slot.
        self._approved = queued
        self.pending, self.previous = queued, wire
        self.next_tick += 1
        risk = None
        if b.event:
            risk = dict(event=b.event, ack_id=b.ack.ack_id if b.ack else None,
                        received=b.ack.at if b.ack else None, effective=a,
                        first_zero=self.first_zero, source="4G", current=state,
                        ready=stop, clear=rear, position=None, length=None, terrain=None)
        return dict(mode="synthetic_offline", scope=self.scope, tick=k, state=state, raw=raw,
                    event=event, response=ack, risk=risk, revoked=revoked, anchor=a,
                    candidate=candidate, queued=queued, sent=sent, denied=tuple(denied),
                    reasons=tuple(dict.fromkeys(reasons)), last_known=self.last_known,
                    last_ready=self.last_ready,
                    history_ready=complete, ready=stop, clear=rear, evidence=(ready, clear),
                    early=(a - 40, a + 59) if complete else None,
                    warm=(k - 39, k) if state == "HANDOFF" else None,
                    offer=offer, control=control, permit=b.permit,
                    authorized=bool(b.permit and not b.ended), handoff=b.accepted,
                    p=p, m3=action, call=call, different=different, first_diff=self.first_diff,
                    first_wire_diff=self.first_wire_diff, ended=b.ended, closed=b.ended == "closed",
                    proposed_zero=raw.stop if not b.permit and not b.ended else action == "H",
                    sent_zero=wire is not None and not any(wire),
                    physical=dict.fromkeys(("axle", "stopped", "hold", "exit", "reentry",
                                            "contact", "success"), "NOT_EVALUATED"))

    def _old_zero(self, plan, k):
        return bool(plan and plan is self._approved and plan.task == self.scope[1]
                    and plan.source == "4G" and plan.issued == k - 1
                    and plan.action == "STOP" and plan.ratio == 0)

    def _interrupt(self, f, raw, reply, reasons):
        b, task, k = self.book, self.scope[1], f.tick
        request = bool(task and f.ref > 0 and raw.stop and f.interrupt)
        event = None
        if request and not self.requested and not b.ack and not b.ended:
            event = b.request(k)
            self.first_zero = None
            if self.guard_from is None:
                self.guard_from = k + 1
        self.requested = request
        ack = reply(event) if callable(reply) else reply
        if ack is not None:
            error = b.receive(ack, k)
            if error:
                reasons.append(error)

        return event, ack

    def _permission(self, k, revoked, candidate, complete, stop, rear, offer, reasons):
        b, a = self.book, self.book.anchor
        if not b.ended and not b.permit:
            if b.event and not b.ack and self.limits.ack and k >= self.guard_from - 1 + self.limits.ack:
                b.ended = "ack_timeout"
            if revoked and self.limits.handoff and k - a >= self.limits.handoff:
                b.ended = "handoff_timeout"

        # Grant admission never queues an early or incomplete offer for later use.
        error = b.check(offer, k, admission=True)
        if offer is not None and error:
            reasons.append(error)
        if revoked and not b.ended and not b.permit:
            missing = []
            if self.first_zero is None:
                missing.append("first_zero_missing")
            if not self._old_zero(candidate, k):
                missing.append("pending_zero_missing")
            if not complete:
                missing.append("history_incomplete")
            if stop != "YES":
                missing.append("ready_" + stop.lower())
            if rear != "YES":
                missing.append("clear_" + rear.lower())
            if offer is None:
                missing.append("permit_missing")
            reasons.extend(missing)
            if not missing and not error:
                b.accept(offer, k)

        # No dequeue until cancellation, expiry, rear evidence and order are checked.
        if b.permit and not b.ended:
            b.ended = b.check(b.permit, k)
            if not b.ended and rear != "YES":
                b.ended = "clear_" + rear.lower()

    def _recover(self, f, candidate, clear, p):
        b, a, k = self.book, self.book.anchor, f.tick
        first = k == b.accepted
        state = "HANDOFF" if first else "RECOVERY"
        if first:
            self.context = self.history.early(a)
            if not self._old_zero(candidate, k):
                raise ValueError("pending_zero_missing")
        elif not (candidate and candidate is self._approved
                  and candidate.issued == k - 1 and candidate.source == "M3"
                  and candidate.task == b.permit.task and candidate.nonce == b.permit.nonce):
            raise ValueError("recovery_queue_mismatch")
        x, full, anchor = self.history.call(a, first)
        call = (len(x), None if full is None else len(full), anchor)
        action = self.model.step(x, full, anchor, probability=p)
        sent = dispatch(candidate, f.nav)
        # Re-check at enqueue. The next step must validate again before sending.
        if b.check(b.permit, k) or evidence(clear, self.scope, "clear", k) != "YES":
            raise ValueError("enqueue_denied")
        queued = Plan("M3", b.permit.task, k, action, None, b.permit.nonce)
        return state, sent, queued, action, call

    def _forward(self, f, candidate, raw, waiting, revoked, reasons):
        b, k, task = self.book, f.tick, self.scope[1]
        sent = queued = None
        state = "POLICY" if f.active else "NAV"
        if b.event:
            state = "WITHDRAWN" if revoked else ("ACKED" if b.ack else "AWAIT_ACK")
            if not b.ack:
                reasons.append("ack_missing")
        if waiting:
            if self._old_zero(candidate, k):
                sent = dispatch(candidate, f.nav)
                if self.first_zero is None and candidate.issued == b.event.at:
                    self.first_zero = (k, sent)
            else:
                reasons.append("old_drive_revoked" if revoked else "ack_guard")
            if raw.queued.action == "STOP":
                queued = raw.queued
            else:
                reasons.append("old_enqueue_revoked" if revoked else "ack_enqueue_guard")
        elif (candidate == raw.sent.plan and candidate.source in ("4G", "B1")
              and candidate.task == task and (not k or candidate is self._approved)):
            sent = dispatch(candidate, f.nav)
            queued = raw.queued
        else:
            b.ended = "forward_queue_mismatch"
            reasons.append(b.ended)
            state = "BLOCKED"
            self._release()
        return state, sent, queued
