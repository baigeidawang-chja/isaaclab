"""synthetic_offline. One accepted straight approach, with its own 4H-0 clock."""
from dataclasses import replace

import replay
from flow4h.authority import Control, tick
from flow4h.coordinator import Coordinator
from flow4h.risk_marking.adapter import Observer, snapshot
from flow4h.risk_marking.events import Journal, Route
from risk4h2a import fixtures
from risk4h2a.drive import _Calls


WITHHOLD = {"no_permit": "permit", "no_clear": "clear", "no_ready": "ready"}


class Approach:
    """Test fixture only. Global tick = base + local tick. One journal per task."""

    def __init__(self, scope, route, base, registry, mode="probe"):
        if (not tick(base) or type(route) is not Route
                or mode not in (*replay.CASES, *WITHHOLD, "normal", "short", "probe")
                or type(scope) is not tuple or len(scope) != 3 or not scope[1]):
            raise ValueError("invalid_approach")
        self.scope, self.route, self.base = scope, route, base
        self._mode = mode
        self._stream = "expiry" if mode in WITHHOLD else mode
        self._flow = Coordinator(registry, scope)
        self._calls = _Calls(self._flow.model)
        self._flow.model = self._calls
        self.rows = []
        self.journal = Journal()
        self._observer = Observer(self._record)
        self.errors = self._observer.errors
        self.done = self.confirmed = False

    @property
    def m3(self):
        return list(self._calls.records())

    def _inputs(self, k):
        if self._stream in replay.CASES:
            frame, events = replay.inputs(k, self._stream, scope=self.scope)
            if self._mode in WITHHOLD:
                events.pop(WITHHOLD[self._mode], None)
            if k == 103 and self._stream != "missing_ack":
                events["reply"] = self.rows[100]["response"]
            # Retain the inherited timing and use distinct identities in the shared registry.
            task = self.scope[1] + "/back"
            nonce = self.scope[1] + "/reverse-once"
            for field in ("permit", "control"):
                if field in events:
                    events[field] = replace(events[field], task=task, nonce=nonce)
            return frame, events
        ratio = (None, .45, .2, .8, 1., 1.)[k] if self._mode == "short" else None
        events = {}
        if self._stream != "probe" and k == self._last():
            events["control"] = Control(self.scope, self.scope[1], k, "close")
        return replay.frame(k, ratio, scope=self.scope), events

    def _last(self):
        if self._mode in ("normal", "short"):
            return 5
        if self._mode == "probe":
            return 105 if self._stream == "forward" else 184
        return 186

    def step(self, now, *, blocked=None):
        k = len(self.rows)
        if self.done or not tick(now) or now != self.base + k:
            raise ValueError("approach_clock")
        if self._mode == "probe" and k == 79:
            if type(blocked) is not bool:
                raise ValueError("observation_due")
            self._stream = "close" if blocked else "forward"
        elif blocked is not None:
            raise ValueError("unexpected_observation")
        frame, events = self._inputs(k)
        self._calls.tick = k
        row = self._flow.step(frame, **events)
        self.rows.append(row)
        self._observer.observe(row)
        self.done = k == self._last()
        return snapshot(row)

    def _record(self, view):
        k, t = view.tick, view.at
        j = self.journal
        if k == 0:
            fixtures.start(j, self.scope, self.route)
        j.push(view, t)
        # Only straight observation intervals have a front projection. Never use
        # a candidate curve, dispatch proposal or simulated wheel target to infer s.
        if self._mode in ("short", "normal"):
            s = 1.477 + .0077*k
            anomaly = self._mode == "short" and k < 3
            recovered = self._mode == "short" and k >= 3
            sample = fixtures.est(k, .5 + .05*k, self.scope, self.route,
                                  float(anomaly), float(recovered))
        elif k < 79:
            s = 1.35 + .127*k/79
            sample = fixtures.est(k, scope=self.scope, route=self.route, anomaly=0.)
        elif self._stream == "forward":
            s = 1.477 + .0077*(k-79)
            sample = fixtures.est(k, scope=self.scope, route=self.route, anomaly=0.)
        elif k <= 183 and view.ended is None:
            s = 1.477 + .0077*(min(k, 100)-79)
            if self._stream in ("close", "expiry"):
                s -= .005*max(0, k-180)
            sample = fixtures.est(k, .5 + .05*(k-79), self.scope, self.route) if k <= 100 else None
        else:
            return
        j.push(fixtures.loc(k, s, self.scope, self.route), t)
        if sample is not None:
            j.push(sample, t)

    def confirm(self, now):
        """Independent synthetic upper event. A task close alone records no pass."""
        if (not self.done or self.confirmed or not self.rows[-1]["closed"]
                or self.rows[-1]["risk"] is not None or self.errors
                or not tick(now) or now != self.base + len(self.rows)):
            raise ValueError("invalid_pass_confirmation")
        k = now - self.base
        self.journal.push(fixtures.result(k, self.scope), k / 20)
        self.confirmed = True
