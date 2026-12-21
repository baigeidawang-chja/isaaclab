"""synthetic_offline. Exercise the original 4H-0 coordinator with an optional observer."""
from dataclasses import dataclass
from hashlib import sha256
import json

import replay
from flow4h.authority import Control, Registry
from flow4h.coordinator import Coordinator
from flow4h.risk_marking.adapter import Observer


@dataclass
class Trace:
    rows: list
    m3: list
    errors: list


class _Calls:
    """Capture immutable arguments passed to the actual stand-in. Hash after replay."""

    def __init__(self, model):
        self.model = model
        self.calls = []

    def step(self, x, full, anchor, *, probability):
        result = self.model.step(x, full, anchor, probability=probability)
        self.calls.append((self.tick, x, full, anchor, probability))
        return result

    def records(self):
        for tick, x, full, anchor, p in self.calls:
            payload = json.dumps((x, full, anchor, p), allow_nan=False, separators=(",", ":"))
            yield dict(tick=tick, x=len(x), full=None if full is None else len(full),
                       anchor=anchor, p=p, sha256=sha256(payload.encode()).hexdigest())


def drive(case="expiry", *, sink=None, writer=None, scope=replay.CAR, end=186):
    """Controller inputs and their order never depend on the observer or its results."""
    if case not in (*replay.CASES, "normal", "short"):
        raise ValueError("unknown_fixture")
    flow = Coordinator(Registry(), scope)
    calls = _Calls(flow.model)
    flow.model = calls
    observer = Observer(sink, writer)
    rows = []
    last = end if case in replay.CASES else min(end, 5)
    for k in range(last + 1):
        if case in replay.CASES:
            frame, events = replay.inputs(k, case, scope=scope)
            if k == 103 and case != "missing_ack":
                events["reply"] = rows[100]["response"]
        else:
            # Short anomaly: HU takeover then recovery. No STOP or interrupt.
            ratio = (None, .45, .2, .8, 1., 1.)[k] if case == "short" else None
            frame = replay.frame(k, ratio, scope=scope)
            events = {"control": Control(scope, scope[1], k, "close")} if k == 5 else {}
        calls.tick = k
        row = flow.step(frame, **events)
        rows.append(row)
        observer.observe(row)
    observer.finish()
    return Trace(rows, list(calls.records()), observer.errors)
