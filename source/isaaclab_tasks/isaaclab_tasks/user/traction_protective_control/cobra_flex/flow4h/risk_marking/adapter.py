"""Read-only observations from completed synthetic_offline 4H-0 steps."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ControlView:
    """Fresh event fields are pulses. ACK and permit fields refer to accepted history."""
    scope: tuple[str, str, str]  # vehicle, original forward task, run
    at: float
    tick: int
    hu: bool
    active: bool
    event_id: str | None
    sequence: int | None
    ack_id: str | None
    revoked: bool
    sent_zero: bool
    reverse: bool
    authorized: bool
    back_task: str | None
    ended: str | None
    protection_id: str | None = None
    protection_at: float | None = None
    ack_at: float | None = None
    revoked_at: float | None = None
    first_zero_at: float | None = None
    handoff_at: float | None = None
    source: str | None = None
    issued_tick: int | None = None
    sent_action: str | None = None
    m3: str | None = None
    state: str | None = None


def _seconds(k):
    return None if k is None else k / 20


def snapshot(row):
    """Project just the public fields. No raw observations, proposed ACKs or offers."""
    frame = row["raw"].frame
    vehicle, task, run = row["scope"]
    k = row["tick"]
    if row["mode"] != "synthetic_offline" or frame.scope != row["scope"] or frame.tick != k:
        raise ValueError("unmatched_control_row")
    risk = row["risk"] or {}
    event = row["event"]
    protection = risk.get("event")
    zero = risk.get("first_zero")
    permit = row["permit"]
    sent = row["sent"]
    return ControlView(
        scope=(vehicle, task, run), at=_seconds(k), tick=k, hu=frame.hu_active,
        active=frame.active, event_id=event.event_id if event else None,
        sequence=event.sequence if event else None, ack_id=risk.get("ack_id"),
        revoked=row["revoked"], sent_zero=row["sent_zero"],
        reverse=sent is not None and all(v < 0 for v in sent.wire),
        authorized=row["authorized"], back_task=permit.task if permit else None,
        ended=row["ended"], protection_id=protection.event_id if protection else None,
        protection_at=_seconds(protection.at) if protection else None,
        ack_at=_seconds(risk.get("received")),
        revoked_at=_seconds(risk.get("effective")) if row["revoked"] else None,
        first_zero_at=_seconds(zero[0]) if zero else None, handoff_at=_seconds(row["handoff"]),
        source=sent.plan.source if sent else None, issued_tick=sent.plan.issued if sent else None,
        sent_action=sent.plan.action if sent else None, m3=row["m3"], state=row["state"],
    )


class Observer:
    """Only this side channel catches errors. No return value affects the next step."""

    def __init__(self, sink=None, writer=None):
        self.sink = sink
        self.writer = writer
        self.errors = []

    def observe(self, row):
        if self.sink is not None:
            try:
                self.sink(snapshot(row))
            except Exception as exc:
                self.errors.append(dict(stage="mark", tick=row["tick"],
                                        error=type(exc).__name__, detail=str(exc)))

    def finish(self):
        if self.writer is not None:
            try:
                self.writer()
            except Exception as exc:
                self.errors.append(dict(stage="write", tick=None,
                                        error=type(exc).__name__, detail=str(exc)))
