"""Read-only intersection in one comparable coordinate domain, never an action or route."""
from dataclasses import asdict

from .events import Route
from .geometry import cover


def _overlaps(left, right):
    return any(max(a, c) < min(b, d) for a, b in left for c, d in right)


def _entry_hit(item, lo, hi):
    limits = item["bounds_m"]
    return (lo <= item["point_m"] < hi or
            (limits is not None and limits[0] < hi and lo <= limits[1]))


def intersect(view, vehicle, route, lo, hi):
    if type(route) is not Route or not isinstance(vehicle, str) or not vehicle.strip():
        raise ValueError("query_scope_required")
    target = asdict(route)
    tracks, abnormal, inferred, retreat = [], [], [], []
    ids, refs, risks, conflicts, unlocated = [], [], [], [], []
    passes, warnings = [], []
    for attempt in view["attempts"]:
        if attempt["scope"][0] != vehicle:
            continue
        key = attempt["attempt_id"]
        for section in attempt["sections"]:
            if section["route"] != target:
                continue
            front = {p["at_s"]: p for p in section["points"] if p["phase"] == "forward"}
            points = [p for p in front.values() if lo <= p["s_m"] < hi]
            spans = [p for p in section["segments"] if p["phase"] == "forward"]
            seen = cover([p["span_m"] for p in spans], lo, hi)[0]
            retreat.extend(p["span_m"] for p in section["segments"] if p["phase"] == "retreat")
            tracks.extend(seen)
            matched = []
            for episode in section["episodes"]:
                times = set(episode["times_s"])
                for event in episode["events"]:
                    if event["at_s"] not in front:
                        unlocated.append(dict(attempt=key, event=event["id"], ref=event["ref"],
                                              reason="no_location_at_protection"))
                signal = [p["s_m"] for p in points if p["at_s"] in times]
                evidence = [s["span_m"] for s in spans
                            if s["anomaly"] and times.issuperset(s["times_s"])]
                hints = cover(evidence, lo, hi)[0]
                approx = episode["inferred_m"]
                guess = cover([approx] if approx else [], lo, hi)[0]
                hits = [c for c in episode["candidates"] if _entry_hit(c, lo, hi)]
                if not (hints or guess or signal or hits):
                    continue
                matched.append(episode["episode_id"])
                abnormal.extend(hints)
                inferred.extend(guess)
                events = [e["id"] for e in episode["events"]]
                risks.append(dict(attempt=key, episode=episode["episode_id"], events=events,
                                  evidence=episode["state"], entry=episode["entry"],
                                  position_quality=section["quality"],
                                  candidates_hit=hits, protection=bool(events)))
                if events:
                    warnings.append((key, hints + guess, signal))
                if episode["state"] == "CONFLICT_REVIEW":
                    conflicts.append(dict(attempt=key, episode=episode["episode_id"],
                                          basis="within_interaction"))
            if not (seen or points or matched):
                continue
            if key not in ids:
                ids.append(key)
            refs.append(dict(attempt=key, section=section["section_id"],
                             passage=section["passage"], episodes=matched,
                             samples=[p["ref"] for p in points]))
            if section["passage"] != "UNKNOWN" and seen:
                passes.append((key, seen))
            if section["identity_conflict"]:
                conflicts.append(dict(attempt=key, basis="id_conflict"))
    for warning, spans, points in warnings:
        for passed, seen in passes:
            if passed != warning and (_overlaps(spans, seen)
                                      or any(a <= x < b for x in points for a, b in seen)):
                conflicts.append(dict(attempt=warning, other=passed, basis="protection_and_passage"))
    observed, blank = cover(tracks, lo, hi)
    # Only the unobserved remainder can be labelled as inferred-only.
    inferred_only = [part for left, right in blank for part in cover(inferred, left, right)[0]]
    return dict(vehicle=vehicle, route=target, window_m=(lo, hi),
                status="CONFLICT_REVIEW" if conflicts else "EVIDENCE" if ids else "UNKNOWN",
                observed_m=observed, uncovered_m=blank,
                observed_length_m=sum(b-a for a, b in observed),
                uncovered_length_m=sum(b-a for a, b in blank),
                anomaly_m=cover(abnormal, lo, hi)[0], inferred_m=tuple(inferred_only),
                retreat_m=cover(retreat, lo, hi)[0], attempts=len(ids), references=refs,
                hints=risks, conflicts=conflicts, unlocated=unlocated,
                revision=view["revision"])
