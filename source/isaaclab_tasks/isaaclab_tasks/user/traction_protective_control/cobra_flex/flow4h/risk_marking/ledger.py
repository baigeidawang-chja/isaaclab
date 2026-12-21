"""Read-side projection of the event journal. No model, controller or execution imports."""
from .events import EST, encode, micros
from .geometry import Bounds, estimate, project

# Synthetic fixtures only. No tolerance for pairing across control ticks.
STEP_US = 50_000
MAX_STEP_M = .12
UNBOUNDED_DISAGREEMENT_M = .02


def note(row, reason):
    return dict(uid=row["uid"], revision=row["revision"], reason=reason)


def _conflicting(a, b):
    x, y = a["bounds_m"], b["bounds_m"]
    if x is not None and y is not None:
        return x[0] > y[1] or y[0] > x[1]
    return abs(a["point_m"] - b["point_m"]) > UNBOUNDED_DISAGREEMENT_M


class _Section:
    """A single comparable coordinate domain. Never inherit another domain's origin."""

    def __init__(self, route, start, key):
        self.route, self.start, self.key = route, start, key
        self.positions, self.estimates = {}, {}
        self.hints, self.anomaly, self.recovered = set(), set(), set()
        self.pairs, self.candidates = set(), []
        self.results, self.events, self.issues = [], [], []
        self.jump = False
        self.conflict = False
        self.origins = {}

    def location(self, row, t, back):
        v = row["payload"]
        if v["valid"] is not True:
            raise ValueError("invalid_location")
        if self.jump:
            raise ValueError("rebase_required")
        s = project(v["s"], reference=v["reference"], offset_m=v["offset_m"],
                    offset_source=v["offset_source"], straight=v["straight"], unit=v["unit"])
        if t in self.positions:
            raise ValueError("duplicate_location_time")
        if self.positions:
            # Compare only with already received measurements. Never interpolate.
            before = max((i for i in self.positions if i < t), default=None)
            after = min((i for i in self.positions if i > t), default=None)
            for adjacent in (before, after):
                if adjacent is not None:
                    delta = abs(s - self.positions[adjacent]["s"])
                    if delta > MAX_STEP_M * abs(adjacent - t) / STEP_US + 1e-12:
                        self.jump = True
                        raise ValueError("coordinate_jump")
        self.positions[t] = dict(s=s, uid=row["uid"], bounds=v["bounds"], back=back)

    def estimator(self, row, t):
        v = row["payload"]
        if not v["valid"] or type(v["valid"]) is not bool:
            raise ValueError("invalid_estimate")
        values = v["values"]
        if len(values) != len(EST) or any(type(x) not in (int, float) for x in values):
            raise ValueError("invalid_columns")
        est = dict(zip(EST, values))
        if any(not 0 <= est[key] <= 1 for key in ("anomaly", "recovered", "confidence")):
            raise ValueError("invalid_indicator")
        if t in self.estimates:
            raise ValueError("duplicate_estimate_time")
        if est["anomaly"] > .5:
            self.anomaly.add(t)
            self.origins.setdefault(t, (row["revision"], row["uid"]))
        if est["recovered"] > .5:
            self.recovered.add(t)
        self.estimates[t] = (row["uid"], est)

    def pair(self, row, t):
        if t in self.pairs or t not in self.positions or t not in self.estimates:
            return
        pos = self.positions[t]
        if pos["back"] or t not in self.anomaly or self.jump:
            return
        self.pairs.add(t)
        est_id, est = self.estimates[t]
        if est["anomaly"] <= .5:
            raise ValueError("no_local_anomaly")
        if est["confidence"] <= .5:
            raise ValueError("local_label_unusable")
        if not 0 <= est["running_peak_B"] <= 1.6:
            raise ValueError("peak_out_of_domain")
        bounds = pos["bounds"]
        point, limits = estimate(pos["s"], est["rho"],
                                 bounds=None if bounds is None else Bounds(**bounds))
        item = dict(point_m=point, bounds_m=limits, front_m=pos["s"], rho=est["rho"],
                    at=t / 1e6, effective_s=row["effective_s"], revision=row["revision"],
                    refs=[pos["uid"], est_id], error_reason=None if limits else "bounds_unknown")
        self.candidates.append(item)

    def episodes(self):
        """End a pending fragment on recovery. A latched HU is only one signal."""
        groups = []
        for t in sorted(self.origins):
            if not groups or any(groups[-1][-1] < r < t for r in self.recovered):
                groups.append([])
            groups[-1].append(t)
        out = []
        for i, ticks in enumerate(groups):
            until = groups[i+1][0] if i+1 < len(groups) else float("inf")
            recovery = [r for r in self.recovered if ticks[-1] < r < until]
            results = [(t, k) for t, k in self.results if ticks[0] <= t < until]
            passes = [t for t, kind in results if kind == "passed"]
            events = [e for e in self.events if micros(e["at_s"]) in ticks]
            candidates = [c for c in self.candidates if micros(c["at"]) in ticks]
            first = candidates[0] if candidates else None
            for c in candidates:
                c["conflict"] = _conflicting(first, c)
            conflict = (any(c["conflict"] for c in candidates) or bool(events and passes)
                        or any(k == "false_stop" for _, k in results))
            progress = any(ticks[0] <= a < a+STEP_US <= p and a+STEP_US in self.positions
                           and not self.positions[a+STEP_US]["back"]
                           and self.positions[a+STEP_US]["s"] > pos["s"]
                           for p in passes for a, pos in self.positions.items())
            passed = progress and any(r <= p for r in recovery for p in passes)
            seed = min(self.origins[t] for t in ticks)[1]
            out.append(dict(episode_id=self.key + "#" + encode(seed),
                            state="CONFLICT_REVIEW" if conflict else "PROTECTION_PENDING" if events
                            else "PASS_RECORDED" if passed else "PENDING",
                            passage="ANOMALY_PASSED" if passed else "UNKNOWN", events=events,
                            times_s=[t/1e6 for t in ticks], candidates=candidates, entry=first,
                            inferred_m=(first["point_m"], first["front_m"]) if first else None))
        return out

    def render(self):
        first = self.candidates[0] if self.candidates else None
        evidence = self.hints | self.anomaly
        episodes = self.episodes()
        passed = [t for t, kind in self.results if kind == "passed"]
        times = sorted(self.positions)
        forward = [t for t in times if not self.positions[t]["back"]]
        segments = []
        for a, b in zip(times, times[1:]):
            left, right = self.positions[a], self.positions[b]
            if b - a != STEP_US or left["back"] != right["back"]:
                continue
            lo, hi = sorted((left["s"], right["s"]))
            if lo < hi:
                segments.append(dict(span_m=(lo, hi), times_s=(a / 1e6, b / 1e6),
                                     phase="retreat" if left["back"] else "forward",
                                     anomaly=a in self.anomaly and b in self.anomaly,
                                     refs=(left["uid"], right["uid"])))
        # Completion must follow observed forward progress. A gap cannot certify a traversal.
        progress = any(s["phase"] == "forward" and s["times_s"][1] <= p / 1e6
                       and self.positions[micros(s["times_s"][1])]["s"] == s["span_m"][1]
                       for p in passed for s in segments)
        continuous = (len(forward) >= 2 and forward[0] == self.start
                      and all(b - a == STEP_US for a, b in zip(forward, forward[1:]))
                      and all(self.positions[b]["s"] >= self.positions[a]["s"]
                              for a, b in zip(forward, forward[1:])))
        passage = "UNKNOWN"
        if episodes and all(e["passage"] == "ANOMALY_PASSED" for e in episodes):
            passage = "ANOMALY_PASSED"
        elif (not evidence and passed and progress and continuous and not self.issues
              and all(t in self.estimates for t in forward)
              and any(0 <= p - forward[-1] <= STEP_US for p in passed)):
            passage = "NORMAL_ONCE"
        conflict = self.conflict or any(e["state"] == "CONFLICT_REVIEW" for e in episodes)
        status = ("CONFLICT_REVIEW" if conflict else "PROTECTION_PENDING" if self.events
                  else "PASS_RECORDED" if passage != "UNKNOWN"
                  else "PENDING" if evidence else "UNKNOWN")
        quality = ("UNLOCATED" if not forward else "TRACK_ONLY" if not first else
                   "POINT_ONLY" if first["bounds_m"] is None else "BOUNDED")
        why = None
        if not first:
            if self.issues:
                why = self.issues[-1]["reason"]
            elif not self.anomaly:
                why = "no_explicit_anomaly"
            else:
                why = "no_matching_location" if not forward else "no_aligned_pair"
        return dict(section_id=self.key, episodes=episodes, identity_conflict=self.conflict,
                    route=self.route, evidence=status, passage=passage,
                    protection=bool(self.events), events=self.events, entry=first, entry_reason=why,
                    candidates=self.candidates, quality=quality, issues=self.issues,
                    inferred_m=None if not first else (first["point_m"], first["front_m"]),
                    segments=segments,
                    points=[dict(at_s=t / 1e6, s_m=self.positions[t]["s"],
                                 phase="retreat" if self.positions[t]["back"] else "forward",
                                 ref=self.positions[t]["uid"]) for t in times],
                    hu_s=sorted(t / 1e6 for t in self.hints),
                    recovery_s=sorted(t / 1e6 for t in self.recovered),
                    results=[(t / 1e6, kind) for t, kind in self.results],
                    planar=dict(frame=self.route["frame"], pose=None, left_track=None,
                                right_track=None, uncertainty=None))


class _Attempt:
    def __init__(self, row):
        v = row["payload"]
        self.scope = v["scope"]
        vehicle, task, run = self.scope
        self.key = encode([run, vehicle, task])
        self.sections = [_Section(v["route"], micros(v["at"]), self.key + "/1")]
        self.updates = 1
        self.actions = []
        self.handoff = self.back_task = self.ack = self.ended = None
        self.last_control = -1
        self.hu = False

    def control(self, row, t, s):
        v = row["payload"]
        if t <= self.last_control:
            raise ValueError("control_out_of_order")
        self.last_control = t
        if v["authorized"] and self.handoff is None:
            if not (v["back_task"] and v["ack_id"] and v["revoked"] and v["protection_id"]):
                raise ValueError("unlinked_handoff")
            self.handoff = t
            self.back_task = v["back_task"]
        if self.handoff is None and self.ended is None:
            if v["hu"] and not self.hu:
                s.hints.add(t)
                s.origins.setdefault(t, (row["revision"], row["uid"]))
            self.hu = v["hu"]
            if v["event_id"]:
                if (v["event_id"] != v["protection_id"] or not v["sequence"]
                        or v["event_id"] != f"{self.scope[0]}/{self.scope[1]}/{v['sequence']}"):
                    raise ValueError("protection_mismatch")
                s.events.append(dict(id=v["event_id"], sequence=v["sequence"],
                                     at_s=v["at"], ref=row["uid"]))
                s.anomaly.add(t)
                s.origins.setdefault(t, (row["revision"], row["uid"]))
        if v["ack_id"]:
            self.ack = v["ack_id"]
        if v["ended"] and self.ended is None:
            self.ended = t, v["ended"]
        if (v["event_id"] or v["ack_at"] == v["at"] or v["revoked_at"] == v["at"]
                or v["first_zero_at"] == v["at"] or v["handoff_at"] == v["at"]
                or v["reverse"] or (v["sent_zero"] and v["source"] == "M3")
                or (self.ended and self.ended[0] == t)):
            self.actions.append(dict(ref=row["uid"], at_s=v["at"], source=v["source"],
                                     action=v["sent_action"], zero=v["sent_zero"], reverse=v["reverse"],
                                     event=v["protection_id"], ack=v["ack_id"], end=v["ended"],
                                     revoked=v["revoked"], authorized=v["authorized"]))

    def apply(self, row):
        t = micros(row["occurred_s"])
        s, v, kind = self.sections[-1], row["payload"], row["type"]
        reason = row["rejected"]
        if reason:
            if reason == "id_conflict":
                s.conflict = True
            raise ValueError(reason)
        if t < s.start:
            raise ValueError("prior_coordinate_epoch")
        if kind == "Start":
            raise ValueError("attempt_already_opened")
        if kind == "Rebase":
            if (self.handoff is not None or self.ended or t <= max(s.positions, default=s.start)
                    or t < self.last_control or v["route"] == s.route):
                raise ValueError("invalid_rebase")
            self.sections.append(_Section(v["route"], t, self.key + "/" + str(len(self.sections)+1)))
        elif kind == "Result":
            if v["kind"] not in ("progress", "passed", "false_stop"):
                raise ValueError("unknown_result")
            s.results.append((t, v["kind"]))
        elif kind == "ControlView":
            self.control(row, t, s)
        else:
            if v["route"] != s.route:
                raise ValueError("coordinate_mismatch")
            if self.ended and t > self.ended[0]:
                raise ValueError("after_end")
            back = self.handoff is not None
            if back and (t < self.handoff or kind == "Estimate"):
                raise ValueError("forward_frozen")
            if kind == "Location":
                s.location(row, t, back)
            elif kind == "Estimate":
                s.estimator(row, t)
        if self.handoff is None:
            s.pair(row, t)
        self.updates += 1

    def render(self):
        return dict(scope=self.scope, attempt_id=self.key, updates=self.updates,
                    sections=[s.render() for s in self.sections], disposition=self.actions,
                    ack_id=self.ack, back_task=self.back_task,
                    handoff_s=None if self.handoff is None else self.handoff / 1e6,
                    ended=None if not self.ended else self.ended[1],
                    physical=dict.fromkeys(("success", "support", "exit", "accuracy", "stopped",
                                            "contact", "hold", "reentry"), "NOT_EVALUATED"))


def materialize(records):
    attempts, rejected = {}, []
    retreats = set()
    revision = 0
    for row in records:
        revision = row["revision"]
        key = tuple(row["payload"]["scope"])
        attempt = attempts.get(key)
        if attempt is None:
            if key in retreats:
                rejected.append(note(row, "retreat_is_not_approach"))
            elif row["type"] != "Start" or row["rejected"]:
                rejected.append(note(row, row["rejected"] or "missing_forward_start"))
            else:
                attempts[key] = _Attempt(row)
        else:
            try:
                attempt.apply(row)
                if attempt.back_task:
                    retreats.add((key[0], attempt.back_task, key[2]))
            except ValueError as exc:
                issue = note(row, str(exc))
                rejected.append(issue)
                attempt.sections[-1].issues.append(issue)
    items = [a.render() for a in attempts.values()]
    parts = [part for a in items for part in a["sections"]]
    return dict(revision=revision, attempts=items, rejected=rejected,
                approaches=len(items), updates=sum(a["updates"] for a in items),
                segments=sum(len(s["segments"]) for s in parts),
                episodes=sum(len(s["episodes"]) for s in parts),
                marked=sum(s["evidence"] != "UNKNOWN" for s in parts))
