"""Independent synthetic authority. No ground truth or scoring interface."""
from dataclasses import dataclass, replace
from flow4h.exploration.mission import Grant, Message, Site
from flow4h.exploration.paths import Pose, Road


@dataclass(frozen=True)
class Rules:
    fault: str = ""
    confirmations: tuple = ("exit", "stopped", "back_closed")
    road: Road = Road()
    delay: int = 1


class Upper:
    def __init__(self, rules):
        self.rules = rules
        self.sequence = 0
        self.level = 0.
        self.credential = None

    def site(self, m, now):
        bad = self.rules.fault
        pose = Pose(0., self.level, now, now+2)
        clear = True
        if bad == "missing_pose" or (bad == "lost_pose" and m.state == "APPROVED"):
            pose = None
        elif bad == "stale_pose" and now > 2:
            pose = replace(pose, at=now-2, end=now)
        elif bad == "reference":
            pose = replace(pose, reference="unknown")
        elif bad == "version" and m.state == "APPROVED":
            pose = replace(pose, version="v2")
        if bad == "lost_clear" and m.state == "APPROVED":
            clear = False
        domain = replace(m.target, direction="down") if bad == "wrong_domain" else m.target
        return Site(pose, self.rules.road, clear, "v1", domain)

    def issue(self, m, now, kind, **kw):
        self.sequence += 1
        return Message(m.scope, m.goal, self.sequence, now, kind, **kw)

    def events(self, m, now):
        bad = self.rules.fault
        req = m.request
        if m.state == "VERIFY":
            delay = now - m.closed_at
            if 1 <= delay <= len(self.rules.confirmations):
                kind = self.rules.confirmations[delay-1]
                return (self.issue(m, now, kind, back_task=m.back,
                                   ack="fake" if bad == "false_ack" else m.ack),)
        if m.state == "PASS" and bad != "no_pass":
            return (self.issue(m, now, "pass"),)
        if m.state == "GOAL" and bad != "no_goal":
            return (self.issue(m, now, "goal_complete", request=req,
                               task=m.origin[1] if bad == "reuse_goal" else "goal/new"),)
        if m.state == "BID" and now-req.at == self.rules.delay:
            if bad == "silent":
                return ()
            if bad == "deny":
                return (self.issue(m, now, "deny", request=req),)
            task = "approach/" + req.uid
            name = "shift/" + req.uid
            g = Grant(req, task, name, now, now+240)
            if bad == "expired":
                g = replace(g, end=now+1)
            elif bad == "early":
                g = replace(g, start=now+2)
            elif bad == "reused_task":
                g = replace(g, task=m.origin[1])
            elif bad == "reuse_reverse_nonce":
                g = replace(g, nonce=m.scope[1]+"/reverse-once")
            elif bad == "reuse_grant" and self.credential:
                g = replace(g, nonce=self.credential.nonce)
            elif bad == "wrong_version":
                g = replace(g, request=replace(req, version="v2"))
            elif bad == "wrong_source":
                g = replace(g, source="unknown")
            self.credential = g
            approval = self.issue(m, now, "approve", request=req, grant=g)
            if bad == "foreign":
                return (replace(approval, scope=("other", *m.scope[1:])),)
            if bad == "duplicate":
                return approval, approval
            if bad == "same_tick":
                return approval, self.issue(m, now, "start", request=req, grant=g)
            return (approval,)
        if m.state == "APPROVED" and bad not in ("no_start", "same_tick"):
            begin = self.issue(m, now, "start", request=req, grant=self.credential)
            if bad == "cancel_start":
                return begin, self.issue(m, now, "cancel", request=req, grant=self.credential)
            if bad == "duplicate":
                return begin, begin
            return (begin,)
        if m.state == "SHIFT":
            if bad == "cancel_after":
                return (self.issue(m, now, "cancel", request=req, grant=self.credential),)
            if now == m.starts[-1][0]+2 and bad != "no_arrival":
                return (self.issue(m, now, "arrived", request=req, grant=self.credential),)
        return ()
