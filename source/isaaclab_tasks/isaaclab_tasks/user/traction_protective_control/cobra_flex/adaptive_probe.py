"""4G-1R design registry. Only scheduling and offline analysis see cohort metadata."""
from dataclasses import dataclass, replace

from .triad import GO, PROBE, STOP, Trial, Traditional

DESIGN = {
    "R1": [1.5, 9.5, 14.5], "R2": [.5, 6.5, 12.5], "R3": [3.5, 5.5, 8.5, 10.5],
    "R4": [2, 7, 12, 14], "R5": [3, 6, 9, 13], "Vnew": [4.5, 11.5], "Hnew": [2.5, 7.5, 13.5]
}
COMMS = {6.5: .005, 8.5: .010, 7: .005, 9: .010, 7.5: .010, 13.5: .010}
ROADS = ("D", "S05", "S09", "L")


def registry():
    rows = {}
    owners = {}

    def add(group, split, mm, delay=0., phase=0.):
        owner = "Hnew" if split == "Hdelay" else split
        if owners.setdefault(mm, owner) != owner or group in rows or mm in (-83, 37):
            raise ValueError("Split collision")
        rows[group] = dict(split=split, offset=mm / 1000, delay=delay, phase=phase)

    for group, mm in (("A", 0), ("Am", -5), ("Ap", 5), ("Ad", 0)):
        add(group, "A0", mm, .005 if group == "Ad" else 0.)
    for split, sizes in DESIGN.items():
        for size in sizes:
            for sign in (-1, 1):
                group = split + ("m" if sign < 0 else "p") + str(int(10 * size))
                add(group, split, size * sign)
                if size in COMMS:
                    add(group + "d", "Hdelay" if split == "Hnew" else split, size * sign, COMMS[size])
                if size in (7, 9):
                    add(group + "p", split, size * sign, phase=.5)
    for group, mm in (("V", -15), ("H1", 15), ("H2", 15), ("Om", -10), ("Op", 10)):
        add(group, "seen", mm, .01 if group == "H2" else 0.)
    return rows


GROUPS = registry()
DEV = frozenset(g for g, c in GROUPS.items() if c["split"] in ("A0", "R1", "R2", "R3", "R4", "R5"))


def admissible(group, seen):
    if group not in DEV or GROUPS[group]["split"] not in seen:
        raise ValueError(f"Development embargo: {group}")


@dataclass(frozen=True)
class Drive(Trial):
    phase: float = 0.
    # Forced suffixes use actual dispatch indices. The optional probe bridge
    # starts at replace_k; duration limits the subsequent replacement only.
    wait: int = 0
    fixed: int = -1
    parent: str = ""
    # Development-only: share a real GO pulse before the probe bridge.
    common_go: int = 0

    def row(self):
        data=super().row()
        if not self.common_go:
            del data["common_go"]  # preserve the original manifest schema
        return data

    def __post_init__(self):
        meta = GROUPS[self.group]
        if (self.offset, self.delay, self.phase) != (meta["offset"], meta["delay"], meta["phase"]):
            raise ValueError("Unregistered physical or communication condition")
        if self.cap not in (.04, .05) or not self.method.isidentifier():
            raise ValueError("Unsupported cap or name")
        if self.task != self.method.endswith("Task") or (self.task and self.mode != "Policy"):
            raise ValueError("Authority and identity disagree")
        if self.fixed != -1 and (self.mode != "Rule" or self.fixed < 1):
            raise ValueError("Fixed timer is a comparator only")
        if not 0<=self.common_go<=self.wait or self.common_go and self.replace_k<0:
            raise ValueError("Common motion only inside a development bridge")
        if self.replace_k != -1:
            if (self.group not in DEV or self.replace_k <= 0 or self.alternative not in (GO, PROBE, STOP)
                    or self.wait < 0 or self.duration <= 0 or not self.parent or self.task
                    or self.mode not in ("Probe", "Policy")):
                raise ValueError("Unregistered branch")
            replace(self, replace_k=-1, alternative=-1, wait=0, parent="",common_go=0)
        else:
            if self.wait or self.alternative != -1 or self.parent:
                raise ValueError("Unexpected intervention")
            super().__post_init__()
        if bool(self.sha) != bool(self.model):
            raise ValueError("Missing checkpoint identity")

    def intervene(self, j, action):
        index = j + 1 - self.replace_k
        if self.replace_k < 0 or not 0 <= index < self.wait + self.duration:
            return False, action
        if index < self.common_go:
            return True, GO
        return True, PROBE if index < self.wait else self.alternative


class Timer:
    """Comparator, never a guard for the learned policy."""
    def __init__(self, count):
        self.count, self.choice = count, None

    def __call__(self, f, u):
        if self.count:
            self.count -= 1
            return PROBE
        if self.choice is None:
            # Single decision using the same specific-force threshold as V2.
            self.choice = GO if f[-1, 22] and f[-1, 0] * 9.81 <= .86 else STOP
        return self.choice


def comparator(route):
    return Timer(route.fixed) if route.fixed > 0 else Traditional()
