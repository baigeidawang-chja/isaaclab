"""4G-0 closed study. Route metadata is not a model input."""
from dataclasses import dataclass, asdict
import numpy as np

LENGTHS = dict(D=2000, S05=77, S07=107.8, S09=138.6, L=2000, P=2000, SL=2000, SR=2000)
FULL = ["D","S05","S09","L","P"]
SPLIT = ["SL","SR"]
FAMILY = ["A1","AF","AS","A4"]
OFFSET = dict(A=0., V=-.01, H=.01, H7=0., HD=.01)
START = "2026-12-18T18:57:10+08:00"
SPEC = dict(start=START,wall_s=43200,reserve=2700,lease=240,seed=42,version="4G0/1",
    lengths_mm=LENGTHS,offset=OFFSET,HD="only mirror +10ms, R0 otherwise",
    geometry="uniform 8%, -3/.30/.377/.4078/.4386/2.30/8; central halves +y left. Bridge three slabs. Only material assignment changes; check centers and vertical load separately",
    identity="USD G01 kp_x2 linear 0.5/1/50ms, 1s settle; 0/60/149 ticks B1; no reverse except fresh restricted isolated R2 or eligible transfer",
    horizon="4E1R exact boundary, local and common 2.30, min(75,max(30,common+2)); stops first sent+30, short max(9.45,send+6); own observed windows only",
    passage="4E1R full common recovery 20 ticks .19-.21 after exit and step, no reentry; local exit+2, own target ±.01 separately. Split: track sign per wheel, no swaps. No new yaw/lateral gate besides existing edge and dry. Near <=.01 for 10 ticks after 4s",
    protection="R7 causal request/accept/send after front before rear, rear clearance>0, upstream effective support, no strip; 1001 samples, 2s follow and no interruption. Separate contact and matching qualifications",
    loads="world Z>.01N >=95%, gap<=2ms both axles 100%; tile sum check 1e-4N; original gate incl 1s common for dry, short structural NA, alternate ordered axles + task + heading + prefix + loads; full common dry still reported",
    prefix="4E1R raw/settle/PI 1e-6; wire 1e-8 rx/nav 1e-7 flags and timestamps exact. Check through last pre-action, cross-road to 60mm before and to first different loaded tile; raw mismatch quarantine",
    information="received post-clear fresh wheel >=1 unit or current IMU abs delta >1e-7 vs L; no ground-truth trigger. Descriptive first and persistent 2 ticks; V replication separate. earliest send k+1; no transferable deadline",
    brakes="coarse every 3 ticks from 116 through 146, include HU, detect and refine to singles around changes, no interpolation. HU-triggered .05 cap held diagnostic if <=3 ticks or unknown margin. Recheck its own grid",
    mirror="B1 and lagged F projected mean/front-rear/left-right/full + HU. upgrade only both improved with no safety/exit/progress loss, beyond dry contrasts; numeric abs tolerance 1e-6 for y/yaw and progress, .5ms exit. If inactive, one balanced common .8 vs ±.2 axle and side ratios 1s at first positive demand increase; development diagnostic only",
    grouping="A labels and scaling only, V selects, H7/HD/H once after lock. Historical blind patrol reserved -.083,+.037/.42,.63/16.35,18.25 excluded.",
    learning="Only successful counterfactuals with observed alternative failures for strong control labels. Else B1 75s common success probe 40 frames shifted u and received sensors; commands/current/history/no-u. 42 primary 43/44 sensitivity. No H labels, no training after lock",
    priority="authority, protection rear and hold before false stops, common recovery, worst mirror and robustness, then cost. No eligible model => diagnostic primary history42 only plus ablations. Never reselect on H",
    recovery="90min max A-only joint support on old observed neighborhood. Single M3-Margin family 500+5x200, 42/43/44. T53 C50 Odo75 M3 frozen. New grants per car, no old task release",
    tasks=["identity","bridge","full","split","brakes","probe if indicated","margin","learning","A","V","freeze","H","conditional handoff","CPU audit","plots","chapters","expire"])


def layout(road, bridge=False):
    if road not in LENGTHS:
        raise ValueError(road)
    rows=[("approach",-3.,.30,-2.,2.,"D")]
    edges=[.30,2.30] if bridge else [.30,.377,.4078,.4386,2.30]
    for j,(a,b) in enumerate(zip(edges,edges[1:])):
        for side,y,z in ([("",-2.,2.)] if bridge else [("L",0.,2.),("R",-2.,0.)]):
            low=road!="D" and b<=.30+LENGTHS[road]/1000+1e-10 and (road not in SPLIT or side==road[-1])
            material=("O080" if road=="P" else "O070") if low else "D"
            rows.append(("strip" if bridge else f"band{j}{side}",a,b,y,z,material))
    return rows+[("exit",2.30,8.,-2.,2.,"D")]


@dataclass(frozen=True)
class Case:
    group: str
    road: str
    method: str
    bridge: bool=False

    def __post_init__(self):
        allowed={"H7":["S07"],"HD":["D",*SPLIT]}.get(self.group,FULL+SPLIT)
        if self.group not in OFFSET or self.road not in allowed:
            raise ValueError("split violation")
        if self.bridge and (self.group!="A" or self.road not in ["D","L"]):
            raise ValueError("bridge outside design")

    @property
    def key(self):
        return "-".join(["old" if self.bridge else self.group,self.road,self.method])

    def row(self):
        return asdict(self)


def matrix(group,roads,methods,bridge=False):
    return [Case(group,m,b,bridge) for m in roads for b in methods]


def fixed():
    return dict(bridge=matrix("A",["D","L"],["B1","HU"],True),
                main=matrix("A",FULL,["B1","HU","Task"])+matrix("A",SPLIT,["B1","HU",*FAMILY])
                     +matrix("A",["D"],FAMILY),
                coarse=matrix("A",["L"],[f"B{k}" for k in range(116,147,3)]))


def projection(candidate,method):
    from .coordination import project
    ratios=project(candidate,dict(A1="F-N1",AF="F-N2",AS="F-NS",A4="F-N4")[method],0)
    assert abs(np.mean(ratios)-np.mean(candidate))<1e-10
    return ratios


def observed_frames(history, rows, done, interval=None):
    """Consume the whole last interval even when the passage scorer has terminated."""
    from .coordination import stack
    live=~done if interval is None else interval
    return stack(history,rows,live)
