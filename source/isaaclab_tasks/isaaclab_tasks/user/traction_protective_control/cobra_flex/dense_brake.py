"""4F-1R3 protocol. These routes schedule physical counterfactuals, never actor features."""
from dataclasses import dataclass
from .first_brake import Route, MEDIA

LATE = (57,63,84,91,100)
MAIN = "R3-Dense"
BASE = "R3-Base"
OPTION = {"conflict": "R3-Mask", "late": "R3-Late"}
SPEC = dict(
    start="2026-12-17T16:10:47+08:00", wall_s=14400, reserve_s=1800, lease=240, seed=42,
    primary=MAIN, baseline=BASE, old="4F1R2 M11 and joint initialization FirstR2",
    physics="Identical B1, 8%, 4m x [.30,2.30]; D .8/.6, O080 .10/.08, O070 .10/.07. USD five-body 2.375kg L=.154; full G01_kp_x2 linear .080Nm. Reset from root. dt=.5/1/50ms; settle 20; 60/149 ticks.",
    input="H (40x23). Same R2 fit tensors; receiver probability checks restore float32 IMU and round_trip. No clock, command, queue, truth, action or material inputs.",
    train="CPU float64, 64x64 tanh 10*tanh(z/10), AdamW 200 full batch .001 decay .001; fixed last. Three equal routes -J + .5 mean BCE weighted by detached abs(G-V), plus .5 mean over four send groups of mean abs(deltaU) BCE. No 6.00 supplements or 5.75 continuation.",
    physical="Seal M11 at 129..139 before new release outcomes. Reuse 0,10; restore own B1 at 131..139 through tick248. TwoPacket positive only 135/136 after 129, to tick728; no training. Gate invalid prefixes/edges.",
    groups="R3-Base: 4x4. R3-Dense: 4,13,4,4 if complete. Old G includes endpoint penalty. Mask only exact conflicting baseline auxiliary rows; no denominator change.",
    windows="Original rear centers/upstream, all endpoints, 1001 samples, 2s observation; max(9.45,send+6) and send+30. Sole zero requests apply one interval later. Exit+2 at least 30, 75s cap, scene edge. Old contact gate unchanged.",
    optional="After verdict: 1 same physical interruption despite continuous zero: diagnose only; 2 late, false or pre-confirm cancel with exact conflict: mask; 3 timely 6.45 normal-safe confirmed then cancel by short end: late 5 offsets. Otherwise none. No other training.",
    independence="development only, zero blind. No PPO or recovery, no changes to actuator or contact."
)


@dataclass(frozen=True)
class DenseRoute(Route):
    def decision(self,t,prob):
        if self.method=="TwoPacket":
            return t+1>=129 and t+1 not in (135,136)
        return super().decision(t,prob)


def routes(step,models=(),timely=()):
    if step=="branches":
        return [DenseRoute(f"Early{k}",begin=129,release=130+k) for k in range(1,10)]+[DenseRoute("TwoPacket",begin=129)]
    if step=="late":
        return [DenseRoute(f"Late{k}",begin=129,release=130+k) for k in LATE]
    result=[]
    for name in models:
        result.extend(DenseRoute(name,m,name) for m in MEDIA)
        if name in timely:
            result.append(DenseRoute(name+"-Z",network=name,latch=True))
    return result


def select_extra(*,continuous_break,normal,timely,conflict,send,release,confirm,rear):
    if continuous_break:
        return "diagnose"
    valid=confirm is not None and (rear is None or confirm<rear)
    early=release is not None and (confirm is None or release<confirm)
    if conflict and (not normal or not timely or early):
        return "conflict"
    if normal and timely and send==6.45 and valid and release is not None and confirm<=release<12.45:
        return "late"
    return "none"
