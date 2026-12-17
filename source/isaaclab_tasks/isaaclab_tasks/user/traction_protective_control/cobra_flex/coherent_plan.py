"""Frozen R5 design. Diagnostic routing is separate from policy inputs."""
from .first_brake import MEDIA, Route
from .sequence_brake import SPEC as PREV

PAIR=("R5-H","R5-HU")
SPEC=dict(start="2026-12-17T17:32:38+08:00",seed=42,wall_s=14400,reserve_s=1800,lease=240,
    primary="R5-HU",matched="R5-H",baselines=["R4-Seq","R4-Long"],physical=PREV["physical"],
    roles="Prior B1 D/O080 positive, O070 B1 approach + same-send measured 120/600 joint successes. Dedup by send. 115 isolated (FirstR2 saw early utility), replay only after both fits. R4-Long misfire, forks and prior weights diagnostic only. No blind data.",
    observation="H unchanged plus 40 columns: k-40..k-1 sent FL FR RL RR /8, valid mean then fraction in 1 5 10 20 40 ticks. Zero extra columns for H. Actor never sees nav, pending, true state, permission or actual time.",
    fitting="CPU float64 inherited FirstR2, zero extended weights; 64x64 tanh bounded head; each new AdamW lr=decay=.001 200 full updates, last only. Per segment .5 mean NLL + .5 worst ceil(5%) mean. O070 equal [60,s-1), s-1, [s,s+119), [s+119,s+599); normalized softmin T=.1 across paths; equal D/O080/O070.",
    physical_runs="One formal reload with two independent trios + timely Z. Separate D/O080 diagnostic override of packet61 only. Seq-Task replay exact old plant if packet-equivalent, fallback only on mismatch. At most one specific contact diagnostic on identified recorder defect.",
    authority="Only stop+replan rising-edge events accepted by local receiver for current vehicle and task. Invalidate at k+1; no automatic reauthorization. Shadow B1; no new mission in simulation.",
    windows=PREV["windows"],qualification=">0.01 N each fraction>=.95 max gap<=.002 both axles all, dry reference and paired. Behavior separate. Strict >.5 next packet. Poses and clearance offline.",
    gates="No joint path: skip fit and dependent evaluations; continue Task and physics. No repairs for performance, only engineering errors with retained evidence. Diagnostics <=45min, no scan, no PPO, no 4F-2, no hardware, stop for review.")


def routes(step,timely=PAIR):
    if step=="taskplay":
        return [Route("R4-Seq-Task",m,"R4-Seq") for m in MEDIA]
    if step=="counter":
        return [Route(name+"-Pulse",m,name) for name in PAIR for m in MEDIA[:2]]
    if step!="play":
        raise ValueError(step)
    result=[]
    for name in PAIR:
        result.extend(Route(name,m,name) for m in MEDIA)
        if name in timely:
            result.append(Route(name+"-Z",network=name,latch=True))
    return result
