"""4F-1R2 development protocol. No registration data are network inputs."""
from .first_brake import MEDIA, Route

MODELS = ("M00", "M01", "M10-R2", "M11", "S11")
EXTRA = (40, 45, 50, 60, 80)
SPEC = {
    "start": "2026-12-17T15:30:30+08:00", "wall_s": 14400, "reserve_s": 1800,
    "seed": 42, "primary": "M11", "baseline": "M00 = verified CF-HC; Z diagnostic only",
    "physics": "4F-1R B1, USD and full kp_x2; 8%, 4m wide, s=.30..2.30; D/O080/O070 only. 20 settling ticks; dt=.5/1/50ms; 60/149 demand ticks.",
    "windows": "raw contact and hold rules unchanged. 1001 endpoints then >=2s uninterrupted. max(9.45,send+6) and send+30 for timely; first error persists; no-send 75 s cap, exit+2 >=30, original edges",
    "A": "Real 5.75 reference until 35.75 evaluation only. 30 short empirical G, rank unequal adjacent G on S/H/quality/filtered, 64x64, 300 steps equal pair logit loss. 6 contiguous groups of 5 omitted; report 39 tick purge. No independent test",
    "fit": "Float64 CPU, 64x64 tanh, 10*tanh(raw/10), original -5 initialization. AdamW .001 decay, 300x.003 then fresh 200x.001, final only. B1 positives from tick 60, 3 equal routes",
    "first": "negative J plus .5 mean per-route absolute detached G-V times BCE(logit, G>V) on all decisions for M10-R2/M11/S11. No survival discount on auxiliary. Retain 6.40 old G",
    "continue": "16 pairs. M00/M10-R2 subtract .5 mean(delta*p), M01/M11/S11 add .5 mean(abs(delta)*BCE(logit,delta>0)); ties zero; divide by count not weight sum",
    "selection": "Autonomous p>.5, one-tick delay. Main before comparisons. Paired Z slot only for predicted timely O070; actual trigger by same independent policy, not schedule. S11 optional. No PPO or recovery.",
    "conditional": "Only timely M11 with clean normal passes and cancelled before confirmation: send tick120, release decisions +40/45/50/60/80. Freeze predictions before new labels. Same short window. One additional M11+ from pre-joint weights, 16+valid new pairs. Never train on 5.75 continuation.",
    "failure": "No invented samples or substitutions, preserve errors, retry engineering only. No blind set; no retuning.",
}


def routes(step, timely=()):
    if step=="long":
        return [Route("Long115", begin=115)]
    if step=="release":
        return [Route(f"Open{d}", begin=120, release=121+d) for d in EXTRA]
    names={"main":["M11"], "comparisons":["M01","M10-R2","S11"], "enhanced":["M11plus"]}[step]
    rows=[]
    for name in names:
        rows.extend(Route(name,m,name) for m in MEDIA)
        if name in timely:
            rows.append(Route(name+"-Z", network=name, latch=True))
    return rows
