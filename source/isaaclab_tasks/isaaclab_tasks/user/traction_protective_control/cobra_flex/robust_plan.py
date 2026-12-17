"""4F-1R7 preregistration. No network access to case, schedule or evaluation metadata."""
from copy import deepcopy
from .settled_plan import SPEC as PRIOR, Route, MEDIA, CHANGES as KNOWN

MODEL="HU-Robust"
REFERENCE="HU-300"
VIEWS=tuple((phase,delay) for phase in (0.,.25,.75) for delay in (0.,.005,.015))
WEIGHTS=(.5,)+(.0625,)*8
CHANGES={**KNOWN,"C1":(.5,.010,0.)}
LENGTHS=(540,540,76,1,119,480)
SPEC=dict(PRIOR,start="2026-12-17T19:10:41+08:00", changes={k:list(v) for k,v in CHANGES.items()},
    views=[[*v,w] for v,w in zip(VIEWS,WEIGHTS)],wheel_limit_s=2700,
    training="One FirstR2 HU expansion only. Seed42 CPU double AdamW .001/.001 full batch 300 updates final only; D O080 O070 equal; four danger parts equal; within each half mean half worst ceil5%.",
    roles="HU-300 frozen; HU-Robust candidate; HU-200/H-300 historical only. 4 original sources only, 1756 decisions/view.",
    promotion="Before C1 require R1,R2 pure timely sustained 600 safe, R0 dual pass, all normals including task, both Pulse clean, R3 both safe without redrive, R3+ no earlier-than-entry action or clearance loss vs exact HU-300. Otherwise retain reference.",
    scope="Development: 37 slots; lock judgement before C1 (17 slots). No early holdout replay. No retry on performance. No reverse, no release, no external test, no 4F-2. Original R6 endpoints; see sealed instructions.")


def shifted_timing(original,phase,delay):
    cfg=deepcopy(original)
    cfg["phase_offset_s"]=cfg.get("phase_offset_s",0.)+phase*cfg["slot_s"]
    cfg["receive_latency_s"]+=delay
    return cfg


def timing(original,case):
    return shifted_timing(original,*CHANGES[case][:2])


def routes(s):
    if s not in ("dev","c1"):
        raise ValueError(s)
    held=s=="c1"
    controls=[Route("C1",m,"B1") for m in MEDIA] if held else []
    drives=[Route(c,m,name,mode) for c in (["C1"] if held else KNOWN)
            for name in ((REFERENCE,MODEL) if held else (MODEL,))
            for mode,roads in [("pure",MEDIA),("task",MEDIA),("Z",MEDIA[2:])] for m in roads]
    return controls+drives+([] if held else [Route("R0",m,MODEL,"pulse") for m in MEDIA[:2]])


def require_freeze(stages):
    if not {"freeze","fit","reload","dev"}<=set(stages):
        raise ValueError("C1 embargo: missing development decision")
