"""Frozen experiment roles for 4F-1R6. No decision timing in any actor."""
from dataclasses import asdict, dataclass
from copy import deepcopy
from .coherent_plan import SPEC as PRIOR, MEDIA

START="2026-12-17T18:16:15+08:00"
CHANGES={"R0":(0.,0.,0.),"R1":(.5,0.,0.),"R2":(0.,.010,0.),"R3+":(0.,0.,.020),"R3-":(0.,0.,-.020)}
SPEC=dict(start=START,seed=42,wall_s=14400,reserve_s=1800,lease=240,
    physical=PRIOR["physical"],observations=PRIOR["observation"],windows=PRIOR["windows"],
    qualification=PRIOR["qualification"],mission=PRIOR["authority"],changes={k:list(v) for k,v in CHANGES.items()},
    units="phase in slots, additional RX latency s, uphill root translation m",
    training="R5 sealed full batch only. Resume each actor+AdamW from epoch 200 once, same ordered six segments, objective and CPU float64. Audit 200 before 100 updates. Freeze last 300, no retuning.",
    roles="HU-200 system primary. H-200/300 matched ablations, HU-300 challenger; R4-Seq historical. No blind data. No reverse. No hardware.",
    promotion="Before perturbations retain HU-300 as pure priority only if both normal, pulse clean and timely continuous dual-window O070 without loss of lead or clearance vs HU-200. Report H separately. Freeze both regardless.",
    evidence="R5 gates unchanged. Full raw endpoints. Require intact prefix, receiver, no false requests or added near stops, no rear crossing/strip loading, timely report, continuous zero and strict first confirmation, >=2s followup. Separate physical/dry/full qualification.",
    scope="Replay tasks until first unequal packet, then restart from spawn if needed. Per perturbation B1+both HU pure and paired tasks; task final sequence compared to independent Z. One additional R0 contact configuration only. Repair engineering errors only, no retries on performance. No posterior selection or 4F-2.")


def timing(original,case):
    cfg=deepcopy(original)
    phase,lag,_=CHANGES[case]
    cfg["phase_offset_s"]=cfg.get("phase_offset_s",0.)+phase*cfg["slot_s"]
    cfg["receive_latency_s"]+=lag
    return cfg


@dataclass(frozen=True)
class Route:
    case:str
    material:str
    network:str
    mode:str="pure"

    @property
    def method(self):
        return self.case+"_"+self.network+"_"+self.mode

    @property
    def key(self):
        return self.material+"-"+self.method

    def row(self):
        return asdict(self)


def routes(s):
    if s=="nominal":
        return [Route("R0",m,name,mode) for name in ("H-300","HU-300")
                for mode,roads in [("pure",MEDIA),("Z",MEDIA[2:]),("pulse",MEDIA[:2])] for m in roads]
    if s=="stress":
        return [Route(case,m,name,mode) for case in list(CHANGES)[1:]
                for name in ("B1","HU-200","HU-300") for m in MEDIA
                for mode in (["pure"] if name=="B1" else ["pure","task"])]
    if s=="points":
        return [Route("R0",m,"B1") for m in MEDIA]
    if s=="fallback":
        return [Route("R0",m,name,"task") for name in ("HU-200","HU-300") for m in MEDIA]
    raise ValueError(s)
