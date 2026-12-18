"""Registered 4F-2A-R2 simulation-only design. W is indexed by physical sends."""
from dataclasses import asdict, dataclass
from .retreat_plan import SOURCES, HASH, timing, CHANGES

A=[[0,0],[21,5],[15,2],[15,4],[29,2],[29,4],[9,3],[25,5],[35,3]]
V=[[12,4],[23,3],[31,5]]
H=[[6,3],[18,5],[27,4],[38,6]]
DEV=["P01","P06"]
ARCH=["M0","M1","M2","M3","Mask"]
OLD="642b27dc80b0f829ef3ba3c645d7359ab8f578dd6ce8026c52d71612fc0c342d"
SPEC=dict(start="2026-12-18T15:07:13+08:00",wall_s=43200,reserve_s=3600,lease=240,
    sources=SOURCES,weights=HASH,L_old=OLD,
    matrix=dict(A=A,V=V,H=H,G="P01 P06 R2 nominal + P01 W21x5; repeat selected P01 P06",
                development=DEV,embargo="R2 only after lock; H never fitted or selected"),
    tasks=["verify history, mock dispatch", "sample missing A from birth", "fit and reload, A physical",
           "correct real paired failures, retain initial", "A baselines then seal V", "rank V, other seeds",
           "freeze then G/H only once; no feedback", "raw audit, regressions, figures, chapters, disclosure, close"],
    failure="retain rejection; repair only affected engineering stage; skip missing evidence, not other arms",
    score="unchanged 4F2AR S/M/C; primary M + whole C without hazard; signed response vs same Z/Z2",
    choices="P06 43..48, W21 43..48 and T46; A anchors C43/46/48; +/-1..2 and stop controls; extend to 52 only per instructions",
    traditional="T43/46/49/51/53 and measured 43..48; C43..48, two best each to V, Odo 25/50/75 percentiles of A qualified transitions",
    features="31 prior channels M1; M0 mask sensors; M2 add immutable request-anchored 40+60 history, Mask early commands only; M3 add encoder increments and residuals",
    train="A only, same CPU float64 GRU32, AdamW lr.003 wd.0001 clip1 500 terminal; up to five paired rounds +200 lr.001; stop two unproductive; primary42,43/44 after V",
    loss_weights="visible unique histories; omit unobservable conflicts/overridden/gap samples. paired sole viable 2, single demonstration 1, multi-action preference .5 if >=1mm less overrun, else tie masked. four equal groups with tail 5%",
    ordering="exclude unsafe, prefer both unperturbed, then worst-side V count, total, severity, max and median common overrun, drift, confirmation, parameters, name; no adaptive H",
    common="physical solver .5ms; servo 1ms; tick50ms; inherited j0 zero; decisions 0..298 send 1..299; no reinitialization",
    method_names=ARCH)

@dataclass(frozen=True)
class Job:
    entry:str
    kind:str
    s:int=0
    d:int=0
    n:int=0
    threshold:float=0.
    model:str=""
    sha:str=""
    seed:int=42
    sequence:str=""
    anchor:int=0
    tag:str=""

    def __post_init__(self):
        if self.entry not in SOURCES or self.kind not in ARCH+["L_old","C","T","Odo","Sample","Z","Z2"]:
            raise ValueError("Unknown route")
        if [self.s,self.d] not in A+V+H:
            raise ValueError("Unregistered window")
        if self.learned and (not self.model or len(self.sha)!=64 or self.seed not in (42,43,44)):
            raise ValueError("Missing model")
        if self.kind=="L_old" and self.sha!=OLD:
            raise ValueError("Wrong legacy model")
        if self.kind in ("C","T") and not 1<=self.n<=56:
            raise ValueError("Bad target")
        if self.kind=="Sample" and (len(self.sequence)!=299 or set(self.sequence)-set("RH")):
            raise ValueError("Bad sampling branch")
        if self.kind=="Odo" and not 0<self.threshold<.3:
            raise ValueError("Missing odometer threshold")

    material="O070"

    @property
    def case(self):
        return SOURCES[self.entry][2]

    @property
    def network(self):
        return SOURCES[self.entry][3]

    @property
    def role(self):
        suffix=str(self.n) if self.kind in ("C","T") else "" if self.seed==42 else str(self.seed)
        return f"{self.kind}{suffix}{self.tag}_W{self.s}x{self.d}"

    @property
    def method(self):
        return self.entry+"_"+self.role

    @property
    def key(self):
        return self.material+"-"+self.method

    @property
    def learned(self):
        return self.kind in ARCH+["L_old"]

    @property
    def override(self):
        return self.d>0

    def row(self):
        return asdict(self)

    def cover(self,j):
        return self.s<=j<self.s+self.d

    def propose(self,j,p,fulfilled,odo=0.):
        if self.learned:
            if not 0<=p<=1:
                raise ValueError("Bad probability")
            return p>.5
        if self.kind=="C":
            return fulfilled<self.n
        if self.kind=="T":
            return j<self.n
        if self.kind=="Sample":
            return j<299 and self.sequence[j]=="R"
        if self.kind=="Odo":
            return odo<self.threshold
        return False


def first():
    for n in [47,48,44,45]:
        yield Job("P06","C",n=n)
    for e in DEV:
        for n in range(44 if e=="P01" else 43,49):
            yield Job(e,"C",21,5,n)
        yield Job(e,"T",21,5,46)


def route(jobs,loader):
    return {i:loader(j) for i,j in enumerate(jobs) if j.learned}
