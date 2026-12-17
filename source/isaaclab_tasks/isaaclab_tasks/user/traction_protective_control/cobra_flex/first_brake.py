"""4F-1R preregistration and routing. No scenario attributes enter policy inference."""
from dataclasses import dataclass, asdict

MEDIA = ("D", "O080", "O070")
RELEASE = (122,129,133,137)
LAGS = (0,10,40,80)
PROTOCOL = dict(
    started="2026-12-17T14:27:39+08:00", limit_h=4, reserve_s=1800,
    primary="CF-HC", seed=42, data="development only; no unseen holdout",
    physical="4F-1 reset B1; 20 settling ticks, 0.5/1/50 ms; G01_kp_x2; clock 60/149; deadline/hold/contact unchanged",
    causal="S: current 23; H: last 40 received frames, fresh distinct wheel summaries 5/10/20/40, SI scales; p>0.5, one tick queue",
    net="MLP 64x64 tanh; linear head, actor bias -5 small final weights; bounded 10*tanh(logit/10); float64 CPU",
    A="S/raw H/physical H/quality; weighted BCE equal trajectories and equal risk vs nonrisk mass, diagnostic ablations only",
    B="equal trajectory survival return. normal terminal +1, false -1. O070 terminal/early/late/cross/strip support/no brake -1; timely 0, confirmed .25, strict +1. Flat timely +1. Same short windows",
    C="init B last. U=-1 if rear crossing/strip support; else .35*confirmed+.45*longest tolerance span/available+.2*(1-min(rollback_m/.03,1)). No preference on ties. First objective +0.5 * mean(delta_U * p) over valid decisions, no history of actions.",
    offline="A and B 300 steps AdamW lr=.003 decay=.001; C 200 steps AdamW lr=.001 decay=.001. Full batches, final only; reset seed per fit.",
    PPO="if valid HC and B or C timely and D/O080 no requests: HC init, native 32 slots 10/10/12, seed42 128x24 updates, 12/24 checkpoint, night rewards, no forced offset. No intermediate selection.",
    split="optional only after audit and timely normal-safe continuous HC zero with same Z physical break. First package only front/rear zero and other axle .25 B1, then zero.",
    force="CF-H 122/137 one queue override from replayed B1. Record raw decisions. Z latches only after autonomous request.",
    release="send ticks 122,129,133,137; decide release offsets 0,10,40,80; 16 shared short ends; conditional additional pairs only if all precede confirmation.",
    evaluation="all raw 0.5ms, 1001 endpoints, >=2s after confirmation; short max(9.45,send+6); timely O070 long send+30, no send exit+2 at least30 max75. Preserve edge; B0/O075 only after freezing.",
    abort="Missing/invalid branch excluded, no imputation. Hash and preserve failed attempts; only engineering repair, no retuning; drop optional split, PPO before main stages."
)

@dataclass(frozen=True)
class Route:
    method: str
    material: str = "O070"
    network: str = ""
    latch: bool = False
    force: int = -1
    begin: int = -1
    release: int = 9999
    direct: bool = False

    @property
    def key(self):
        return self.material+"-"+self.method

    @property
    def send(self):
        return -1

    def row(self):
        return asdict(self)

    def decision(self,t,prob):
        if self.begin>=0:
            return self.begin<=t+1<self.release
        if t+1<=self.force:
            return t+1==self.force
        return prob>.5

def routes(stage):
    def trio(name):
        return [Route(name,m,name) for m in MEDIA]
    if stage=="fill":
        return [Route("Ref115",begin=115)]
    if stage=="playB":
        return (trio("CF-H")+[Route("CF-H-Z",network="CF-H",latch=True)]
                +[Route(f"Force{k}",network="CF-H",force=k) for k in (122,137)]
                +trio("CF-S")+trio("CF-Flat"))
    if stage=="release":
        return [Route(f"Release{k}_{dt}",begin=k,release=k+dt+1) for k in RELEASE for dt in LAGS]
    if stage=="playC":
        return trio("CF-HC")+[Route("CF-HC-Z",network="CF-HC",latch=True)]+trio("CF-SC")
    if stage=="trainP":
        return [Route("CF-P",m) for m,n in zip(MEDIA,(10,10,12)) for _ in range(n)]
    if stage=="playP":
        return trio("CF-P")
    if stage=="transfer":
        return [Route("CF-HC-B0",m,"CF-HC",direct=True) for m in MEDIA]+[Route("CF-HC","O075","CF-HC")]
    raise ValueError(stage)
