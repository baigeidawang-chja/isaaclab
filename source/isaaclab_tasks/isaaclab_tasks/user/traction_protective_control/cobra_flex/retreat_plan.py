"""Bounded simulation experiment. These schedules are not inputs to the policy."""
from dataclasses import dataclass, asdict
from .robust_plan import timing, CHANGES

SOURCES={"P01":["dev",5,"R0","HU-Robust"],"R2":["dev",19,"R2","HU-Robust"],
         "P06":["stress",38,"R3+","HU-200"]}
HASH={"HU-Robust":"6cbd9ada0ce8b082fda3932c0af79c0b44caca6e26fb0533349c4c5894938da4",
      "HU-200":"b300e31b041343be7d0607ccf3b8a8f8623760d26d37c1ff51b254b7990ce00b"}
COARSE=[16,28,36,40,44,48,52,56,64,76,96]
SPEC=dict(start="2026-12-17T20:25:52+08:00",finish_work="2026-12-18T06:25:52+08:00",
          deadline="2026-12-18T08:25:52+08:00",wall_s=43200,reserve_s=7200,lease=240,
          sources=SOURCES,weights=HASH,seed=42,
          matrix=dict(zero=2,link="8R and revoke between enqueue and transmit",coarse=COARSE,
                      refine="<=16 neighboring N around first clearance & usable; extend 112/128/160 only per 7.1",
                      vary="<=24 delay2/6 gap2/4 at 1/3,2/3; alternative ends and restart",
                      dev=1,repair="<=12 paired real suffixes only after failed dev",dev2=1,
                      main="P01,P06,R2 each Z,Z2,T,L; P01 override T,L,count for 5 ticks from floor(N*/2)",
                      repeat="P01-L,P06-L once each after main"),
          scoring="sealed instructions 6; strict separately, >.01N exclusive, 1001+4000, 50ms =101 endpoints, >max(5mm,3eps); no substitution",
          ordering="7.1 safety,exclusive exit,hold; strict+contact,contact,strict; overrun,confirm,switches,N; use measured duplicate epsilon",
          permit="real same-mission transition, single-use test_dispatch reverse [36.85,52), check enqueue and send; old queued H at handoff",
          alignment="k737..1036, j0..298 predict send 1..299. 40 real warmup frames. Exact raw & wire; CPU prob atol 1e-10, CSV floats 1e-8",
          fit="P01 only. GRU31x32 float64. AdamW .003/.0001 clip1 500 final; once if failed and measured better alternative: resume .001 200 75:25. Equal classes; half mean half worst ceil5%; same visible prefix once; forced masked",
          embargo="No P06 or R2 recovery before lock; never redeploy original route; no hardware")

@dataclass(frozen=True)
class Job:
    role:str
    entry:str="P01"
    n:int=0
    sequence:str=""
    forced:str=""
    override:bool=False

    @property
    def case(self):
        return SOURCES[self.entry][2]

    @property
    def network(self):
        return SOURCES[self.entry][3]

    @property
    def method(self):
        return self.entry+"_"+self.role

    material="O070"

    @property
    def key(self):
        return self.material+"-"+self.method

    def row(self):
        return asdict(self)

    @property
    def learned(self):
        return self.role in ("L","L5")

    def propose(self,j,p,count):
        if self.learned:
            return p>.5
        if self.role=="count5":
            return count<self.n
        if self.sequence:
            return self.sequence[j]=="R"
        return j<self.n

    def cover(self,j):
        return self.override and self.n>=12 and self.n//2<=j<self.n//2+5


def jobs(s,run):
    if s=="zero":
        return [Job("Z"),Job("Z2")]
    if s=="link":
        return [Job("short",n=8),Job("revoke",n=8)]
    if s=="coarse":
        return [Job("N%03d"%v,n=v) for v in COARSE]
    if s in ("refine","vary","repair"):
        batch=run[{"refine":"edges","vary":"rank","repair":"decision"}[s]]["batch"]
        assert 0<len(batch)<={"refine":16,"vary":24,"repair":12}[s]
        return [Job(**b) for b in batch]
    if s in ("dev","dev2"):
        return [Job("L")]
    assert run["freeze"]["locked"]
    if s=="main":
        m=run["freeze"]["nstar"]
        return [Job(r,e,m if r=="T" else 0) for e in ("P01","P06","R2") for r in ("Z","Z2","T","L")]+[
            Job(r,n=m,override=True) for r in ("T5","L5","count5")]
    assert s=="repeat"
    return [Job("L"),Job("L","P06")]
