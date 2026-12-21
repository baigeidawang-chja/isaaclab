"""R6 replay and evidence checks. Compare physical endpoints without using packet receipt as state truth."""
from cobra_r6_config import *
bind()
from policy_cobra_r6 import install
install()
import numpy as np
from audit_cobra_r5 import check
from data_cobra_r6 import classify,series,physical
from record_cobra_r3 import restore


def compare(d,q,same_clock):
    n=min(len(d["rx"]),len(q["rx"]))
    dif=np.flatnonzero(np.any(d["wire"][:n]!=q["wire"][:n],1))
    stop=int(dif[0]) if len(dif) else n
    end=min(stop+1,n)
    def delta(a,b):
        x=np.flatnonzero((a!=b).any(axis=1))
        return int(x[0]) if len(x) else None
    raw=delta(d["physical"][:stop+1],q["physical"][:stop+1])
    received=delta(d["rx"][:end],q["rx"][:end]) if same_clock else None
    return dict(first_wire=stop if len(dif) else None,steps=stop,physical_difference=raw,
                compare_rx=same_clock,rx_difference=received,ok=raw is None and received is None)


def signals(folder,r):
    d=restore(folder,r["record"])
    return dict(rx=d["rx"],wire=d["wire"],physical=d["physical"] if "physical" in d else physical(d))


def pairs(stage,other,clock):
    def path(name):
        if name=="fixedY":
            return R5/name
        p=ROOT/name
        return p/"pure_00" if (p/"pure_00").is_dir() else p
    def unique(name):
        return [r for r in read(path(name)/"vehicles.json") if not r["controlled"]]
    ref={key(r):r for r in unique(other)}
    for r in unique(stage):
        k=key(r) if clock else (*key(r)[:2],0.,0.)
        if k in ref and (clock or cell(r)!="nominal"):
            b=ref[k]
            yield dict(stage=stage,other=other,slot=r["slot"],other_slot=b["slot"],um=r["um"],
                       road=r["road"],clock=cell(r),**compare(signals(path(stage),r),signals(path(other),b),clock))


def verify(out):
    spec=read(out/"launch.json")["cfg"]
    stats={}
    surfaces={}
    for stage in spec["stages"]:
        stats[stage],surfaces[stage]=check(stage)
        folder=ROOT/stage
        cfg=read(folder/"launch.json")["cfg"]
        if cfg["kind"]=="fork":
            for r,c,a in zip(read(folder/"vehicles.json"),cfg["cases"],stats[stage],strict=True):
                r.update(path=stage,actions=c["actions"])
                a["kind"]=classify(r,series(ROOT,r))
                if a["kind"]=="incomplete":
                    a["eligible"]=False
    compare_rows=[r for a,b,clk in spec.get("pairs",[]) for r in pairs(a,b,clk)]
    write(out/"prefix.json",compare_rows)
    write(out/"geometry.json",surfaces)
    write(out/"done.json",stats)
    print("compared",len(compare_rows),"prefix mismatches",sum(not r["ok"] for r in compare_rows))


if __name__=="__main__":
    out=Path(sys.argv[1])
    assert out.parent==ROOT and read(STATE)["active"]==out.name
    verify(out)
