"""Training and compact development. Audit original 2 kHz arrays in RAM before discarding."""
import numpy as np
from measure import assess,screen,put,sha


def finish(out,i,c,log,radius):
    o=log["rows"]
    d={k:np.array(v) for k,v in log.items() if k!="rows"}
    for k in ("raw","extra","tiles"):
        d[k]=d[k].reshape(-1,*d[k].shape[2:])
    raw=d["raw"]
    assert len(raw)==100*len(o) and np.array_equal(raw[::2,27:],raw[1::2,27:])
    assert abs(raw[:,31:39]).max()<=.125001 and np.isfinite(raw).all()
    detail=assess(c,o,d)
    detail["screen"]=screen(d)
    s=detail["summary"]
    s["invalid"]=detail["screen"]["severe"]
    applied=[r for r in o if "nominal" in r]
    delta=np.array([w-np.array(r["nominal"]) for r,w in zip(o,d["wire"]) if "nominal" in r])
    s.update(moves=sum("d" in r and not r.get("bootstrap") for r in o),probes=sum(r.get("d")==1 for r in o),
             new_packets=int((abs(delta)>1e-7).any(1).sum()),clip=sum(r.get("clipped",False) for r in o),
             rank=int(np.linalg.matrix_rank(delta,tol=1e-7)))
    if s["done"]=="cut":
        s.update(case_status="CUT",task=None)
    if s["invalid"]:
        s.update(case_status="SEVERE")
    # Offline reward uses only the physical end of each interval for progress.
    keys="p original k phase task src issued d lp value z prob bonus probe_bonus bootstrap ref ref_y ref_psi ref_yaw modes nominal done endpoint_violation".split()
    import gzip,json
    slot=out/f"slot{i:02d}"
    slot.mkdir()
    if c["group"] in ("dev","public") and c["method"]=="C":
        keys=set().union(*(r.keys() for r in o))
    with gzip.open(slot/"steps.gz","xt",compresslevel=1) as f:
        for r in o:
            print(json.dumps({k:r[k] for k in keys if k in r},separators=(",",":"),
                             default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item()),file=f)
    np.savez_compressed(slot/"sensor.npz",obs=d["obs"],wire=d["wire"],rx=d["rx"],
                        end=raw[99::100,:3],radius=np.array(radius))
    put(slot/"score.json",detail)
    for items in log.values():
        items.clear()


def load(folder,i):
    import gzip,json
    slot=folder/f"slot{i:02d}"
    with gzip.open(slot/"steps.gz","rt") as f:
        o=[json.loads(x) for x in f]
    with np.load(slot/"sensor.npz") as z:
        d={k:z[k] for k in z.files}
    assert [r["k"] for r in o]==list(range(len(d["obs"])))
    return o,d
