"""Diagnostic clocks: compare fresh runs only. No policy or optimizer imports."""
import csv
from audit import diff
from measure import *


def table(out):
    out.mkdir(exist_ok=False)
    rows=[]
    trials={}
    pairs=[]
    for tag in ("opportunity","clocks"):
        path=ROOT/tag
        cfg=read(path/"launch.json")
        assert cfg["stage"]=="diag" and read(path/"exit.json")["ok"]
        with (path/"opportunity.csv").open() as f:
            rows.extend(csv.DictReader(f))
        for i,c in enumerate(cfg["cases"]):
            o,v=load_slot(path,i)
            trials[c["scene"],c["clock"],c["offset"],c["method"]]=(o,v)
    for (scene,clock,point,method),(o,v) in trials.items():
        if clock=="N":
            continue
        p,u=trials[scene,"N",point,method]
        k=diff(np.asarray([r["original"] for r in o]),np.asarray([r["original"] for r in p]))
        prefix=min(len(o),len(p),k if k is not None else len(o))
        packet=diff(v["wire"],u["wire"])
        sample=diff(v["rx"],u["rx"])
        raw=diff(v["raw"],u["raw"])
        obs=diff(v["obs"],u["obs"])
        pairs.append(dict(road=scene,offset=point,contrast="N:"+clock,method=method,
            reference_tick=k,common_plan=prefix,wire_tick=packet,received_tick=sample,raw_step=raw,
            observation_tick=obs,identical_prior=(packet is None or packet>=prefix) and
            (sample is None or sample>=prefix) and (raw is None or raw>=100*prefix) and
            (obs is None or obs>=prefix),common_body_steps=min(100*prefix,raw if raw is not None else 100*prefix)))
    write_table(out/"interventions.csv",rows)
    write_table(out/"clocks.csv",pairs)
    print(len(rows),len(pairs),sum(r["identical_prior"] for r in pairs))


if __name__=="__main__":
    table(PACK/sys.argv[1])
