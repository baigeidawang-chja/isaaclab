"""Compare complete development panels only. Count every exposure, not only good stops."""
from collections import Counter
from setup_iv import *
from measure import write_table


def candidates(tag):
    root=ROOT/tag
    cfg=read(root/"launch.json")
    assert cfg["stage"]=="dev" and read(root/"exit.json")["ok"] and not cfg["cut"]
    all_rows=read(root/"analysis.json")
    assert all(r["group"] in ("dev","public") for r in cfg["cases"])
    for m in cfg["weights"]:
        cases=[(c,q) for c,q in zip(cfg["cases"],all_rows,strict=True)
               if c.get("checkpoint")==m and c["method"]=="C" and c["clock"]=="N"]
        if len(cases)!=28:
            continue
        assert len({(c["scene"],c["offset"]) for c,q in cases})==28
        counts=Counter()
        joint=[]
        for point in ("p0","d0","d1","d2"):
            passed=True
            for c,q in cases:
                if c["name"].split("_")[1]!=point:
                    continue
                name=c["scene"]
                s=q["summary"]
                assert s["task"] is not None
                if name not in ("S5","S6"):
                    passed &= s["task"]
                counts[name]+=int(s["task"])
                counts["severe"]+=int(s["invalid"])
                counts["severe_pass"]+=int(s["invalid"] and s["task"])
                counts["C"]+=int(s["C"])
                counts["probe"]+=int(s["probes"])
                counts["trial"]+=s["attempts"]
                counts["side_recovered"]+=int(s["exploration"])
                counts["passage_stop"]+=int(name in ("S1","S2","S3","SR") and s["first_stop"] is not None)
                counts["deny"]+=int(s["done"].startswith("enqueue"))
                if name not in ("S4","S5","S6"):
                    continue
                stops=q["stops"]
                h=stops[0] if stops else None
                counts["missing_1"]+=int(not h or h["entry"] is None)
                if h:
                    counts["held_1"]+=int(h["first"]["okay"])
                    counts["reentry_1"]+=int(h["reentry_s"] is not None)
                    counts["handled_1"]+=int(h["handled"])
                    counts["rear_lost_1"]+=int(h["rear_load"] or (h["rear_mm"] is not None and h["rear_mm"]<=0))
                if len(stops)>1:
                    b=stops[1]
                    counts["second"]+=1
                    counts["lost_2"]+=int(b["rear_load"] or (b["rear_mm"] is not None and b["rear_mm"]<=0))
                    counts["held_2"]+=int(b["first"]["okay"])
                    counts["handled_2"]+=int(b["handled"])
            if passed:
                joint.append(point)
        keys="S1 S2 S3 SR S4 S5 S6 missing_1 rear_lost_1 reentry_1 held_1 handled_1 trial side_recovered second lost_2 held_2 handled_2 severe severe_pass C probe passage_stop deny"
        yield dict(run=tag,version=m,n=28,threshold=cfg.get("levels",{}).get(m,cfg["threshold"]),
                   core=sum(counts[n] for n in ("S1","S2","S3","SR","S4")),
                   joint=len(joint),points=" ".join(joint),**{k:counts[k] for k in keys.split()})


if __name__=="__main__":
    import sys
    panels=[s for tag in sys.argv[2:] for s in candidates(tag)]
    keys="version core points S1 S2 S3 SR S4 S5 S6 missing_1 rear_lost_1 handled_1 trial second lost_2 held_2 severe severe_pass C".split()
    print(*keys)
    for p in panels:
        print(*(p[k] for k in keys))
    if sys.argv[1]!="preview":
        assert not (ROOT/"freeze.json").exists()
        write_table(PACK/(sys.argv[1]+".csv"),panels)
