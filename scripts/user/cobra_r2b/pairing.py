"""Counterfactuals use only separately run trajectories from the same V1 condition."""
from collections import defaultdict
import numpy as np
from scoring import get,scores,write_table,index


def groups(rows):
    pairs=defaultdict(dict)
    for name,a in rows.items():
        key=name.rsplit("_",1)[0]
        assert a["method"] not in pairs[key]
        pairs[key][a["method"]]=a
    return pairs


def compare(a,b):
    # Data acquired at k precede application of the packet sent at k.
    rows,x=a
    other,y=b
    n=min(len(rows),len(other))
    def delta(field):
        h=min(len(x[field]),len(y[field]))
        return index((x[field][:h]!=y[field][:h]).reshape(h,-1).any(1))
    w=delta("wire")
    rx=delta("rx")
    z=delta("raw")
    imu=index((x["rx"][:n,:2]!=y["rx"][:n,:2]).any(1))
    encoder=index((x["rx"][:n,2::5]!=y["rx"][:n,2::5]).any(1))
    pre=n if w is None else w
    same=bool(np.array_equal(x["rx"][:min(n,pre+1)],y["rx"][:min(n,pre+1)]) and
              all(np.array_equal(x[f][:pre*100],y[f][:pre*100]) for f in ["raw","tiles","extra"]) and
              all((i["original"],i["b1"],i["p"])==(j["original"],j["b1"],j["p"])
                  for i,j in zip(rows[:pre],other[:pre])))
    return dict(prefix=same,wire_k=w,rx_k=rx,imu_k=imu,encoder_k=encoder,
                physical_s=None if z is None else (z+1)*.0005,
                delay=None if w is None or rx is None else rx-w,
                original_units=None if w is None else int(round(x["wire"][w,0]*300/np.pi)),
                changed_units=None if w is None else int(round(y["wire"][w,0]*300/np.pi)),
                first_proposal_change=index(np.array([i.get("proposed")!=j.get("proposed")
                      for i,j in zip(rows,other)])))


def evaluate(key,g,tag):
    ref,base,cand=g["B1"],g["Y0"],g[tag]
    p0=get(base)
    v=compare(get(ref),p0)
    d=compare(p0,get(cand))
    same=bool(d["prefix"] and v["prefix"])
    false=bool(ref["passage"] and not base["passage"] and base["stop"] is not None)
    effective=bool(d["wire_k"] is not None and d["rx_k"] is not None and
                   d["rx_k"] in (d["imu_k"],d["encoder_k"]) and
                   d["rx_k"]>d["wire_k"] and
                   all(q["stop"] is None or d["rx_k"]<=q["stop"] for q in (base,cand)))
    lost_road=bool(base["passage"] and not cand["passage"])
    long=base["scene"]=="S4"
    rear_loss=bool(long and not base["rear_lost"] and cand["rear_lost"])
    exit_loss=bool(long and base["clear"] and not cand["clear"])
    protection_loss=bool(long and base["protected"] and not cand["protected"])
    gain=bool(false and cand["passage"] and same and effective and not long and cand["corridor"])
    screen=all(v["screen"] for v in (base,cand,ref))
    reason=("unmatched" if not same else "no_move" if base["chance"] is None else
            "no_difference" if d["wire_k"] is None else "late" if not effective else
            "rescued" if gain else "degraded" if lost_road or protection_loss else
            "unchanged" if cand["behavior"]==base["behavior"] else "other")
    return dict(key=key,arm=tag,group=base["split"],idx=base["idx"],um=base["um"],
        scene=base["scene"],clock=base["clock"],b1=ref["passage"],y=base["passage"],alt=cand["passage"],
        chance=base["chance"],y_stop=base["stop"],alt_stop=cand["stop"],y_protect=base["protected"],
        alt_protect=cand["protected"],admissible_prefix=same,paired_false=bool(false and same),
        comparable=bool(screen and same),baseline_false=false,effective=effective,reason=reason,
        gain=gain,eligible_gain=gain and screen,road_loss=lost_road,protection_loss=protection_loss,
        short_loss=bool(lost_road and base["scene"]=="S2"),boundary_loss=bool(base["corridor"] and not cand["corridor"]),
        rear_loss=rear_loss,exit_loss=exit_loss,base_rear_lost=base["rear_lost"],alt_rear_lost=cand["rear_lost"],
        issued_alt=cand["adapt"] is not None,strict_triplet=all(a["contact"] for a in (ref,base,cand)),
        y_rear=base["rear_mm"],alt_rear=cand["rear_mm"],y_front=base["front_mm"],alt_front=cand["front_mm"],
        y_s=base["time"],alt_s=cand["time"],b1_wire=v["wire_k"],b1_common=v["prefix"],
        send_before_stop=None if base["stop"] is None or d["wire_k"] is None else base["stop"]-d["wire_k"],
        response_before_stop=None if base["stop"] is None or d["rx_k"] is None else base["stop"]-d["rx_k"],
        last_controllable=None,**d)


def screen(rows):
    for name,g in groups(rows).items():
        if "B1" not in g or "Y0" not in g:
            continue
        ref,y=g["B1"],g["Y0"]
        if ref["passage"] and not y["passage"] and y["stop"] is not None:
            print(name,"STOP",y["stop"],"MOVE",y["chance"],"valid_screen",y["screen"] and ref["screen"])


def contrasts(rows):
    for key,g in groups(rows).items():
        if not {"B1","Y0"}<=g.keys():
            continue
        for tag in sorted(g.keys()-{"B1","Y0"}):
            yield evaluate(key,g,tag)


def tabulate(rows):
    from collections import Counter
    q=Counter()
    for a in rows:
        for k in ("baseline_false","paired_false","effective","issued_alt","gain","eligible_gain",
                  "short_loss","road_loss","rear_loss","exit_loss","protection_loss","boundary_loss",
                  "strict_triplet","comparable"):
            q[k]+=int(a[k])
        q["pairs"]+=1
        q["move"]+=int(a["chance"] is not None)
        q["y_protect"]+=int(a["scene"]=="S4" and a["y_protect"])
        q["alt_protect"]+=int(a["scene"]=="S4" and a["alt_protect"])
        q["lost_prefix"]+=int(not a["admissible_prefix"])
        q["net"]+=int(a["eligible_gain"])-int(a["road_loss"])
    return dict(q)


if __name__=="__main__":
    screen(scores())
