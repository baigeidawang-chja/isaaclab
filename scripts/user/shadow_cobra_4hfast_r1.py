"""Paired decision opportunities. No protected outcome enters a natural B1 label."""
from itertools import combinations
import numpy as np
import torch
from run_cobra_4hfast_r1 import OLD, R0PACK, ROOT, read, sha, store
from analyze_cobra_4hfast import index, AXIS, load_slot
from review_cobra_4hfast_r1 import parking
from analyze_cobra_4hfast_r1 import data
from export_cobra_4hfast import write_table, divergence
from fit_cobra_4hfast_r1 import KINDS, FIT, HEADS, probabilities, restore, points, outcome, first_window


def branch_rows(tag):
    for c, o, d, _ in data(tag):
        yield c["name"], (c, o, d)


def old_dev(scene, target):
    i = dict(S4=2, S5=3)[scene]
    logs = read(R0PACK/"manifest.json")["runs"]["dev2"]
    path = OLD/"dev2"
    for name, key in logs["series"][scene+"_H"].items():
        assert sha(path/f"slot{i:02d}"/name) == key
    r, d = load_slot(path, i)
    match = divergence("dev2", scene+" B0/baseR", (r, d), target[1:])
    assert match["same_before_wire"] and match["rx_first_k"] >= match["first_wire_k"]
    return r, d, match


def retreat(tag, name, rows, d):
    k = next((i for i, q in enumerate(rows) if q["src"] == "Y_STOP_ACK"), None)
    if k is None:
        return None
    x = d["raw"]
    n = len(rows)
    pos = x[:, :3].astype(float) @ AXIS
    reverse = [i for i, w in enumerate(d["wire"]) if min(w)<0]
    m = [i for i in reverse if rows[i]["src"] == "M3"]
    extra = [i for i in reverse if rows[i]["src"] == "supplement"]
    b = m[0] if m else n
    j = m[-1]+1 if m else n
    u = extra[0] if extra else n
    v = extra[-1]+1 if extra else n
    out = dict(batch=tag,name=name,zero_s=.05*k,m3_n=len(m),supp_n=len(extra))
    def anchor(label, tick):
        h = tick*100-1
        out.update({label+"_s": tick*.05, label+"_com_m": pos[h],
                    label+"_rear_mm": 1000*(.30-float(x[h, 5:7].max())),
                    label+"_front_mm": 1000*(.30-float(x[h, 3:5].max()))})
    anchor("ack", k)
    anchor("end", n)
    for label, i, t in (("before",k,b),("m3",b,j),("after_m3",j,u),("supp",u,v),("after_supp",v,n)):
        if i >= t:
            continue
        anchor(label, t)
        out[label+"_ds_mm"] = 1000*(pos[t*100-1]-pos[i*100-1])
        if label in ("before", "after_m3", "after_supp"):
            stat = parking(x, d["extra"], i*100, t*100)
            for field in ("confirmed", "net_mm", "okay", "first_body_exit","max_translation_mm"):
                out[label+"_"+field] = stat.get(field)
    if name.startswith(("S4","S5","S6")):
        # The common original-lane risk portion is a single rectangle in these cases.
        from cobra_flex.flow4h_r1.plan import surface
        risk = [i for i, tile in enumerate(surface(name[:2])) if tile[-1]=="O070"]
        loaded = d["tiles"][:,:,risk].sum(2)
        for label,t in (("zero",k),("reverse",b),("m3_end",j),("new_start",u),("new_end",v),("end",n)):
            out[label+"_risk_N"]=float(loaded[t*100-1,:2].sum())
        valid = (x[b*100:,3:5]<.3).all(1)&(loaded[b*100:,:2]<=.01).all(1)
        if valid.any():
            h = int(np.argmax(valid))
            out["first_clear_s"]=(b*100+h+1)*.0005
            if not valid[h:].all():
                out["reentry_s"]=(b*100+h+np.argmin(valid[h:])+1)*.0005
    return out


def comparisons(tag, cars):
    diffs = []
    for a, b in combinations(cars, 2):
        c, o, d = cars[a]
        e, q, z = cars[b]
        if e["scene"] != c["scene"] and {e["scene"], c["scene"]} != {"S5", "S6"}:
            continue
        if e["scene"] != c["scene"] and e["method"] != c["method"]:
            continue
        d0 = divergence(tag, a+"/"+b, (o,d), (q,z))
        k = d0["first_wire_k"]
        n = min(len(o),len(q))
        tick = index(np.any(d["raw"][:100*n,:19] != z["raw"][:100*n,:19],axis=1))
        # A decision taken at k-1 cannot use the response to a wire change at k.
        d0["physical_change_s"] = (tick+1)*.0005 if tick is not None else None
        d0["rx_pre"] = np.array_equal(d["rx"][:n if k is None else k+1],z["rx"][:n if k is None else k+1])
        for side, ctrl in (("left",o), ("right",q)):
            if k is not None:
                d0[side+"_source"] = ctrl[k]["src"]
                d0[side+"_proposal_k"] = ctrl[k]["issued"]
                d0[side+"_cap"] = ctrl[k-1].get("adaptation")
        diffs.append(d0)
    return diffs


def shadow(tag, cars, dest):
    torch.set_num_threads(1)
    paths = {kind:restore(FIT/f"{kind}.pt") for kind in KINDS}
    table, curves, cases, stops = [], [], [], []
    diffs = comparisons(tag, cars)
    if tag=="development":
        for s in ("S4","S5"):
            r, d, match = old_dev(s, cars[s+"_baseR"])
            diffs.append(match)
            stops.append(retreat("dev2",s+"_B0",r,d))
    from review_cobra_4hfast_r1 import assess
    for name,(c,o,d) in cars.items():
        result = assess(c,o,d)
        cases.append(result["summary"])
        if result["stops"]:
            stops.append(retreat(tag,name,o,d))
        x = torch.from_numpy(points(o,d))
        s = c["scene"]
        _, yrows, yd = cars[s+"_R1"]
        intervention = index(np.array([q.get("active", False) for q in o]))
        cut = next((q["k"] for q in yrows if any(e["event"]=="notice_ack" for e in q["events"])),None)
        m = min(len(o),len(yrows))
        first_change = index((yd["wire"][:m]!=d["wire"][:m]).any(1))
        if c["method"]=="B1":
            target, truth = outcome(o,d,AXIS)
        else:
            target, truth = None, None
        values = []
        for kind,(model,p) in paths.items():
            prob = probabilities(model,p["mean"],p["scale"],x)
            values.append(prob)
            for j,head in enumerate(HEADS):
                k = np.arange(len(o))
                alarm = prob[:,j]>=p["threshold"][j]
                first = index(alarm & (k>=60))
                positives = first_window(target[:,j]) if truth else []
                good = index(alarm & np.isin(k,positives)) if len(positives) else None
                eligible = min(len(o)-1, first_change if first_change is not None else m-1,
                               cut-1 if cut is not None else m-1)
                usable = good is not None and good <= eligible
                overlap = first is not None and first <= eligible
                table.append(dict(name=name,kind=kind,head=head,threshold=p["threshold"][j],
                                  natural=truth is not None,hu_k=intervention,y_request=cut,
                                  first_wire_delta=first_change,last_common_before_request=eligible,
                                  first_alarm=first,first_alarm_before_stop_common=overlap,
                                  onsets=truth["onsets"] if truth else None,
                                  violations=truth["violations"] if truth else None,valid_hit=good,
                                  valid_common_hit=usable if len(positives) else None,
                                  report_to_y_ticks=cut-good if cut is not None and good is not None else None,
                                  remaining_to_y_send= cut-good if cut is not None and usable else None,
                                  latest_safe_k=None,post_HU_first=index(alarm & (k>=intervention)) if intervention is not None else None))
        for k in range(39,len(o)):
            row=dict(name=name,k=k,t=k*.05,hu=o[k].get("active"),phase=o[k]["phase"],
                     y_request=cut,observed_ref=o[k]["original"],common=bool(k<=eligible),
                     label_progress=int(target[k,0]) if truth else None,label_tracking=int(target[k,1]) if truth else None)
            for kind,p in zip(KINDS,values):
                row[kind+"_warning"]=p[k,0]
                row[kind+"_executable"]=1-p[k,1]
            curves.append(row)
    for file,rows in (("shadow",table),("curves",curves),("cases",cases),("contrasts",diffs),("retreat",stops)):
        write_table(dest/f"{tag}_{file}.csv",rows)
    return table,cases
