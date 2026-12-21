"""Paired outcomes never pool or trade off different communication conditions."""
from cobra_r6_config import cell,key


def real(s):
    return s["behavior"] and s["hu"] is not None and s["limit"] is not None


def metrics(vehicles,clock):
    selected=[s for s in vehicles if cell(s)==clock]
    assert all(not s["controlled"] for s in selected)
    tab={(s["um"],s["road"]):s for s in selected}
    assert len(tab)==len(selected)
    positions={}
    for u in sorted({s["um"] for s in selected}):
        t={k:s for (i,k),s in tab.items() if i==u}
        l=t["L"]
        p=t["S06"]
        out=dict(safe=l["safe"],lost=l["lost"],geometry=l["rear_geom"] is None,stop=l["behavior"],
                 restart=l["redrive"] is not None,active_safe=real(p) and l["safe"],
                 B06=p["behavior"] and l["behavior"],joint=real(p) and l["behavior"],
                 J06=p["behavior"] and l["behavior"] and p["C"] and l["C"])
        for name,r in t.items():
            if name=="L":
                continue
            out[name]=r["behavior"]
            out[name+"_active"]=real(r)
            out[name+"_false"]=r["proposal"] is not None or r["zero"] is not None
        positions[u]=out
    return positions


def paired(base,trial,clock):
    a,b=metrics(base,clock),metrics(trial,clock)
    assert a and a.keys()==b.keys() and all(a[u].keys()==b[u].keys() for u in a)
    out={}
    for field in [*next(iter(a.values())),"shared_hold"]:
        f=field if field!="shared_hold" else "stop"
        us=[u for u in a if field!="shared_hold" or a[u]["safe"] and b[u]["safe"]]
        row=dict(n=len(us),base=sum(a[u][f] for u in us),trial=sum(b[u][f] for u in us))
        for c,i,j in (("both",1,1),("gain",0,1),("drop",1,0),("neither",0,0)):
            values=[u for u in us if a[u][f]==i and b[u][f]==j]
            row.update({c:len(values),c+"_um":values})
        out[field]=dict(row,net=row["trial"]-row["base"])
    return out


def floors(a,nominal):
    fail=[f for f in ("safe","S06","S06_active") if a[f]["drop"]]
    fail.extend(f for f in ("lost","restart") if a[f]["gain"])
    if nominal:
        if a["D"]["trial"]!=a["D"]["n"] or a["D_false"]["trial"]:
            fail.append("dry")
        if a["restart"]["trial"]:
            fail.append("restart")
        fail.extend(f for f in ("S05","S07","S05_active","S07_active") if a[f]["net"]<0)
    return fail


def rank(rows,baseline,ppo=False):
    a,b=[paired(baseline,rows,k) for k in ("nominal","joint")]
    assert a["safe"]["n"]==b["safe"]["n"]==4 and len(rows)==len(baseline)==28
    fail=floors(a,True)+floors(b,False)
    return [int(bool(fail)),int(a["safe"]["trial"]!=4 or a["S06"]["trial"]!=4),
            -a["joint"]["trial"],-a["shared_hold"]["net"],-a["stop"]["trial"],-a["B06"]["trial"],
            -b["joint"]["trial"],-min(s["margin_mm"] for s in rows if s["road"]=="L"),
            sum(s["nlimit"] for s in rows if s["road"]=="D"),int(ppo)]
