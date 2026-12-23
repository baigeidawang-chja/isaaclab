"""Frozen comparisons only. Audit development with an explicit list of batch names."""
from collections import Counter, defaultdict
from functools import lru_cache
from audit import diff
from measure import *


@lru_cache(maxsize=3)
def settlement(path):
    with np.load(path/"settled.npz") as z:
        return z["raw"],z["extra"]


def match(left,right):
    (f,i,c,o,v,*_), (g,j,b,u,w,*_)=left,right
    assert all(c[k]==b[k] for k in ("scene","clock","offset","goal"))
    p=diff(v["wire"],w["wire"])
    n=min(len(o),len(u))
    r=diff(v["rx"],w["rx"])
    s=diff(v["raw"],w["raw"])
    y=diff(v["extra"],w["extra"])
    tile=diff(v["tiles"],w["tiles"])
    ref=diff(np.asarray([z["original"] for z in o]),np.asarray([z["original"] for z in u]))
    init=np.array_equal(settlement(f)[0][:,i],settlement(g)[0][:,j])
    aux=np.array_equal(settlement(f)[1][:,i],settlement(g)[1][:,j])
    effect=n if p is None else p
    before=bool(init and (s is None or s>=100*effect) and (r is None or r>effect)
                and (ref is None or ref>effect))
    return dict(first_packet=p,first_rx=r,first_physics=s,first_other=y,first_tile=tile,first_ref=ref,
                steps=n,same_duration=len(o)==len(u),settled_state=init,settled_other=aux,
                equal_prefix=before,full_prefix=bool(before and aux and
                   (y is None or y>=effect*100) and (tile is None or tile>=effect*100)))


def rear(c,x):
    # Entire run. Passage roads are not penalized for traversing a patch.
    surface_tiles=surface(c["scene"])
    s=x["raw"][:,5:7]
    y=x["extra"][:,3:5]
    geom=np.zeros(s.shape,bool)
    load=np.zeros(s.shape,bool)
    for j,(_,a,b,lo,hi,kind) in enumerate(surface_tiles):
        if kind=="O070":
            geom|=(s>=a)&(s<=b)&(y>=lo)&(y<=hi)
            load|=x["tiles"][:,2:,j]>.01
    high=c["scene"] in ("S4","S5","S6")
    return dict(rear_any=bool(high and (load.any() or geom.any())),RL_load=first(load[:,0]),
                RR_load=first(load[:,1]),RL_cross=first(geom[:,0]),RR_cross=first(geom[:,1]))


def details(record):
    f,i,c,o,v,metrics=record
    base=dict(batch=f.name,name=c["name"],method=c["method"],scene=c["scene"],clock=c["clock"],
              offset_um=round(c["offset"]*1e6),group=c["group"])
    stops=[]
    p=v["raw"]
    y=v["extra"]
    for j,h in enumerate(metrics["stops"]):
        a=h["a"]*100
        b=next((100*(e["k"]+1) for e in metrics["events"] if e["event"]=="retired" and e["k"]*100>=a),len(p))
        q=p[a-1:b]
        center=(q[:,:3].astype(float)-q[0,:3])@AXIS
        region=[n for n,z in enumerate(surface(c["scene"])) if z[-1]=="O070"]
        for ix,side in enumerate(("RL","RR")):
            pos=q[:,5+ix].astype(float)
            off=int(pos.argmax())
            start=int(h["a"]-1)
            balance=1000*(pos[off]-pos[0]-center[off])
            load=v["tiles"][a-1:b,ix+2,region].sum(-1)
            stops.append(dict(**base,order=j+1,side=side,proposal_s=start*.05,zero_s=h["a"]*.05,
                    last_s=b*DT,at_zero_s_m=pos[0],peak_time_s=(a+off)*DT,peak_m=pos[off],
                    min_mm=(h["entry"]-pos[off])*1000 if h["entry"] is not None else None,
                    peak_risk_N=load.max(),first_load_s=first(load>.01,a-1),
                    forward_body_mm=1000*center[off],forward_relative_mm=balance,
                    heading_at_send_deg=np.rad2deg(q[0,10]),heading_peak_deg=np.rad2deg(abs(q[:,10]).max()),
                    yaw_peak_rad_s=abs(y[a-1:b,0]).max(),handoff_s=h["first_reverse"],
                    body_hold=h["first"]["okay"],reentry=h["reentry_s"],handled=h["handled"]))
    phases=[]
    for segment in metrics["parts"]:
        k,j=round(segment["start"]/.05),round(segment["end"]/.05)
        rows=o[k:j]
        phase=segment["phase"]
        w=v["wire"][k:j]
        counts=Counter(r["src"] for r in rows)
        avg=abs(w).mean(1)
        raw=p[k*100:j*100]
        phases.append(dict(**base,phase=phase,task=segment["task"],start=k*.05,end=j*.05,
                  at_s=rows[0]["p"][0],at_y=rows[0]["p"][1],ends_s=raw[-1,:3]@AXIS,ends_y=raw[-1,1],
                  proposals=sum("d" in q for q in rows),nonzero=int((avg>0).sum()),packets=len(w),
                  actor_packets=sum(counts[t] for t in ("C","C0","single","PPO_STOP_ACK")),
                  withdrawn=counts["withdrawn"],sources=json.dumps(counts),
                  max_raw=abs(raw[:,11:15]).max(),mean_req_nav=np.mean([t["nav"] for t in rows]),
                  common_mean=w.mean(),differential_peak=abs(pairs(w)).max(),
                  first_41_cancel=next((r["k"] for r in rows if r.get("arc_guard",0)>40),None),
                  front_saturation=(np.abs(raw[:,27:29]-raw[:,31:33])>1e-6).mean(),
                  both_front_missing=np.mean((raw[:,19:21]<=.01).all(1)),
                  mean_speed=segment["mean_speed"],peak_deg=segment["peak_deg"],
                  low_s=segment["low_time_s"],bad_s=segment["any_longest_s"],tracking=segment["tracking"]))
    return stops,phases


def cohort(tags,output):
    index=defaultdict(dict)
    for tag in tags:
        folder=ROOT/tag
        cfg=read(folder/"launch.json")
        assert cfg["stage"] in ("dev","test","legacy","legacy_test")
        assert read(folder/"exit.json")["ok"]
        for i,(c,m) in enumerate(zip(cfg["cases"],read(folder/"analysis.json"),strict=True)):
            point=round(c["offset"]*1e6)
            key=(point,c["clock"],c["scene"])
            assert c["method"] not in index[key]
            index[key][c["method"]]=folder,i,c,m
    tab=defaultdict(list)
    counts=defaultdict(Counter)
    for (point,clock,scene),bundle in index.items():
        def full(key):
            f,i,c,q=bundle[key]
            return f,i,c,*load_slot(f,i),q
        if "C" not in bundle:
            continue
        live=full("C")
        anchor=live[-1]["summary"]
        lr=rear(live[2],live[4])
        for m in bundle:
            z=live if m=="C" else full(m)
            status=z[-1]["summary"]
            other=lr if m=="C" else rear(z[2],z[4])
            stops,segments=details(z)
            tab["braking_axles"]+=stops
            tab["movement"]+=segments
            group=z[2]["group"]
            meta=dict(point=point,clock=clock,scene=scene,group=group)
            tab["rear"].append(dict(**meta,method=m,**other,stop=status["first_stop"],
                         severe=status["invalid"],C=status["C"],arrived=status["original_goal"],
                         handled=status["handled"],task=status["task"],end=status["done"]))
            if m=="C":
                continue
            history=match(live,z)
            count=counts[group,clock,"long" if scene in ("S5","S6") else "core",m]
            stage="won" if anchor["task"] else "lost"
            row="both" if anchor["task"] and status["task"] else "neither" if not anchor["task"] and not status["task"] else stage
            move=bool(lr["rear_any"] and not other["rear_any"])
            clean=history["full_prefix"] and not (status["invalid"] or anchor["invalid"])
            strict=clean and status["C"] and anchor["C"]
            eligible=m=="B1" and status["original_goal"] and history["equal_prefix"]
            early=eligible and anchor["first_stop"] is not None
            tab["paired"].append(dict(**meta,base=m,**history,behavior=row,new_loss=move,
                live=anchor["task"],baseline=status["task"],clean=clean,strict=strict,
                false_stop=early if eligible else None,then_arrived=anchor["original_goal"] if early else None))
            count["total"]+=1
            count[row]+=1
            count["new_loss"]+=int(move)
            count["prefix"]+=int(history["equal_prefix"])
            count["all_fields"]+=int(history["full_prefix"])
            count["clean"]+=int(clean)
            count["strict"]+=int(strict)
            if clean:
                count["clean_"+row]+=1
            count["eligible"]+=int(eligible)
            count["false_stop"]+=int(early)
            if z is not live:
                del z
    for (group,clock,span,m),q in counts.items():
        tab["totals"].append(dict(group=group,clock=clock,scope=span,base=m,**{k:q[k] for k in
             "total both won lost neither new_loss prefix all_fields clean clean_both clean_won clean_lost clean_neither strict eligible false_stop".split()}))
    output.mkdir(exist_ok=False)
    for name,values in tab.items():
        if values:
            write_table(output/(name+".csv"),values)
    print(dict((n,len(v)) for n,v in tab.items()))


if __name__=="__main__":
    cohort(sys.argv[2:],PACK/sys.argv[1])
