"""Separate rights to act, observability and braking feasibility in mirror pairs."""
from collections import defaultdict
from measure import *
from audit import diff
from inspect_iv import episode


def trial_rows(tag):
    root=ROOT/tag
    config=read(root/"launch.json")
    assert config["stage"] in ("test","dev") and read(root/"exit.json")["ok"]
    pairs=defaultdict(dict)
    for j,c in enumerate(config["cases"]):
        if c["method"]=="C" and c["scene"] in ("S5","S6"):
            pairs[c["name"].split("_")[1],c["checkpoint"]][c["scene"]]=j
    data=read(root/"analysis.json")
    for (point,version),ids in pairs.items():
        if len(ids)!=2:
            continue
        i,j=ids["S5"],ids["S6"]
        o,u=episode(root,i)
        s,v=episode(root,j)
        q=data[j]
        info=dict(tag=tag,point=point,version=version,offset=config["cases"][j]["offset"],
                  slot5=i,slot6=j,phase5=o[-1]["phase"],phase6=s[-1]["phase"],
                  end5=o[-1]["done"],end6=s[-1]["done"],task5=data[i]["summary"]["task"],
                  task6=q["summary"]["task"],S5_trials=data[i]["summary"]["attempts"],
                  S6_trials=q["summary"]["attempts"])
        for k in ("rx","obs","wire"):
            info["k_"+k]=diff(u[k],v[k])
        for a,b in zip(o,s):
            if a["k"]==info["k_obs"]:
                break
            assert a.get("d")==b.get("d")
            if "prob" in a:
                assert np.allclose(a["prob"],b["prob"],atol=2.e-6,rtol=0)
        if info["k_obs"] is not None and info["k_wire"] is not None:
            assert info["k_wire"]>=info["k_obs"]
        attempt=next((e["k"] for e in q["events"] if e["event"]=="attempt"),None)
        if attempt is None:
            yield info
            continue
        trial=[r for r in s[attempt:] if r["phase"]=="trial" and "d" in r]
        first_over=next((r["k"] for r in trial if abs(r["p"][2])>=np.deg2rad(5)),None)
        info.update(attempt=attempt,first_yaw5_control=first_over,trial_decisions=len(trial),
                    max_stop_prob=max((r["prob"][2] for r in trial),default=None))
        if len(q["stops"])>1:
            hold=q["stops"][1]
            info.update(second_ack=hold["a"],margin2_mm=hold["rear_mm"],brake_2_handled=hold["handled"],
                        reverse2_s=hold["first_reverse"],second_hold=hold["first"]["okay"])
        if "raw" in v:
            start=100*attempt
            for w,side in enumerate(("FL","FR","RL","RR")):
                ix=[k for k,z in enumerate(surface("S6")) if z[-1]=="O070"]
                loads=v["tiles"][start:,w,ix].sum(-1)
                info[side+"_load_s"]=first(loads>.01,start)
            info["yaw5_s"]=first(abs(v["raw"][start:,10])>=np.deg2rad(5),start)
        yield info


def sampled(tag):
    f=ROOT/tag
    cfg=read(f/"launch.json")
    for j,(c,q) in enumerate(zip(cfg["cases"],read(f/"analysis.json"),strict=True)):
        stops=q["stops"]
        if len(stops)<2 or c["method"]!="C":
            continue
        s=stops[1]
        rows,d=episode(f,j)
        k=s["a"]
        m=next((p for p in q["parts"] if p["phase"]=="brake" and abs(p["start"]-.05*k)<.001),None)
        if m is None:
            continue
        yield dict(tag=tag,case=c["name"],stage=cfg["stage"],model=c["checkpoint"],scene=c["scene"],
                   trial_count=q["summary"]["attempts"],second_send_s=k*.05,
                   stop_logit_bias=rows[k-1]["bonus"],rx_yaw_rate=d["obs"][k-1,1],
                   heading_send_deg=np.rad2deg(rows[k]["p"][2]),brake_peak_deg=m["peak_deg"],
                   min_rear_mm=s["rear_mm"],rear_contact=s["rear_load"],
                   held=s["first"]["okay"],transfer=s["first_reverse"] is not None,
                   retired_qualified=s["handled"],severe=q["summary"]["invalid"],end=q["summary"]["done"])


if __name__=="__main__":
    dest=PACK/sys.argv[1]
    tags=sys.argv[2:]
    records=[x for tag in tags if read(ROOT/tag/"launch.json")["stage"]!="train" for x in trial_rows(tag)]
    braking=[x for tag in tags for x in sampled(tag)]
    dest.mkdir(exist_ok=False)
    if records:
        write_table(dest/"mirror_pairs.csv",records)
    if braking:
        write_table(dest/"second_decisions.csv",braking)
    print(len(records),"pairs",len(braking),"second decisions")
