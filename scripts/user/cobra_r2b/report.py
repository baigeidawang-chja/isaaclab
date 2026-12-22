"""Window B handoff: physical outcomes and prediction quality have distinct denominators."""
from collections import Counter
from common import *
from scoring import scores,write_table,get,batches
from pairing import groups,contrasts,tabulate
from verify import ledger,gate_replay
import numpy as np


def statistics(road,clock,arm,items,cases):
    rows=[a for a in items if (road in ("all",a["scene"]) or road=="single" and a["scene"] in ("S3","SR"))
          and clock in ("all",a["clock"]) and a["arm"]==arm]
    if not rows:
        return dict(road=road,clock=clock,method=arm,status="not_run")
    g=groups(cases)
    cars=[g[a["key"]][arm] for a in rows]
    s4=[a for a in rows if a["scene"]=="S4"]
    good=[a for a in rows if a["comparable"] and a["baseline_false"] and a["scene"]!="S4"]
    valid=[a for a in good if a["eligible_gain"]]
    def minimum(field):
        return min((a[field] for a in s4 if a[field] is not None),default=None)
    return dict(road=road,clock=clock,method=arm,status="sim",origins=len(set(a["um"] for a in rows)),
        valid_origins=len(set(a["um"] for a in rows if a["comparable"])),
        b1_completed=sum(a["b1"] for a in rows),y_completed=sum(a["y"] for a in rows),
        alt_completed=sum(a["alt"] for a in rows),**tabulate(rows),
        eligible_false=len(good),eligible_rescued=len(valid),rate=len(valid)/len(good) if good else None,
        y_lost_rear=sum(a["base_rear_lost"] for a in s4),alt_lost_rear=sum(a["alt_rear_lost"] for a in s4),
        s4_n=len(s4),min_y_rear_mm=minimum("y_rear"),min_alt_rear_mm=minimum("alt_rear"),
        min_y_final_mm=minimum("y_front"),min_alt_final_mm=minimum("alt_front"),
        y_mean_duration_s=np.mean([a["y_s"] for a in rows]),alt_mean_duration_s=np.mean([a["alt_s"] for a in rows]),
        alt_contact=sum(a["contact"] for a in cars),alt_severe=sum(a["severe"] for a in cars),
        qualified=sum(a["qualified"] for a in cars))


def checks(cases):
    for p in batches():
        for name,x in read(ROOT/"reviews"/(p.name+".json")).items():
            a=cases[name]
            t=x["trace"]
            l=t["legacy_summary"]
            yield dict(name=name,C=a["contact"],**{k:v for k,v in t["contact"].items() if k!="C"},
               severe=a["severe"],corridor=a["corridor"],all_off_ms=a["all_off_ms"],
               height_min=l["height_min"],height_max=l["height_max"],horizontal_gravity=l["max_horizontal_gravity"],
               rear_lost=a["rear_lost"],before_brake=t["stops"][0]["first"] if t["stops"] else None,
               recovery=t["stops"][0]["M3_stop"] if t["stops"] else None,
               after_extra=t["stops"][0]["extra_stop"] if t["stops"] else None)


def deliver():
    from charts import figures
    audit=read(ROOT/"regression.json")
    c=scores()
    assert audit["rescored"]==len(c)
    seal=read(ROOT/"freeze.json")
    dev=read_csv(ROOT/"development_contrasts.csv")
    test={k:a for k,a in c.items() if a["split"]=="test"}
    pairs=list(contrasts(test))
    base=ledger(c)
    out=ROOT/"handoff"
    out.mkdir()
    write_table(out/"cases.csv",list(c.values()))
    write_table(out/"natural.csv",base)
    write_table(out/"selection_replay.csv",gate_replay(c))
    write_table(out/"contact.csv",list(checks(c)))
    write_table(out/"test_contrasts.csv",pairs)
    cells=[statistics(s,t,m,pairs,test) for s in ROADS+["single","all"]
           for t in list(SCHEDULE)+["all"] for m in ("YP","YL")]
    write_table(out/"test_outcomes.csv",cells)
    agg=[a for a in cells if a["clock"]=="all" and a["road"] in ("all","single","S4","S2")]
    rows=[item for p in sorted((ROOT/"fit").glob("shadow_*.json")) for item in read(p)]
    write_table(out/"predictor_summary.csv",rows)
    commands=[]
    for tag,b in audit["batches"].items():
        commands.append(dict(batch=tag,**b))
    write_table(out/"runs.csv",commands)
    cases_by_group={q:sum(1 for a in c.values() if a["split"]==q) for q in read(REG)["split"]}
    change=next((a for a in dev if a["admissible_prefix"]=="True" and a["effective"]=="True"
                 and (a["gain"]=="True" or a["road_loss"]=="True" or a["alt_protect"]!=a["y_protect"])),None)
    effect=change or next((a for a in pairs if a["admissible_prefix"] and a["effective"] and
                        (a["gain"] or a["road_loss"] or a["alt_protect"]!=a["y_protect"])),None)
    info=dict(window="B",run_id=ID,at=stamp(),scope="V1 G01_kp_x2 only; no V2 validation",
        frozen=sha(ROOT/"freeze.json"),preprocess=sha(ROOT/"fit"/"normalization.json"),
        weights=seal["fit"]["weights"],applied=seal["physical_YL"],admission=seal["reasons"],
        origin_count=3,timing=SCHEDULE,physics_ms=.5,servo_ms=1,control_ms=50,
        precondition=read(REG)["chance"],action=read(REG)["experiment"],
        cases=cases_by_group,holdout=agg,first_changed_outcome=effect,
        first_packet_effect=next((a for a in dev if a["admissible_prefix"]=="True" and a["effective"]=="True"),None),
        limits="Simulation only; independent origins not frames. Reject severe contact as positive physical evidence; C separate.",
        predictor_test=read(ROOT/"fit"/"shadow_test.json"))
    figures(out,c,base,pairs,seal)
    store(out/"summary.json",info)
    print(cases_by_group,agg[:2],flush=True)


def read_csv(path):
    import csv
    with path.open() as f:
        return list(csv.DictReader(f))
