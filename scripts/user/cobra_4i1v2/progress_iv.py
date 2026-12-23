"""Summarize actual development and training outcomes without fitting or opening validation."""
from collections import defaultdict
from setup_iv import ROOT, PACK, read
from measure import write_table
import sys


def status(tag):
    run=ROOT/tag
    cfg=read(run/"launch.json")
    assert cfg["stage"] in ("dev","train")
    done=(run/"analysis.json").exists()
    all_cases=read(run/"analysis.json") if done else []
    for i,c in enumerate(cfg["cases"]):
        interim=run/f"slot{i:02d}"/"score.json"
        if not done and not interim.exists():
            continue
        report=all_cases[i] if done else read(interim)
        s=report["summary"]
        stops=report["stops"]
        first=stops[0] if stops else {}
        stopped=first.get("a") is not None
        second=stops[1] if len(stops)>1 else {}
        events=report["events"]
        def event(key):
            return next((q["k"] for q in events if q["event"]==key),None)
        def stage(k):
            return next((q["k"] for q in events if q["event"]=="aligned" and q["next_phase"]==k),None)
        def problem(log):
            if not log:
                return None
            for name,test in (("rear",log["rear_load"] or (log["rear_mm"] is not None and log["rear_mm"]<=0)),
                ("no_exposure",log["entry"] is None),("first_hold",not log["first"]["okay"]),
                ("transfer",not log["first_reverse"]),("re_entry",log["reentry_s"] is not None),
                ("M3_stop",not (log["M3_stop"] or {}).get("okay")),
                ("supplement_stop",log["extra_packets"] and not (log["extra_stop"] or {}).get("okay")),
                ("incomplete",not log["handled"])):
                if test:
                    return name
            return "ok"
        yield dict(run=tag,slot=i,name=c["name"],model=c.get("checkpoint"),role=c["method"],scene=c["scene"],
            clock=c["clock"],point=c["name"].split("_")[1],terminal=s["done"],
            speed_tail=s["tail"],tracking=s["tracking"],arrived=s["original_goal"],behavior=s["task"],
            severe=s["invalid"],strict=s["C"],explored=s["exploration"],stop=first.get("a"),
            rear=first.get("rear_mm"),rear_load=first.get("rear_load"),parked=first.get("first",{}).get("okay"),
            exit=first.get("exit_s"),returned_to_risk=first.get("reentry_s"),first_issue=problem(first),
            stage=event("space"),lane=stage("trial"),attempt=event("attempt"),back=event("return_requested"),
            restored=stage("final"),second=second.get("a"),rear2=second.get("rear_mm"),
            second_issue=problem(second),second_hold=second.get("first",{}).get("okay"),
            second_reverse=second.get("first_reverse"),authorized_protection=stopped and first.get("handled"),
            last_m=s["s_end"],max_abs_lat=s["lat_peak"],n_attempts=s["attempts"])


def describe(rows):
    combined=defaultdict(list)
    for r in rows:
        if r["role"] not in ("C","panel","argmax"):
            continue
        combined[(r["run"],r["model"],r["role"],r["clock"],r["scene"])].append(r)
    totals=[]
    for k,group in combined.items():
        one=dict(zip(("run","model","method","clock","scene"),k))
        one.update(n=len(group),eligible=sum(r["behavior"] is not None for r in group))
        for name in ("behavior","severe","strict","explored","authorized_protection","arrived","tracking"):
            one[name]=sum(bool(r[name]) for r in group)
        for name in ("stop","attempt","back","restored","second","second_reverse"):
            one[name]=sum(r[name] is not None for r in group)
        one["second_hold"]=sum(bool(r["second_hold"]) for r in group)
        one["qualified"]=sum(bool(r["behavior"] and r["strict"] and not r["severe"]) for r in group)
        totals.append(one)
        if k[3]=="N" and k[2]=="C":
            print(*k[:2],k[-1],one["behavior"],"/",one["n"],"brake/handled/trial/restored/stop2",
                  *(one[x] for x in ("stop","authorized_protection","attempt","restored","second")))
    return totals


if __name__=="__main__":
    args=sys.argv[1:]
    save=args[0]=="--publish"
    if save:
        args=[p.parent.name for p in sorted(ROOT.glob("*/analysis.json"))
              if read(p.parent/"launch.json")["stage"] in ("dev","train")]
    data=[x for tag in args for x in status(tag)]
    table=describe(data)
    if save:
        write_table(PACK/"development.csv",data)
        write_table(PACK/"development_counts.csv",table)
