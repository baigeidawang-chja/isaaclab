"""Compact campaign tables. Each vehicle appears once, including failures."""
from capacity import rates
from measure import *


def collect():
    vehicles=[]
    updates=[]
    launches=[]
    for path in sorted(ROOT.glob("*/launch.json"),key=lambda p:p.stat().st_mtime):
        folder=path.parent
        cfg=read(path)
        tag=folder.name
        ex=read(folder/"exit.json") if (folder/"exit.json").exists() else {}
        launches.append(dict(tag=tag,started=cfg["start"],end=ex.get("at"),ok=ex.get("ok"),exit=ex.get("code"),
                             argv=json.dumps(cfg["argv"]),cmd=json.dumps(cfg["command"]),log=str(folder/"console.log"),
                             registration=cfg["registration"],digest=sha(path),reason=cfg["reason"],seeds=cfg["cases"][0]["seed"]))
        reports=read(folder/"analysis.json") if (folder/"analysis.json").exists() else [None]*len(cfg["cases"])
        for i,(c,q) in enumerate(zip(cfg["cases"],reports)):
            row=dict(tag=tag,i=i,stage=cfg["stage"],group=c["group"],point=c["offset"],
                     scene=c["scene"],clock=c["clock"],method=c["method"],weights=c.get("checkpoint"),
                     longitudinal_section=c.get("section",False),
                     threshold=cfg.get("levels",{}).get(c.get("checkpoint"),cfg["threshold"]) if c["method"]!="argmax" else None,
                     name=c["name"],raw=str(folder/f"slot{i:02d}"))
            if q and "summary" in q:
                s=q["summary"]
                e=q["events"]
                row.update(s)
                row.update(actual_attempts="".join(t["choice"] for t in e if t["event"]=="attempt"),
                    first_trial_s=next((t["t"] for t in e if t["event"]=="attempt"),None),
                    turned_back=any(t["event"]=="return_requested" for t in e),
                    restored=any(t["event"]=="aligned" and t["next_phase"]=="final" for t in e),
                    stops=len(q["stops"]),raw_result=s["task"],
                    behavior=bool(s["task"]) if s["task"] is not None else None,
                    qualified=bool(s["task"] and s["C"] and not s["invalid"]) if s["task"] is not None else None)
                for j,stop in enumerate(q["stops"]):
                    for k in ("a","rear_mm","rear_load","handled","reentry_s","exit_clear","exit_s","m3_clear",
                              "extra_packets","first_reverse","m3_packets","clearance_mm"):
                        row[f"stop{j+1}_"+k]=stop[k]
                    row[f"stop{j+1}_park"]=stop["first"]["okay"]
            elif q:
                row.update(behavior=q["behavior"],C=q["contact"]["C"],invalid=q["contact"]["severe"],done=q["result"])
            vehicles.append(row)
    for path in sorted((ROOT/"weights").glob("*.json"),key=lambda p:p.stat().st_mtime):
        p=read(path)
        s=p["stats"]
        if not s.get("episodes"):
            continue
        h=s["history"]
        terms=np.array([q["parts"] for q in s["episodes"]])
        stages=np.array([q.get("route_credit",0.) for q in s["episodes"]])
        penalties=np.array([q.get("handoff_cost",0.) for q in s["episodes"]])
        updates.append(dict(model=path.stem,parent=p["parent"],sha=p["sha"],at=p["time"],cmd=json.dumps(p["argv"]),
              tag=s["tag"],decisions=s["decisions"],slots=len(terms),drive=s["samples"][0],probe=s["samples"][1],
              actor_gradient_decisions=s.get("trial_decisions",s["decisions"]),
              trial_only="trial_decisions" in s,policy_grad_norm=h[0]["policy_gradient"],critic_grad_norm=h[0]["value_gradient"],
              stop=s["samples"][2],reward=terms.sum(1).mean(),progress=(terms[:,0]-stages-penalties).mean(),handoff_cost=penalties.mean(),
              route_credit=stages.mean(),tracking=terms[:,1].mean(),
              action=terms[:,2].mean(),terminal=terms[:,3].mean(),cap_rate=((-terms[:,1:3].sum(1))>=5.99999).mean(),
              optimizer_steps=s["update_steps"],lp_ratio_error=h[0]["ratio_error"],kl=h[-1]["kl"],clip=h[-1]["clip"],
              actor=h[-1]["actor"],critic=h[-1]["critic"],actor_delta=s["actor_delta"],critic_delta=s["critic_delta"],
              peak_mb=s.get("peak_mb"),device=s.get("device","cpu"),time_s=s["seconds"]))
    return dict(vehicles=vehicles,updates=updates,launches=launches,capacity=rates())


if __name__=="__main__":
    tables=collect()
    for name,rows in tables.items():
        print(name,len(rows))
        if len(sys.argv)>1:
            folder=PACK/sys.argv[1]
            folder.mkdir(exist_ok=True)
            write_table(folder/(name+".csv"),rows)
