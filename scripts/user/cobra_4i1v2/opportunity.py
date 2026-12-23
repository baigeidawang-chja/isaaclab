"""When did an interventional probe yield a new measurement? Training diagnostics only."""
from audit import diff
from measure import *


def opportunity(tag):
    folder=ROOT/tag
    cfg=read(folder/"launch.json")
    assert cfg["stage"]=="diag"
    trials=read(folder/"analysis.json")
    table=[]
    for i,c,o,d in verified(tag):
        one=trials[i]
        if c["method"]=="B1":
            continue
        j=next(j for j,q in enumerate(cfg["cases"]) if q["method"]=="B1" and
               all(c[key]==q[key] for key in ("scene","clock","offset")))
        base,u=load_slot(folder,j)
        start=next((k for k,r in enumerate(o) if r.get("d") is not None),None)
        stop=one["stops"][0] if one["stops"] else {}
        send=stop.get("a")
        wire=diff(d["wire"],u["wire"])
        obs=diff(d["rx"],u["rx"])
        state=diff(d["raw"],u["raw"])
        fresh=np.array(d["rx"][:,2:]).reshape(-1,4,5)
        count=affected=0
        if start is not None and send:
            samples=fresh[start+1:send]
            mask=(samples[:,:,3]>0)&(samples[:,:,4]>0)
            count=int(mask.sum())
            if wire is not None:
                affected=int((mask&(samples[:,:,1]>wire*.05)).sum())
        def support(y):
            region=[q for q,t in enumerate(surface(c["scene"])) if t[-1]=="O070"]
            return first((y["tiles"][:,2:,region]>.01).any((1,2)))
        def cross(y):
            return first((y["raw"][:,5:7]>=.30).any(1))
        table.append(dict(tag=tag,slot=i,road=c["scene"],clock=c["clock"],method=c["method"],proposal=start,
            wire=wire,rx=obs,physics_step=state,prefix=wire is not None and (obs is None or obs>wire) and
            (state is None or state>=100*wire),new_rx=count,new_after_change=affected,
            stop_decision=send-1 if send else None,ack=send,b1_first_load=support(u),b1_rear_cross=cross(u),
            first_load=support(d),first_cross=cross(d),rear_mm=stop.get("rear_mm"),reentry_s=stop.get("reentry_s"),
            b1_arrives=trials[j]["summary"]["original_goal"],b1_severe=trials[j]["summary"]["invalid"],
            handled=stop.get("handled"),decision_after_new_evidence=bool(affected and stop.get("handled") and
            obs is not None and obs<send),end=o[-1]["done"],C=one["summary"]["C"],severe=one["summary"]["invalid"]))
    write_table(folder/"opportunity.csv",table)
    print([(r["slot"],r["prefix"],r["new_rx"],r["new_after_change"],r["decision_after_new_evidence"]) for r in table])


if __name__=="__main__":
    opportunity(sys.argv[1])
