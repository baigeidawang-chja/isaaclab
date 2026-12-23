"""Read-only verification of the sent wire and the receive-to-decision boundary."""
from collections import Counter
from measure import *
from cobra_flex.rl4i1v2.policy import Inputs, wheels, BASIS


def trace(path, i, c):
    source=read(path/"runtime.json")["source"]
    radius=source["wheels"]["front_left"]["radius_m"]
    rows,d=load_slot(path,i)
    builder=Inputs()
    sent=Counter()
    delta=[]
    first=None
    for k,(r,wire,rx) in enumerate(zip(rows,d["wire"],d["rx"],strict=True)):
        role=r["phase"]
        forward=role in ("forward","trial","final")
        bits=[forward,role in ("M3","stage","supplement"),role in ("center","change","return")]
        obs=builder(k,rx,wire,r["original"],r["ref"],r["ref_yaw"],role,bits)
        np.testing.assert_array_equal(obs,d["obs"][k])
        if "d" in r:
            assert forward and r["bonus"]==0 and r.get("probe_bonus",0)==0
            sent["decisions"]+=1
            sent["probe"]+=int(r["d"]==1)
            sent["protect"]+=int(r["d"]==2)
            sent["argmax_protect"]+=int(np.argmax(r["prob"])==2)
        if r["src"]=="PPO_STOP_ACK":
            assert rows[k-1]["d"]==2 and r["issued"]==k-1 and not wire.any()
            sent["applied_stop"]+=1
        if r["src"]!=c["method"]:
            continue
        assert r["issued"]==k-1 and rows[k-1]["task"]==r["task"] and forward
        last=rows[k-1]
        base=np.array(r["nominal"])
        actual,details=wheels(base,r["ref"],radius,last["d"],np.asarray(last["z"]))
        np.testing.assert_allclose(actual,wire,rtol=0,atol=1e-7)
        change=wire-base
        delta.append(change)
        sent["moves"]+=1
        sent["clip"]+=int(r["clipped"])
        if abs(change).max()>1e-7:
            sent["changed"]+=1
            if first is None:
                first=k
    modes={}
    if delta:
        effects=abs(np.asarray(delta)@BASIS.T/4)>1e-7
        modes=dict(zip(("common","axle","diff","diag"),effects.sum(0).tolist()))
        modes["rank"]=np.linalg.matrix_rank(delta,tol=1e-7)
    return dict(batch=path.name,name=c["name"],weight=c["checkpoint"],n=len(rows),
                t_first_changed=None if first is None else first*.05,**dict(sent),**modes)


if __name__=="__main__":
    report=[]
    for tag in sys.argv[1:]:
        root=ROOT/tag
        cfg=read(root/"launch.json")
        assert cfg["stage"]=="test" and read(root/"exit.json")["ok"]
        for i,c in enumerate(cfg["cases"]):
            if "checkpoint" in c:
                report.append(trace(root,i,c))
    write_table(PACK/"dispatch.csv",report)
    print(len(report),sum(r["n"] for r in report),sum(r["moves"] for r in report))
