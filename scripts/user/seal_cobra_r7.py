"""One nomination only. Failed V7 never opens the held-out panel."""
import fcntl

from plan_cobra_r7 import *
from run_cobra_r7 import hashes, live
from metrics_cobra_r6 import paired, floors


def eligible_development():
    tags=common()
    extra=[]
    for n in ("10","12"):
        t=best(tags)
        if not t:
            break
        g=t[0]+n
        if not (ROOT/("D"+g)).exists():
            break
        extra.append(g)
    return tags+extra


def nominate():
    tags=eligible_development()
    leader=best(tags)
    return dict(model=leader,sha=checkpoint(leader)[1] if leader else None,
                tests=[comparison(tag) for tag in tags],code=hashes(),reg=digest(REG),
                stop={u:stop_arm(u) for u in "ABC"},order=["anchor","VY","V7","reload","H1Y","H17","H2Y","H27","H3Y","H37"])


def selection():
    y,b=[result(s) for s in ("VY","V7")]
    assert len(y)==len(b)==28
    a,c=[paired(y,b,k) for k in ("nominal","joint")]
    fail=floors(a,True)+["comm_"+v for v in floors(c,False)]
    fail.extend(k for k in ("stop","joint") if a[k]["net"]<0)
    return {"pass":not fail,"fail":fail,"nominal":a,"communication":c,
            "candidate":digest(ROOT/"nomination.json")}


def reloaded():
    import numpy as np
    from record_cobra_r3 import restore
    assert read(ROOT/"selection.json")["pass"]
    matched=[]
    for r,s in zip(result("anchor"),result("reload"),strict=True):
        assert key(r)==key(s)
        for k in ("packets","sensor","behavior","C","zero","redrive","hu","confirm","margin_mm","limit","lost"):
            assert r[k]==s[k]
        x,y=[restore(stage_path(t),q["record"]) for t,q in (("anchor",r),("reload",s))]
        for k in ("rx","fingerprint","wire","issued","active","stop"):
            np.testing.assert_array_equal(x[k],y[k])
        err=float(abs(x["proposal"]-y["proposal"]).max())
        assert err<1e-8
        matched.append(dict(road=s["road"],error=err,ticks=s["ticks"],wire=s["packets"]))
    assert len(matched)==2
    return dict(ok=True,matched=matched,selection=digest(ROOT/"selection.json"))


def seal(label):
    s=read(STATE)
    assert s["active"] is None and not s["closed"] and live()
    path=ROOT/(label+".json")
    assert not path.exists() and digest(REG)==s["seal"]
    data={"nomination":nominate,"selection":selection,"reloaded":reloaded}[label]()
    write(path,dict(at=now(),**data))
    print(path,digest(path),data.get("model"),data.get("fail"),data.get("ok"))


if __name__=="__main__":
    mount()
    with LOCK.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal(sys.argv[1])
