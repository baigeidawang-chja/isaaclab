"""Invariants for R6. Synthetic arrays below are tests only, never training evidence."""
from cobra_r6_config import *
bind()
import numpy as np
from audit_cobra_r6 import compare
from data_cobra_r6 import classify,received,load_cases
from metrics_cobra_r6 import paired,rank
from evidence_cobra_r6 import outcome
from test_cobra_r3 import score_sanity


def test():
    assert panels()==read(REG)["panels"] and split()==(GROUPS,BLOCKED)
    for name,n in dict(A=40,commA=24,B=40,V=28,H1=30,H2=30,T=24).items():
        assert len(set(map(key,panels()[name])))==len(panels()[name])==n
    assert digest(ROOT/BASELINE)==SHA and digest(ROOT/FIFTH)==SHA5
    for u in GROUPS["V"]+GROUPS["H"]:
        try:
            guard_training(u,"AB")
        except ValueError:
            pass
        else:
            raise AssertionError("development leak")
    try:
        load_cases(R5,"VY",[])
    except AssertionError:
        pass
    else:
        raise AssertionError("R5 V opened")
    a=dict(complete=True,scored=10000,actions=[[5,6,.12],[6,7,0.]])
    d=dict(override=np.zeros(100,bool),issued=np.arange(100)-1,applied=np.ones(100))
    d["override"][5:7]=True
    d["applied"][6:8]=[.12,0.]
    assert classify(a,d)=="sequence"
    assert classify(dict(a,scored=4600),d)=="incomplete"
    assert classify(dict(a,actions=[[5,1500,0]]),d)=="sustained"
    d["issued"][7]=-1
    assert classify(a,d)=="incomplete"
    d["override"][6]=False
    d["issued"][7]=6
    assert classify(dict(a,actions=a["actions"][:1]),d)=="single"
    d["rx"]=np.zeros((100,22))
    d["rx"][7,2:7]=[0,.32,.34,1,1]
    d["rx"][7,7:12]=[0,.31,.35,1,0]
    assert received(d,.30)==(7,None)
    d["rx"][9,7:12]=[0,.4,.44,1,1]
    assert received(d,.30)==(7,9)
    d.update(physical=np.ones((101,32)),wire=np.ones((100,4)))
    q={k:v.copy() for k,v in d.items()}
    q["rx"][0,0]=1
    q["wire"][9:]=0
    q["physical"][10:]=0
    assert compare(d,q,False)["ok"] and not compare(d,q,True)["ok"]
    q["physical"][9]=0
    assert not compare(d,q,False)["ok"]
    base=[dict(c,behavior=True,controlled=False,hu=1,limit=2,rear_geom=None,safe=True,
               lost=False,redrive=None,C=False,proposal=None,zero=None,nlimit=1,margin_mm=5.) for c in panels()["V"]]
    assert rank(base,base)[0]==0
    for clock in ("joint","nominal"):
        drop=[dict(r,limit=None) if cell(r)==clock and r["road"]=="S06" else r for r in base]
        assert rank(drop,base)[0]==1
        more=[dict(r,safe=False,behavior=False) if cell(r)==clock and r["road"]=="L" else r for r in base]
        assert rank(more,base)[0]==1
        assert paired(base,more,clock)["shared_hold"]["n"]==0
    good=dict(behavior=True,safe=True,complete=True,road="L",redrive=None,lost=False)
    assert outcome(good,dict(good,behavior=False))=="entry"
    assert outcome(good,dict(good,safe=False,lost=True))=="safe"
    return dict(split=True,held_out=True,feedback=True,handback=True,cross_clock=True,selection=True,
                anchor=score_sanity())


if __name__=="__main__":
    out=Path(sys.argv[1])
    assert out.parent==ROOT and read(STATE)["active"]==out.name
    write(out/"done.json",test())
