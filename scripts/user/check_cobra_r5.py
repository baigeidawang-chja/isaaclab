"""Offline counterexamples, data separation and receipt tests for the R5 experiment."""
from cobra_r5_config import *
bind()
from data_cobra_r5 import grade,keys
from seal_cobra_r5 import rank
from report_cobra_r5 import paired
from fit_cobra_r5 import supervision,relative
import numpy as np


def test():
    a=dict(controlled=False,complete=True,road="L",safe=True,behavior=False,redrive=None,lost=False)
    loss=dict(a,safe=False,lost=True)
    good=dict(a,behavior=True)
    assert grade(a,loss)=="safe"
    assert grade(good,a)=="hold"
    assert grade(loss,a)=="unranked"
    assert grade(a,dict(loss,redrive=3,loss_s=.2))=="later_restart"
    assert grade(a,dict(loss,redrive=4,loss_s=.2))=="safe"
    assert grade(a,dict(loss,complete=False))=="unknown"
    assert grade(dict(a,controlled=True,actions=[[2,1500,0]]),loss)=="plan_only"
    assert grade(dict(good,road="S06"),a)=="pass"
    history=read(ROOT/"history/done.json")["summary"]
    assert history["n"]==35 and history["only_stop"]==9 and history["only_move"]==1
    assert history["lost_four"]==[0,0,6,14] and history["matched_four"]==29
    assert len(history["double_failed"])==4
    assert digest(OLD)==digest(ROOT/BASELINE)==SHA
    assert split()==(GROUPS,BLOCKED) and panels()==read(REG)["panels"]
    yields=[]
    for seam in SEAMS:
        select_layout(seam)
        for road,mesh in read(REG)["topologies"][seam].items():
            assert [list(t) for t in layout(road,10)]==mesh
        if seam!="primary":
            try:
                layout("S05",10)
            except ValueError:
                yields.append(seam)
            else:
                raise AssertionError("S05 changed under seam")
    select_layout("primary")
    for u in GROUPS["V"]+GROUPS["H"]:
        try:
            guard_training(u,"AB")
        except ValueError:
            pass
        else:
            raise AssertionError("Reserved position accepted")
    x=np.eye(5)
    k=list(keys(x))
    x[-1]=9
    assert list(keys(x))[:-1]==k[:-1] and list(keys(x))[-1]!=k[-1]
    fake=[dict(good,**c,hu=1,limit=2,proposal=None,zero=None,margin_mm=1.,C=True,nlimit=2,rear_geom=None)
          for c in panels()["V"]]
    assert rank(fake,fake)[0]==0
    s=next(i for i in fake if i["road"]=="S06")
    for edit in [dict(limit=None),dict(behavior=False)]:
        assert rank([dict(r,**edit) if r is s else r for r in fake],fake)[0]==1
    bad=[dict(r,safe=False) if r["road"]=="L" else r for r in fake]
    assert rank(bad,fake)[0]==1
    assert next(q for q in paired("unit",fake,bad) if q["metric"]=="safe")["drop"]==4
    result=dict(history=history,blocked=len(BLOCKED),excluded=yields,approved=True)
    if (ROOT/"fitA/learning.json").exists():
        data=read(ROOT/"fitA/learning.json")
        for u in history["double_failed"]:
            v=next(t for t in read(ROOT/"history/done.json")["details"]
                   if [t["parent"],t["slot"],t["j"]]==u)
            assert any(t["grade"] in ("safe","relative") and t["stage"]=="R4/"+v["s_path"]
                       and t["slot"]==v["s_slot"] and not t["target"] for t in data),u
        assert not any(t["um"] in GROUPS["H"]+GROUPS["V"] for t in data)
        result["double_failed_gradients"]=4
    return result


if __name__=="__main__":
    outcome=test()
    print(outcome)
    if len(sys.argv)>1:
        p=Path(sys.argv[1])
        assert p.parent==ROOT and read(STATE)["active"]==p.name
        write(p/"done.json",outcome)
