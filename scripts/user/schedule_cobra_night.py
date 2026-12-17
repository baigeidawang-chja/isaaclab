"""Precommitted stopping rules. Never select a checkpoint or seed by return."""
import numpy as np
import pandas as pd
from run_cobra_night import stage,finished,remaining,CONF,read


def pilot(root,state):
    """Independently re-evaluate first send and all 4000 physics endpoints at coverage gate."""
    path=stage(root,"train_HP")
    rows=[]
    for u in range(1,25):
        d=pd.read_csv(path/f"steps_{u:02}.csv")
        assert len(d)==4096
        np.testing.assert_allclose(d.p_behavior,1/(1+np.exp(-np.log(d.p/(1-d.p))-d.offset)),atol=1.e-5)
        rows.append(d)
    df=pd.concat(rows,ignore_index=True)
    ids=[]
    for slot in range(20,32):
        d=df[df.slot==slot]
        np.testing.assert_array_equal(d.applied,(d.request.shift(fill_value=0).values*d.valid.values))
        assert (d.window>0).any()
        for ep,e in d.groupby("episode"):
            a=e[e.applied>0]
            if not len(a):
                continue
            k=int(a.step.iloc[0])
            assert a.first_zero.iloc[0]==1
            if len(a)<40 or a.step.iloc[39]!=k+39:
                continue
            start=int(e.loc[e.tick==0,"step"].iloc[0])
            sl=[]
            for v in range(start//128,(k+39)//128+1):
                xx=np.load(path/f"physics_{v+1:02}.npy",mmap_mode="r")
                sl.append(xx[max(0,start-128*v)*100:(k+40-128*v)*100,slot,3:7])
            s=np.concatenate(sl)
            if k-start>1 and s[:(k-start-1)*100,:2].max()>=.30 and s[:,2:].max()<.30:
                ids.append((int(slot),int(ep),k))
    audit=pd.read_csv(path/"coverage_24.csv")
    assert len(ids)==audit.loc[audit.material=="O070","clear40"].sum()
    return ids


def skip_reason(root,state,s):
    if s in ("main","audit","figures"):
        return None
    if s=="train_HP":
        return None
    partial=finished(root,"train_HP")["partial"]
    if partial and s!="play_HP":
        return "No actual 40-tick eligible first intervention after the common retry; no full comparison."
    if s.startswith("play_"):
        if s.replace("play","train") not in state["stages"]:
            return "No trained model"
        return None
    if s.startswith("train_"):
        k=s[6:]
        if k in ("HPP","Clean") and finished(root,"main")["gate"]:
            return "Primary protection demonstrated, recovery audit required"
        if k in ("HPP","Clean","HP43","HP44"):
            if remaining(root)<CONF["reserve_s"]+max(2700.,finished(root,"train_HP")["seconds"]*1.25+600):
                return "Insufficient remaining time for an entire additional trial and audit"
    return None
