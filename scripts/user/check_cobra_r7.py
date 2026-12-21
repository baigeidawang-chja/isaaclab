"""R7 invariant checks. The packet injection never enters a simulation or a PPO tape."""
from cobra_r7_config import *
bind()

import numpy as np
import torch
from cobra_flex.patrol import command, ramps
from cobra_flex.axis_gru import WheelHistory, noise, load_policy, axle_ratios
from cobra_flex.distance_gru import load_net
from cobra_flex.hybrid_gru import WARM
from record_cobra_r3 import restore
from score_cobra_r7 import score, reduced_packets
from plan_cobra_r7 import result
from ppo_cobra_r7 import sustained


def checks():
    assert read(REG)["panels"]==panels()
    for g,n in zip(("T","D","V","H"),(16,8,4,12)):
        assert len(GROUPS[g])==n
        if g!="T":
            for u in GROUPS[g]:
                try:
                    guard_training(u)
                except PermissionError:
                    continue
                raise AssertionError("leak")
    assert 1.==sustained(np.ones(5000),np.zeros(5000))
    def interrupted(n):
        bad=np.arange(5000)<n
        return sustained(~bad,bad)
    assert 1.>interrupted(4)>interrupted(2600)>0
    radius=read(G01)["geometry"]["wheel_radius_m"]
    nav=command(.1,radius)
    w=command(.1*np.array([1.,1.,.5,.5]),radius)
    assert np.array_equal(w,ramps(np.zeros(4),w)[-1])
    assert w[2]<w[0]==nav and w[3]==w[2]
    test=np.array([w,np.zeros(4),[0.,0.,w[2],w[3]]])
    one,two=reduced_packets(test,np.full(3,nav),np.arange(3))
    assert one.tolist()==[True,False,False] and not two.any()
    assert (test==0).all(1).tolist()==[False,True,False] and (test[2]>0).any()
    h=WheelHistory(radius)
    h.frame(np.zeros(22),1.)
    h.sent(w,nav,0)
    x=h.frame(np.r_[0.,0.,np.tile([.9,.025,.045,1.,1.],4)],.75)
    assert x[33]==w.mean()/nav and x[37]==.75 and x[28]==0.
    np.testing.assert_allclose(x[[6,11,16,21]],.9-w)
    h.sent(np.zeros(4),nav,1)
    assert h.last[-1]==1.
    m=torch.linspace(.05,1,101,dtype=torch.double)
    for u in (-10.,0.,10.):
        a=axle_ratios(m,torch.full_like(m,u))
        assert (a>=.05-1e-12).all() and (a<=1.).all() and torch.allclose(a.mean(-1),m)
    assert torch.equal(noise(1,1,2)[0],noise(1,1,5)[0])
    return dict(lease=240,isolated_test_wire=w.tolist(),rear_residual=x[16],
                short_exit=interrupted(4),long_exit=interrupted(2600))


@torch.no_grad()
def anchors():
    y=result("DY")
    radius=read(G01)["geometry"]["wheel_radius_m"]
    anchor=[]
    for road in ("S06","L"):
        row=next(s for s in y if s["road"]==road and cell(s)=="nominal" and s["hu"] is not None)
        d=restore(ROOT/"DY",row["record"])
        s=score(d,road,radius,10)
        assert all(s[k]==row[k] for k in ("safe","margin_mm","behavior","limit","confirm","redrive","C") if k in s)
        hist=WheelHistory(radius)
        for i,rx in enumerate(d["rx"]):
            a=d["applied"][i]
            assert np.array_equal(hist.frame(rx,a),d["base"][i])
            hist.sent(d["wire"][i],command(d["nav"][i],radius),d["issued"][i])
        x=torch.tensor(d["x"][row["hu"]-WARM+1:])[None]
        for arm in "ABC":
            net=load_policy(ROOT/BASELINE,arm)
            lo,mu,v,u,_=net.outputs(x)
            active=lambda a:a[0,WARM-1:]
            p=torch.stack(list(map(active,(lo,mu,v))),-1).numpy()
            delta=float(np.max(abs(p-d["proposal"][row["hu"]:,:3])))
            assert delta<1e-8
            m=torch.where(active(lo)>=0,0.,active(mu).clamp(.05,1))
            axes=axle_ratios(m,active(u)).numpy()[:-1]
            first=row["hu"]+1
            wire=command(np.repeat(axes,2,1)*d["nav"][first:,None],radius)
            assert np.array_equal(wire,d["wire"][first:])
            anchor.append(dict(arm=arm,road=road,slot=row["slot"],logit_mu_v_max=delta,matched=len(wire)))
    return anchor


if __name__=="__main__":
    torch.set_num_threads(1)
    tests=checks()
    print(tests)
    if "--full" in sys.argv:
        tests.update(anchors=anchors(),ok=True)
        print(tests)
        assert not (ROOT/"tests.json").exists()
        write(ROOT/"tests.json",tests)
