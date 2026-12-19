"""R2 admission checks. Does not import Isaac Sim or touch previous runs."""
import sys
from pathlib import Path
import numpy as np
from cobra_r2_config import GROUPS, MiB, BUDGET, RESERVE, admit, layout, guard_training, write
from record_cobra_r2 import store, restore


def causal():
    import torch
    from cobra_flex.hybrid_gru import Stream, WIDTH, Hybrid, likelihood, ratio
    from cobra_flex.patrol import command
    from cobra_flex.risk_stop import Interrupt
    from ppo_cobra_r2 import credit, gae, reductions
    eligible=torch.tensor([[True,False,False],[True,True,True]])
    np.testing.assert_allclose(reductions(eligible,True),[.5,1/6,1/6,1/6])
    np.testing.assert_allclose(reductions(eligible,False),[.25]*4)
    torch.manual_seed(42)
    net=Hybrid().double()
    net.transfer()
    a=torch.tensor([True,False])
    z=torch.tensor([.7,1.2])
    raw=torch.zeros(2)
    l,e=likelihood(raw,raw,raw,a,z)
    z[0]=100
    assert torch.equal(l,likelihood(raw,raw,raw,a,z)[0]) and e[0]<e[1]
    assert ratio(z)[1]==1
    x=torch.randn(2,64,WIDTH,dtype=torch.double)
    full=net(x)
    states=net(x[:,:39])[-1]
    for j in range(39,64):
        pred,states=net.decide(x[:,j:j+1],states)
        np.testing.assert_allclose(pred[:,0],full[0][:,j].detach().numpy(),rtol=0,atol=1e-12)
    x[1]*=10
    x[0,27:]*=-1
    torch.testing.assert_close(net(x)[0][0,:27],full[0][0,:27])
    base=net(x)[0]
    net.residual()
    net.refine()
    torch.testing.assert_close(net(x)[0],base)
    # Even with a positive residual, MOVE remains reachable after STOP.
    with torch.no_grad():
        net.pending_gain.fill_(2.)
        net.stop.weight.zero_()
        net.stop.bias.fill_(-4.)
        x[:,:,-1]=1
        assert (net.decide(x,None)[0][:,5]>0).all()
    st=Stream()
    st.sent=[np.ones(4),np.ones(4)*2]
    obs=np.r_[0.,0.,np.tile([3.,.05,.08,1.,1.],4)]
    assert st.frame(obs,False)[6]==2
    obs[6::5]=0
    assert st.frame(obs,False)[6]==0
    obs[4]=.11
    try:
        st.frame(obs,False)
    except ValueError:
        pass
    else:
        raise AssertionError("Future receive not rejected")
    gate=Interrupt(["pure"])
    emitted=[gate.decide(np.array([r]),np.ones(1,bool))[0] for r in (False,True,False,False)]
    assert emitted==[False,False,True,False]
    assert command(.2*.4,.037)>command(.1*.4,.037)
    d=dict(issued=np.array([-1,0,1,2]),active=np.ones(4,bool),override=np.zeros(4,bool),
           proposal=np.zeros((4,7)),applied=np.array([1.,.4,0.,1.]),wire=np.zeros((4,4)))
    d["proposal"][:,5]=[.4,0.,1.,.6]
    ids,r=credit(d,np.arange(4.)[:,None])
    assert ids.tolist()==[0,1,2] and r.tolist()==[1,2,3]
    np.testing.assert_allclose(gae(r,np.zeros(3),0.,1.,1.),[6,5,3])
    np.testing.assert_allclose(gae(r,np.zeros(3),4.,1.,1.),[10,9,7])
    return True


def check(out):
    result={}
    for n in [1,53]:
        arrays=dict(rx=np.arange(n*22,dtype=float).reshape(n,22),raw=np.zeros((n*100,43),np.float32))
        arrays["raw"][-1,0]=1
        index=store(out,n,arrays,"train")
        recovered=restore(out,index)
        for k,v in recovered.items():
            np.testing.assert_array_equal(v,arrays[k])
        result[str(n)]=index
    for use,free in ((BUDGET-1,2*RESERVE),(0,RESERVE+1)):
        def denied(size,kind):
            admit(use,free,size,kind)
        try:
            store(out,2,arrays,"train",denied)
        except OSError:
            assert not (out/"car_002.npz").exists()
        else:
            raise AssertionError("Admission not enforced")
    admit(0,RESERVE+128*MiB,80*MiB,"train")
    for u in GROUPS["V"]+GROUPS["H"]:
        try:
            guard_training(u)
        except ValueError:
            continue
        raise AssertionError("Split violation")
    for road,end in zip(("D","S05","S07","S08","S09","L"),(.3,.377,.4078,.4232,.4386,2.3)):
        for grid in ([12] if road=="S09" else [12,10]):
            rows=layout(road,grid)
            assert len(rows)==grid
            assert [r[:-1] for r in rows]==[r[:-1] for r in layout("D",grid)]
            for y in (-1,1):
                half=[r for r in rows if r[3]<y<r[4]]
                assert all(a[2]==b[1] for a,b in zip(half,half[1:]))
                assert all((r[-1]=="O070")==(.30<=r[1]<r[2]<=end) for r in half)
                assert max((r[2] for r in half if r[-1]=="O070"),default=.30)==end
    assert len(layout("S09",10))==10
    assert max(r[2] for r in layout("S09",10) if r[-1]=="O070")==.4386
    write(out/"done.json",dict(storage=result,denials=2,layout=True,split=True,causal=causal()))
    print("storage roundtrip / refusal / split / layout passed")


if __name__=="__main__":
    check(Path(sys.argv[1]))
