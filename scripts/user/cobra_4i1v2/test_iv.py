"""Offline numerical checks of the 4I-1 V2 contracts."""
import unittest
from fit import *
from cobra_flex.rl4i1v2.policy import Inputs,Model,BASIS,wheels,UNIT
from cobra_flex.rl4i1v2.temporal import Durations
from cobra_flex.rl4i1v2.batch import Batch
from cobra_flex.rl4i1v2.control import Dispatch
from cobra_flex.flow4h.history import History


class Contracts(unittest.TestCase):
    @torch.no_grad()
    def test_trial_period_only_when_active(self):
        from cobra_flex.rl4i1v2.branch import SustainedTrial, TrialHead
        x=torch.zeros(3,51)
        x[1,41]=1.
        z=torch.rand(3,2,4)
        p=torch.tensor([.1,-.6,.2])
        l=torch.randn(3,3)
        a=SustainedTrial()(x,p,l,z,torch.zeros(2,4))
        b=TrialHead()(x,p,l,z,torch.zeros(2,4))
        expected=torch.zeros_like(z)
        expected[1,:,2]=-.6*.04
        torch.testing.assert_close(a[1]-b[1],expected)
        torch.testing.assert_close(a[0],b[0])
        torch.testing.assert_close(a[2],b[2])

    @torch.no_grad()
    def test_probe_likelihood(self):
        model=Model()
        b=Batch(model,2,44,True,None,"cpu")
        b.probe_scale=3.3
        data=torch.randn(2,51)
        b.evaluation={1:False}
        p=b.tick({i:(row.numpy(),True,bias) for i,(row,bias) in enumerate(zip(data,[5.,0.]))})
        l,m,_,_=model(data[:,None])
        l[0,0,1:]+=torch.tensor([2.75,5.])
        torch.testing.assert_close(l.softmax(-1)[:,0],torch.tensor([r["prob"] for r in p.values()]))
        self.assertEqual(p[1]["probe_bonus"],0.)
        self.assertEqual(p[0]["probe_bonus"],2.75)

    def test_episode_chunks_preserve_ppo_gradient(self):
        torch.manual_seed(111)
        model=Model()
        model.duration=Durations(True,True,True)
        batch=[dict(t=torch.arange(1,n,2),x=torch.randn((n,51)),d=torch.randint(0,3,(n//2,)),
                    z=.01*torch.randn(n//2,4),bias=torch.zeros(n//2)) for n in (44,120,148)]
        old=replay(model,batch,grouped(batch,"cpu"))[0].detach()
        y=torch.randn(len(old),4)
        weight=torch.rand_like(old)
        def result(b):
            model.zero_grad()
            r=epoch_pass(model,batch,b,old,y[:,2],weight,y,None,True)
            return r,torch.cat([p.grad.flatten() for p in model.parameters()])
        a,x=result(3)
        b,z=result(1)
        torch.testing.assert_close(x,z,atol=1e-5,rtol=1.e-4)
        self.assertLess(max(abs(a[k]-b[k]) for k in a),1.e-5)

    def test_innovation_sampling_only(self):
        from cobra_flex.rl4i1v2.control import trial_bias
        x=np.zeros(51)
        x[27]=-1.5
        x[1]=-.07
        self.assertEqual(trial_bias(x,[0],0,True),0.)
        high=trial_bias(x,[0],7.2,True)
        self.assertGreater(high,trial_bias(x,[0],7.2,False))
        self.assertLessEqual(high,7.2)
        x[27]=0.
        self.assertEqual(trial_bias(x,[0],7.2,True),trial_bias(x,[0],7.2,False))

    def test_retry_requires_retirement_and_time(self):
        from cobra_flex.rl4i1v2.control import Patrol
        cfg=dict(side=True,goal=5.6,path=dict(stage_s=-2.08,length=2.),method="C")
        p=Patrol(0,cfg,None,None)
        p.first_stage,p.first_change,p.first_trial=420,1410,1874
        p.auth.tried.append("L")
        p.frontier=.19
        point=np.array([.16,.32,.001])
        p.complete(2200,point,2.75,.03725,True)
        self.assertEqual(p.done,"retry_budget")
        self.assertIsNone(p.q)
        self.assertEqual([r["event"] for r in p.events],
                         ["retired","space","retry_budget","request_replan","blocked"])
        self.assertGreater(p.events[2]["required"],p.events[2]["remaining"])
        p=Patrol(0,cfg,None,None)
        p.complete(2200,point,2.75,.03725,False)
        self.assertEqual(p.done,"exit_not_confirmed")

    def test_trial_credit(self):
        from handoff_credit import trial_cost
        q=dict(summary=dict(attempts=1,task=False,done="expired_trial",invalid=False,handled=True,corridor=True),
               parts=[dict(phase="trial",tracking=False,low_time_s=2.,any_longest_s=3.)],stops=[{}])
        self.assertEqual(trial_cost(q,60).sum(),-12.)
        q["summary"]["task"]=True
        self.assertEqual(trial_cost(q,60).sum(),0.)
        q["summary"].update(task=False,handled=False,done="not_ready")
        q["parts"].append(dict(phase="brake",start=2.,peak_deg=15.))
        q["stops"].append(dict(a=40,entry=.3,rear_mm=80.,rear_load=False))
        self.assertEqual(trial_cost(q,60)[40],-3.5)
        q["stops"][1]["rear_load"]=True
        self.assertEqual(trial_cost(q,60)[40],-8.5)
        q["summary"]["invalid"]=True
        self.assertEqual(trial_cost(q,60).sum(),0.)

    def test_projected_and_raw_gate_differ(self):
        # Near the lateral edge a world yaw close to pi/2 can fit while its
        # slope-projected heading does not. Both tests must pass for reuse.
        psi=1.37
        projected=np.arctan2(np.sin(psi)*AXIS[0],np.cos(psi))
        y=1.80-(extent(psi)[1]+extent(projected)[1])/2.
        self.assertTrue(inside(0.,y,psi))
        self.assertFalse(inside(0.,y,projected))

    def test_trial_conditional_likelihood(self):
        from cobra_flex.rl4i1v2.branch import TrialHead
        import copy
        torch.manual_seed(415)
        parent=Model()
        net=copy.deepcopy(parent)
        net.trial=TrialHead()
        x=torch.randn((174,51))
        x[:,41]=0.
        x[21:121,41]=1.
        x[131:,41]=1.
        # Nominal deterministic policy is unchanged by opening exploration.
        ca=Batch(parent,1,11,False,None,"cpu")
        cb=Batch(net,1,11,False,None,"cpu")
        with torch.no_grad():
            for f in x:
                inputs={0:(f.numpy(),True,0.)}
                self.assertEqual(ca.tick(inputs)[0]["z"],cb.tick(inputs)[0]["z"])
            net.trial.response.weight.normal_(0.,.005)
            runner=Batch(net,1,10,True,None,"cpu")
            rows=[runner.tick({0:(f.numpy(),True,.3)})[0] for f in x]
            self.assertGreater(np.std([r["z"][2] for r in rows[21:121]]),.04)
            s=sequence(rows,dict(obs=x.numpy()),np.zeros((len(x),4)))
        lp=replay(net,[s],grouped([s],"cpu"))[0]
        torch.testing.assert_close(lp,s["old"],rtol=1.e-5,atol=1.e-5)
        lp.sum().backward()
        self.assertTrue((net.trial.response.weight.grad.abs().sum(1)>0).all())

    def test_route_needs_real_attempt(self):
        item=dict(summary={"invalid":False},parts=[],events=[],stops=[
            dict(entry=.3,a=3,handled=True,rear_mm=30,rear_load=False)])
        self.assertEqual(crossing_credit(item,True,10).sum(),0)
        item["events"].append(dict(k=8,event="attempt"))
        self.assertGreater(crossing_credit(item,True,10)[8],0)
        self.assertEqual(crossing_credit(item,False,10).sum(),0)
        item["stops"][0]["rear_load"]=True
        self.assertLess(crossing_credit(item,True,10).sum(),0)
        item["summary"]["invalid"]=True
        self.assertEqual(crossing_credit(item,True,10).sum(),0)

    def test_irregular_credit(self):
        items=[]
        want=[]
        for n,t in [(1000,[60,135,821,980]),(186,[65]),(120,[61,62,63,72])]:
            r=np.zeros(n)
            r[-1]=10
            v=np.arange(len(t),dtype=float)/3
            want.extend(advantage(t,r,v,n,2))
            items.append(dict(t=torch.tensor(t),v=torch.tensor(v),r=torch.tensor(r),next=2.))
        np.testing.assert_allclose(discounted(items,"cpu"),want,atol=1e-6)

    def test_causal_frame(self):
        f=Inputs()
        def row(ts,w,fresh):
            return np.r_[0,0,([w,ts,ts,1,int(fresh)]*4)]
        params=(.10,.10,0.,"forward",[1.,0.,0.])
        for k in range(3):
            x=f(k,row(.05*k,2.,True),np.full(4,k+1.),*params)
        self.assertEqual(x[27],0.)
        self.assertEqual(x[47],3.)
        x=f(3,row(.1,2.,False),np.full(4,5.),*params)
        self.assertEqual(x[31],0.)
        with self.assertRaises(AssertionError):
            f(4,row(.20001,2.,True),np.full(4,5.),*params)

    def test_four_wire_directions(self):
        for i,vec in enumerate(BASIS):
            z=np.eye(4)[i]*.25
            nominal=np.full(4,240*UNIT)
            out,_=wheels(nominal,.1,.03725,0,z)
            np.testing.assert_equal(np.sign(out-nominal),vec)
            probe,_=wheels(nominal,.1,.03725,1,z)
            self.assertTrue(np.all(probe>=0))
            self.assertLess(probe.mean(),out.mean())

    def test_wrong_ack_and_expiry(self):
        a=Dispatch("5")
        a.pose=(0.,0.,0.)
        notice=a.raise_stop(80)
        self.assertFalse(a.accept(("4",0,80),80))
        self.assertTrue(a.accept(notice,80))
        self.assertFalse(a.accept(notice,80))
        ticket=a.issue(144,"M3",2.,30,True)
        self.assertTrue(a.authorized(ticket,145,"M3",np.zeros(4)))
        self.assertFalse(a.authorized(ticket,145,"M3",np.ones(4)))
        self.assertFalse(a.authorized(ticket,175,"M3",np.zeros(4)))
        a.cancel()
        self.assertFalse(a.authorized(ticket,146,"M3",np.zeros(4)))

    def test_anchors(self):
        scope=("car","patrol","a")
        h=History(scope)
        for k in range(100):
            h.append(scope,k,tuple([0.]*22),None if k==0 else (0.,)*4)
            self.assertEqual(h.ready(40),k==99)
        self.assertFalse(h.ready(39))
        x,full,anchor=h.call(40,True)
        self.assertEqual((len(x),len(full),anchor),(40,100,40))
        self.assertEqual(len(h.early(40)),10)

    @torch.no_grad()
    def test_batch_and_no_future(self):
        self.compare_inputs(False)

    @torch.no_grad()
    def test_moments_and_no_future(self):
        self.compare_inputs(True)

    @torch.no_grad()
    def test_lag_and_no_future(self):
        self.compare_inputs(True,True)

    @torch.no_grad()
    def test_persistence_and_no_future(self):
        self.compare_inputs(True,True,True)

    def compare_inputs(self,moments,lag=False,persistence=False):
        torch.manual_seed(104)
        net=Model()
        x=torch.randn((5,95,51))
        a=net(x)[0]
        net.duration=Durations(moments,lag,persistence)
        h,_=net.duration.features(x)
        self.assertTrue(torch.equal(a,a+net.duration.mix(h)))
        nn.init.normal_(net.duration.mix.weight,std=.1)
        def compute(data):
            return net(data)[0]+net.duration.mix(net.duration.features(data)[0])
        single=compute(x)
        y=x.clone()
        y[:,80:]=0.
        torch.testing.assert_close(single[:,:80],compute(y)[:,:80])
        batched=Batch(net,5,7,False,None,"cpu")
        for k in range(x.size(1)):
            actions=batched.tick({i:(z.numpy(),True,0) for i,z in enumerate(x[:,k])})
            torch.testing.assert_close(torch.tensor([r["prob"] for r in actions.values()]),
                                       single[:,k].softmax(-1),atol=2e-6,rtol=1e-5)

    def test_old_weights_rejected(self):
        import subprocess
        cmd="from weights import *;restrict(ROOT);open('/nonexistent/oldHU.pt','rb')"
        p=subprocess.run([sys.executable,"-B","-c",cmd],cwd=HERE,capture_output=True)
        self.assertIn(b"PermissionError",p.stderr)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
