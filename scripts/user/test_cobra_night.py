"""Tests independent of simulator and development data."""
import unittest
import numpy as np
from run_cobra_night import routes, EVAL
from test_cobra_risk import packet
from cobra_flex.night import Monitor, median_alert
from cobra_flex.risk_stop import sensors


class NightTest(unittest.TestCase):
    def test_settling_recorder_detects_carryover(self):
        import tempfile
        from pathlib import Path
        import pandas as pd
        from reset_cobra_night import scan
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            np.save(path/"settling.npy", np.zeros((2000,32,43),np.float32))
            p = np.lib.format.open_memmap(path/"physics_01.npy", mode="w+", dtype=np.float32,
                                         shape=(12800,32,44))
            steps = np.repeat(np.arange(128),32)
            slots = np.tile(np.arange(32),128)
            tick = np.where((slots==0)&(steps>=65),steps-85,steps)
            data = pd.DataFrame(dict(slot=slots,step=steps,tick=tick,episode=(tick!=steps).astype(int),
                                     material="D",applied=0))
            x = np.zeros((128,32,23),np.float32)
            x[:,:,22] = (tick>=0).reshape(128,32)
            np.save(path/"frames_01.npy",x)
            self.assertEqual(len(scan(path,data)),33)
            x[85,0,5]=1
            np.save(path/"frames_01.npy",x)
            with self.assertRaises(AssertionError):
                scan(path,data)
            x[85,0,5]=0
            np.save(path/"frames_01.npy",x)
            p[6500,0,39]=.01
            with self.assertRaises(AssertionError):
                scan(path,data)

    def test_single_vehicle_missing_control_frame(self):
        import tempfile
        from pathlib import Path
        import pandas as pd
        from score_cobra_night import single
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            pd.DataFrame([dict(t=t,imu_ax=0.,imu_yaw=0.,**packet(t,gap=.1))
                          for t in [0.,.05,.15]]).to_csv(path/"input.csv",index=False)
            with self.assertRaisesRegex(ValueError, "uninterrupted"):
                single(path,path/"input.csv",path/"result.csv")
            self.assertFalse((path/"result.csv").exists())

    def test_articulation_reset_is_not_usd_parent(self):
        from cobra_flex.night import reset_from_spawn
        normal = np.array([-.08, 0., 1.]) / np.hypot(.08, 1.)
        initial = np.zeros((32, 13))
        initial[:, :3] = normal * .03924
        initial[:, 9] = -.00981
        saved = reset_from_spawn(initial)
        initial[3, :3] = normal * .002
        self.assertAlmostEqual(saved[3, 9], -.00981)
        self.assertGreater(saved[3, :3] @ normal, .039)
        with self.assertRaises(ValueError):
            reset_from_spawn(initial)

    def test_routes(self):
        rows=[r for s in EVAL for r in routes(s)]
        self.assertEqual(len(set(r.key for r in rows)),44)
        self.assertEqual(sum(r.send>=0 for r in rows),6)
        self.assertEqual(sum(r.direct for r in rows),9)
        for r in rows:
            if r.network:
                self.assertEqual(r.latch,r.method.endswith("-Z"))
        self.assertNotIn("O075",[r.material for r in routes("train_HP")])

    def test_median_guard(self):
        m=Monitor()
        for k in range(10):
            t=1+k*.05
            z=m.update(sensors([0.,0.],packet(t,gap=.5),t),t)
            self.assertEqual(median_alert(z,.1),k==9)
        self.assertFalse(median_alert(z,z["m10"]))
        self.assertFalse(median_alert(m.update(sensors([0.,0.],packet(1.5,gap=.5,fresh=False),1.5),1.5),.1))
        self.assertFalse(median_alert(m.update(sensors([0.,0.],packet(1.7,gap=.5),1.7),1.7),.1))

    def test_draw_law(self):
        import torch
        from cobra_flex.night_ppo import conditional
        logits=torch.linspace(-5.,2.,32,requires_grad=True)
        shift=torch.tensor([10.5,0.]*16)
        a,b,h,q=conditional(logits,shift)
        _,logp,entropy,_=conditional(logits,shift,a)
        self.assertEqual(tuple(logp.shape),(32,))
        torch.testing.assert_close((logp-b).exp(),torch.ones_like(b))
        torch.testing.assert_close(q[1::2],logits[1::2].sigmoid())
        torch.testing.assert_close(entropy,h)
        yes=conditional(logits,shift,torch.ones_like(a))[1].exp()
        no=conditional(logits,shift,torch.zeros_like(a))[1].exp()
        torch.testing.assert_close(yes+no,torch.ones_like(q))
        (logp+h).sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        with self.assertRaises(AssertionError):
            conditional(logits,shift[:,None])

    def test_sampler(self):
        from cobra_flex.night_ppo import Exogenous
        noise=Exogenous(42,"primary")
        self.assertEqual([noise.enabled[i:j].sum() for i,j in [(0,10),(10,20),(20,32)]],[5,5,6])
        trace=np.stack([noise.update(np.ones(32,bool),24) for _ in range(2000)])
        self.assertFalse(trace[:,~noise.enabled].any())
        self.assertTrue(all(trace[:,noise.enabled].max(0)>0))
        self.assertGreater(max([len(r) for r in np.split(trace[:,0],np.flatnonzero(np.diff(trace[:,0]))+1)
                                if r[0]>0]),40)
        original=noise.active.copy()
        noise.reset(np.array([0]))
        np.testing.assert_array_equal(original[1:],noise.active[1:])
        self.assertFalse(noise.active[0])
        self.assertFalse(noise.update(noise.enabled,48).any())
        self.assertFalse(noise.update(noise.enabled,72).any())

    def test_learner(self):
        import torch
        from cobra_flex.night_ppo import Exogenous, Policy,Head,learn,conditional
        torch.set_num_threads(1)
        p=Policy("H",None,"cpu")
        v=Head(False,False)
        opt=torch.optim.Adam([*p.actor.parameters(),*v.parameters()],lr=3.e-4)
        batch=[]
        for i in range(5):
            x=torch.randn(16,920)
            x[:,22::23]=1
            risk=p.score(x)
            noise=torch.tensor([10.5,0.]*8)
            with torch.no_grad():
                act,lp,_,_=conditional(p.actor(x,risk),noise)
                val=v(x,risk)
            live=torch.arange(16)>2
            batch.append((x,risk,noise,act,lp,val,torch.randn(16),val,live,~live,torch.full((16,),int(i>0))))
        row,adv=learn(batch,p,v,opt,2)
        self.assertEqual(row["valid"],65)
        self.assertEqual(row["carry"],13)
        self.assertTrue(np.isfinite(adv).all())
        self.assertTrue((adv[:,:3]==0).all())
        self.assertGreater(row["gradient"],0)

    def test_history(self):
        import torch
        from cobra_flex.night_score import windows,RiskScore
        z=torch.randn(55,23)
        z[:,-1]=1
        f=windows(z)
        np.testing.assert_array_equal(z[:40],f[39])
        z[45:]=0
        torch.testing.assert_close(windows(z)[:45],f[:45])
        s=RiskScore("S")
        x=f[41:43].clone()
        x[1,-1]=x[0,-1]
        torch.testing.assert_close(*s(x).unbind())

class ExitTest(unittest.TestCase):
    def test_authorized_only(self):
        from cobra_flex.night_recovery import reverse_packet,evaluate_exit
        from cobra_flex.protocol import decode_command
        packet=list(decode_command(reverse_packet(True,.037245)).values())
        self.assertTrue(np.all(np.asarray(packet)<0))
        self.assertTrue((abs(np.asarray(packet))*.037245<=.05).all())
        x=np.zeros((30000,43))
        x[:1000,3:5]=.31
        x[:1000,7]=-.02
        x[:1000,11:15]=-.53
        x[:1000,35:39]=-.01
        x[:,0]=np.cumsum(x[:,7])*.0005
        cmd=np.zeros((len(x),4))
        cmd[:1000]=-.53
        def judge(p,allow=True,external=False):
            return evaluate_exit(x,np.zeros(len(x)),np.ones_like(cmd),cmd,p,np.array([1.,0.,0.]),
                      permission=allow,protected=True,edge=False,external_brake=external,radius=.037245)["recovered"]
        passive=np.zeros_like(x)
        self.assertTrue(judge(passive))
        cmd[4,:]=-1.5
        self.assertFalse(judge(passive))
        cmd[4,:]=-.53
        x[:1000,35:39]=0
        self.assertFalse(judge(passive))
        x[:1000,35:39]=-.01
        self.assertFalse(judge(x))
        self.assertFalse(judge(passive,False))
        self.assertFalse(judge(passive,True,True))
        x[1,6]=.3
        self.assertFalse(judge(passive))
        x[1,6]=0
        x[-2,11]=.201
        self.assertFalse(judge(passive))
        x[-2,11]=0
        cmd[:]=0
        self.assertFalse(judge(passive))

class DwellTest(unittest.TestCase):
    def test_first_release_cap(self):
        from types import SimpleNamespace
        from cobra_flex.night_ppo import Dwell
        e=SimpleNamespace(last_raw=np.zeros((100,1,43)),yaw=np.zeros((100,1)),
                          tangent=np.array([1.,0.,0.]),danger=np.array([True]))
        d=Dwell(1)
        z={k:np.array([False]) for k in ["first","applied","term","trunc","lost"]}
        s=dict(window=np.array([True]),previous_window=np.array([True]),rear=np.array([False]))
        self.assertEqual(d.update(e,z,s)[0],0.)
        z["first"][:]=z["applied"][:]=True
        total=d.update(e,z,s)[0]
        self.assertAlmostEqual(total,99*.003)
        z["first"][:]=False
        for i in range(12):
            total+=d.update(e,z,s)[0]
        self.assertAlmostEqual(total,3.)
        z["applied"][:]=False
        d.update(e,z,s)
        z["applied"][:]=True
        d.update(e,z,s)
        self.assertFalse(s["eligible"][0])
        z["trunc"][:]=True
        d.update(e,z,s)
        self.assertEqual(d.high[0],0)
