"""4G-1 V2 software-only counterexamples. No simulation or weight updates."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from run_cobra_triad import OFFSETS, SPEC, read, MODULE
from analyze_cobra_triad import parking, prefix, demo
from learn_cobra_triad import aggregate
from score_cobra_grid import a, history
from cobra_flex.triad import GO, PROBE, STOP, choose, ratio, Trial, encode
from cobra_flex.robust_actor import Mission
from cobra_flex.risk_stop import Interrupt, sensors, hold_runs
from cobra_flex.coherent_policy import shifted
from cobra_flex.patrol import Receiver, CFG


class TriadContract(unittest.TestCase):
    def test_temporal_alignment(self):
        f=np.zeros((1,40,23))
        f[:,:,22]=1
        u=np.ones((1,40,4,2))
        u[0,:,:,0]=np.arange(40)[:,None]
        wheel=f[0,-1,2:22].reshape(4,5)
        wheel[:,1]=[.1,.25,.4,.5]
        wheel[:,3:]=1
        z=encode(f,u,"recent")[0,175:].reshape(6,18)
        self.assertEqual(z[-1,2:6].tolist(),[-39.,-38.,-38.,-37.])
        wheel[0,4]=wheel[1,3]=0
        u[0,-2,2,1]=0
        y=encode(f,u,"recent")[0,175:].reshape(6,18)
        self.assertEqual(y[-1,2:6].tolist(),[0.,0.,0.,-37.])
        self.assertTrue(torch.equal(z[:-1],y[:-1]))

    def test_trinary(self):
        self.assertEqual(int(choose([.31,.29,.40])),STOP)
        self.assertEqual(int(choose([.3,.3,.3])),GO)
        with self.assertRaises(ValueError):
            choose([.7,.3])

    def test_dispatch(self):
        # HU has fired; the first PROBE is not a brake. A mixed task batch
        # should still vote and execute independently, including after a STOP.
        gate=Interrupt(["pure","pure"])
        motion=np.ones(2,bool)
        f=np.zeros((2,23))
        task=Mission("one","test")
        logits=[[.3,.45,.25],[.31,.29,.40],[.6,.2,.2],[.6,.2,.2]]
        for k,p in enumerate(logits):
            hit=choose(p)==STOP
            accepted=gate.decide(np.array([hit,False]),motion,f,k*.05)
            msg=task.step(k,float(hit),True,.1,f[0])
            self.assertEqual(accepted.tolist(),[k==2,False])
            self.assertEqual(msg["blocked"],k==3)
            self.assertEqual(msg["allowed"],k<2)
        self.assertEqual(len(task.acks),1)
        self.assertEqual(len(gate.receivers[1].events),0)

    def test_probe_not_always_effective(self):
        self.assertEqual(ratio(PROBE,.03,.05),1.)
        self.assertEqual(ratio(PROBE,.1,.05),.5)
        self.assertEqual(ratio(STOP,.1,.05),0.)
        self.assertEqual(ratio(GO,.1,.05),1.)

    def test_no_current_or_future_command(self):
        packets=np.arange(188,dtype=float).reshape(-1,4)
        f=np.zeros((47,40,23),np.float32)
        f[:,:,-1]=1
        u=shifted(packets)
        packets[42:]+=2.
        x=encode(f,u,"history")
        f[43:,:,0]=3.
        y=encode(f,shifted(packets),"history")
        torch.testing.assert_close(x[:43],y[:43],rtol=0,atol=0)
        self.assertFalse(torch.equal(x[43:],y[43:]))

    def test_invalid_packet(self):
        r={w+"_feedback_valid":False for w in a.WHEELS}
        r.update(front_left_feedback_valid=True,front_left_receive_time_s=.2,front_left_sample_time_s=.1,
                 front_left_encoder_rad_s=2,front_left_fresh=0,front_left_age_s=.05)
        with self.assertRaises(ValueError):
            sensors((0.,0.),r,.15)
        r["front_left_age_s"]=.1
        self.assertEqual(sensors((0.,0.),r,.2)[6],0)

    def test_intersection(self):
        meta=pd.DataFrame(dict(group=["A"]*5,road=["L","L","S09","L","S09"],
                               action=[1,2,1,2,0],phase=["probe","brake","probe","brake","release"]))
        _,mask,_,info=aggregate(torch.tensor([[0],[0],[0],[1],[1]]),meta)
        self.assertEqual(mask.tolist(),[[False,True,False]])
        self.assertEqual(info.status.eq("conflict").sum(),2)

    def test_groups(self):
        self.assertFalse(set(OFFSETS.values())&set(CFG["reserved_unused"]["origin_s_m"]))
        for group in ["V","H1","H2","Op","Om"]:
            with self.assertRaises(ValueError):
                Trial(group,"L","x","Probe",replace_k=146,alternative=0)
            with self.assertRaises(AssertionError):
                demo([],None,group+"-L-X","L","x",[],0,.05)

    def test_hidden_pending_is_not_an_alternative(self):
        d=pd.DataFrame(dict(group=["A"]*4,road=["L"]*4,source=["trial"]*4,
            id=["a","a","b","b"],action=[1,1,2,2],phase=["probe","probe","brake","hold"]))
        x=torch.tensor([[0],[1],[0],[1]])
        _,mask,_,log=aggregate(x,d,True)
        self.assertEqual(mask.tolist(),[[False,True,True]])
        self.assertEqual(log.status.eq("conflict").tolist(),[False,True,False,True])

    def test_endpoint_count(self):
        self.assertFalse(any(c is not None for _,_,c in hold_runs(np.ones(1000,bool))))
        self.assertEqual(hold_runs(np.ones(1001,bool))[0][2],1000)

    def test_post_horizon_isolation(self):
        # Synthetic contract fixture, never used for supervision or physical results.
        k=146
        cut=(k+120)*100
        x=np.zeros((cut+400,43))
        x[:,3:5]=.35
        x[:,5:7]=.2
        x[:,19:23]=4.
        x[:k*100,7]=.05
        yaw=np.zeros((len(x),5))
        z=np.zeros((len(x),4,10))
        z[:,:,0]=4.
        d=pd.DataFrame({w+"_sent":np.zeros(len(x)//100) for w in a.WHEELS})
        d.iloc[:k]=2.
        def verdict(end=None):
            return parking(x[:end],yaw[:end],z[:end],d,0.,k,k-1)
        ref=verdict(cut)
        self.assertTrue(ref["C"])
        x[cut:,1]=4.
        x[cut:,19:23]=0.
        yaw[cut:,0]=2.
        z[cut:,:,1]=400.
        d.iloc[k+120:]=2.
        self.assertEqual(verdict(),ref)
        self.assertFalse(verdict(cut-1)["ok"])
        x[:,7]=0.
        x[cut:,7]=-.05
        self.assertIsNone(verdict()["decel"])
        self.assertFalse(verdict()["ok"])
        self.assertEqual(verdict(),verdict(cut))

    def test_no_reset_at_first_crossing(self):
        from cobra_flex.grid_plan import observed_frames
        f=np.zeros((2,40,23))
        result=observed_frames(f,np.ones((2,23)),np.array([True,True]),np.array([True,False]))
        self.assertEqual(result[0,-1,0],1)
        self.assertEqual(result[1,-1,0],0)

    def test_long_tail_cannot_reorder(self):
        from rank_cobra_triad import rank, COLUMNS
        records=[]
        for model in ["main","other"]:
            for group in ("A","Am","Ap","V"):
                for road in ("D","S05","S09","L"):
                    r=dict.fromkeys(COLUMNS,0)
                    r.update(road=road,group=group,method=model,first_probe=137,release=147,
                             own=True,behavior=True,passage=road!="L",ind_safe=True,ind_ok=True,
                             ind_C=model=="main",send=146,ind_dmin_mm=8.,weight=model)
                    records.append(r)
        d=pd.DataFrame(records)
        result=rank(d,["other","main"])
        self.assertEqual(result.iloc[0].method,"main")
        for col in ("contact","strict_pair","long","long_C","both_C","redrives","lost","margin_mm"):
            d[col]=d.method=="other"
        pd.testing.assert_frame_equal(result,rank(d,["other","main"]))
        d.loc[d.road=="S05","probe_ticks"]=8000
        pd.testing.assert_frame_equal(result,rank(d,["other","main"]))
        d["send"]=np.nan
        missing=d.drop(columns=[name for name in COLUMNS if name.startswith("ind_")])
        self.assertFalse(rank(missing,["other","main"]).hazard_safe.any())

    def test_short_supervision_same_after_extension(self):
        rows=[]
        d=pd.DataFrame(dict(ref=np.ones(300),hu=np.ones(300),**{w+"_sent":np.zeros(300) for w in a.WHEELS}))
        actions=np.full(300,STOP)
        demo(rows,d,"A-L-Q","L","fixture",actions,266,.05)
        d.iloc[266:]=1.
        actions[266:]=GO
        other=[]
        demo(other,d,"A-L-Q","L","fixture",actions,266,.05)
        self.assertEqual(rows,other)
        x=torch.arange(len(rows)).view(-1,1)
        for field in (0,1):
            self.assertTrue(torch.equal(aggregate(x,pd.DataFrame(rows))[field],
                                        aggregate(x,pd.DataFrame(other))[field]))

    def test_compatible_full_paths(self):
        from coherent_cobra_triad import compatible
        d=pd.DataFrame(dict(source=["test"]*6,id=["a","a","b","b","c","c"],
            group=["A"]*6,road=["L"]*4+["S09"]*2,j=[0,1]*3,action=[2,2,1,2,1,0]))
        x=np.array([[1],[2],[1],[3],[1],[4]])
        ids,ledger=compatible(x,d)
        self.assertEqual(sorted(ids),[2,3,4,5])
        self.assertEqual(ledger[ledger.selected].id.tolist(),["b","c"])
        x[-1]=3
        self.assertIsNone(compatible(x,d)[0])
