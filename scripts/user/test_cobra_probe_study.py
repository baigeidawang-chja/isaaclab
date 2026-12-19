"""Offline tests for the 4G-1R manifest, one-tick teacher and control contract."""
from dataclasses import replace
import unittest

import numpy as np
import pandas as pd
import torch

from design_cobra_probe import trial, groups
from cobra_flex.adaptive_probe import DEV, GROUPS, admissible, Timer, GO, STOP, PROBE
from cobra_flex.grid_net import Model
from cobra_flex.triad import choose, encode
from cobra_flex.patrol import CFG


class Contract(unittest.TestCase):
    def test_matching_rank(self):
        from rank_cobra_probe import rank
        frames=[]
        for key in ("M1","M2"):
            for r in ("D","S05","S09","L"):
                frames.append(dict(group="Vnewm45",road=r,method=key,task=False,weight=key,teacher=0,
                    send=146 if r=="L" else None,first_probe=137,release=146,calls=400,
                    own=True,behavior=True,passage=r!="L",exit_s=17.,ind_safe=key=="M1",
                    ind_continuous=True,ind_dmin_mm=8 if key=="M1" else -2,
                    hold_C=key=="M2",margin_mm=100))
        data=pd.DataFrame(frames)
        def order(d):
            return rank(d,["M2","M1"],["Vnewm45"])
        base=order(data)
        self.assertEqual(base.iloc[0].method,"M1")
        data["hold_C"]=~data.hold_C
        data["margin_mm"]=-200
        data["redrives"]=250
        pd.testing.assert_frame_equal(base,order(data))
        for d in (data.assign(group="Hnewm25"),data.assign(teacher=1),data.assign(task=True),
                  data.iloc[:-1],pd.concat([data,data])):
            with self.assertRaises(ValueError):
                order(d)

    def test_conflicting_aux(self):
        from select_cobra_probe import auxiliary_samples
        x=torch.tensor([[0],[0],[1],[2],[3],[4]],dtype=torch.float64)
        a=pd.DataFrame(dict(head=["brake"]*4+["release"]*2,target=[1,0,0,1,1,1],group=list("abcdab")))
        heads,log=auxiliary_samples(a,x,Model(1,3))
        self.assertEqual(sorted(heads),[1])
        self.assertEqual(log.status.eq("conflict").sum(),2)
        self.assertEqual(log.status.eq("insufficient").sum(),2)

    def test_whole_route(self):
        from select_cobra_probe import whole_paths
        meta=pd.DataFrame(dict(group="A",road=["S09"]*4+["L"]*2,source="p",id=list("aabbcc"),
             action=[1,0,1,0,1,2],phase=["trigger","release"]*2+["trigger","brake"],
             j=[0,1]*3,j0=0,cut=3,margin=np.nan,exit=17))
        x=torch.tensor([[0],[1],[0],[2],[0],[1]])
        chosen,_=whole_paths(meta,x)
        self.assertEqual(list(chosen.id),list("bbcc"))

    def test_training_boundary(self):
        from dataset_cobra_probe import materialize
        for group in ("V","H1","H2","Om","Op","Vnewm45","Hnewp25","Hnewp75d"):
            with self.assertRaises(ValueError):
                materialize(pd.DataFrame(dict(group=[group])),["A0","R1","R2","R3","R4","R5"],"history")

    def test_adjacent_not_interchangeable(self):
        from select_cobra_probe import whole_paths
        data=[]
        inputs=[]
        for key,actions in [("a",[1,1,2,2,2]),("b",[1,1,1,2,2]),("c",[0,1,1,2,2])]:
            for j,u in enumerate(actions):
                data.append(dict(group="A",road="L",source="s",id=key,j=j,j0=0,cut=6,
                                 action=u,wire=float(u),margin=4.,exit=np.nan,phase="hold"))
                inputs.append([j,0 if key!="c" else 1])
        _,ledger=whole_paths(pd.DataFrame(data),torch.tensor(inputs),matched_switches=True)
        self.assertEqual(list(ledger.adjacent),[1,1,0])

    def test_strict_split(self):
        seen=["A0","R1","R2","R3","R4","R5"]
        self.assertEqual(sum(len(groups(s)) for s in seen[1:]),36)
        self.assertEqual(len(groups("Vnew")),4)
        self.assertEqual(len(groups("Hnew")),6)
        self.assertEqual(len(groups("Hdelay",True)),4)
        train={GROUPS[g]["offset"] for g in DEV}
        self.assertFalse(train.intersection(CFG["reserved_unused"]["origin_s_m"]))
        for g,c in GROUPS.items():
            if g not in DEV:
                self.assertNotIn(c["offset"],train)
                with self.assertRaises(ValueError):
                    admissible(g,seen+[c["split"]])
                with self.assertRaises(ValueError):
                    trial(g,"L","X","Probe",replace_k=152,alternative=2,parent="bad")
            else:
                admissible(g,seen)
        with self.assertRaises(ValueError):
            admissible(groups("R2")[0],["A0","R1"])

    def test_teacher_dispatch(self):
        for i in (0,1,2,4):
            r=trial("R1p15","L","B","Probe",replace_k=143,wait=i,alternative=STOP,duration=1500,parent="p")
            sent=[GO]+[r.intervene(j,GO)[1] for j in range(200)]
            self.assertEqual(sent[142],GO)
            self.assertEqual(sent[143:143+i],[PROBE]*i)
            self.assertEqual(sent.index(STOP),143+i)
            one=replace(r,wait=0,duration=1,alternative=PROBE)
            self.assertEqual(one.intervene(142,GO),(True,PROBE))
            self.assertEqual(one.intervene(143,STOP),(False,STOP))

    def test_common_action_prefix(self):
        r=trial("R2m65","L","Common","Probe",replace_k=138,common_go=2,wait=6,
                alternative=STOP,duration=1500,parent="challenge2/ref")
        self.assertEqual([r.intervene(j,PROBE) for j in range(136,144)],
                         [(False,PROBE)]+[(True,GO)]*2+[(True,PROBE)]*4+[(True,STOP)])
        with self.assertRaises(ValueError):
            replace(r,common_go=7)
        with self.assertRaises(ValueError):
            replace(r,replace_k=-1)
        self.assertNotIn("common_go",trial("A","L","Test","Probe").row())

    def test_identity(self):
        r=trial("A","L","Ref","Probe")
        for invalid in (dict(task=True),dict(delay=.005),dict(phase=.5),dict(sha="bad"),
                        dict(offset=-.01),dict(fixed=4),dict(method="FakeTask"),dict(wait=2)):
            with self.assertRaises(ValueError):
                replace(r,**invalid)

    def test_order_independence(self):
        rng=np.random.default_rng(4)
        f=rng.normal(size=(3,40,23))
        u=rng.uniform(size=(3,40,4,2))
        u[...,1]=1
        torch.manual_seed(42)
        for name in ("history","commands","single","sensors","recent"):
            x=encode(f,u,name)
            network=Model(x.shape[1],3)
            score=network(x).detach().numpy()
            p=encode(f[[2,0,1]],u[[2,0,1]],name)
            self.assertTrue(np.array_equal(choose(score)[[2,0,1]],choose(network(p).detach().numpy())))

    def test_timer_is_not_policy(self):
        timer=Timer(2)
        frames=np.ones((40,23))
        self.assertEqual([timer(frames,None) for _ in range(3)],[PROBE,PROBE,STOP])
        frames[-1,0]=0
        self.assertEqual(timer(frames,None),STOP)
        self.assertEqual(choose([2.,0.,1.]),GO)

    def test_future_truth_and_queued_packet_not_available(self):
        from score_cobra_grid import history,a
        j=44
        t=np.arange(64)*.05
        table=pd.DataFrame(dict(t=t,imu_ax=t**2,imu_yaw=-t))
        for w in a.WHEELS:
            table[w+"_feedback_valid"]=1
            table[w+"_encoder_rad_s"]=t*2
            table[w+"_sample_time_s"]=t-.03
            table[w+"_receive_time_s"]=t-.005
            table[w+"_age_s"]=.03
            table[w+"_fresh"]=1
            table[w+"_sent"]=t
        f,u=history(table)
        altered=table.assign(pos=50.,friction=.09,truth_speed=45.,world_yaw=5.,contact=12.)
        altered.loc[j+1:,"imu_yaw"]=20
        for w in a.WHEELS:
            altered.loc[j+1:,w+"_encoder_rad_s"]=-12
            altered.loc[j:,w+"_sent"]=0
        g,v=history(altered)
        np.testing.assert_array_equal(f[:j+1],g[:j+1])
        np.testing.assert_array_equal(u[:j+1],v[:j+1])
        self.assertFalse(np.array_equal(u[j+1],v[j+1]))
        for mode in ("history","recent","single","sensors","commands"):
            x=encode(f,u,mode)
            y=encode(g,v,mode)
            net=Model(x.shape[1],3)
            with torch.no_grad():
                torch.testing.assert_close(net(x)[:j+1],net(y)[:j+1],atol=0,rtol=0)
        altered.loc[j,w+"_receive_time_s"]=t[j]+.001
        with self.assertRaises(ValueError):
            history(altered)

    def test_task_or_bypass_not_active_pair(self):
        from rank_cobra_probe import pair_rows
        rows=[dict(id=r,method="candidate",group="A",road=r,task=False,teacher=0,weight="x",
                   send=150 if r=="L" else None,first_probe=141,release=150,calls=51,
                   own=True,behavior=True,exit_s=18.,passage=r=="S09",ind_safe=True,
                   ind_continuous=True,ind_dmin_mm=4.,margin_mm=3.) for r in ("S09","L")]
        data=pd.DataFrame(rows)
        self.assertTrue(pair_rows(data).active.iloc[0])
        for view in (data.assign(task=True),data.assign(calls=0),data.assign(teacher=2),
                     data.assign(first_probe=None),data.assign(release=None)):
            self.assertFalse(pair_rows(view).active.iloc[0])
