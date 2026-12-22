"""CPU-only: no simulator, holdouts, leases or drive hardware."""
import unittest
from campaign import *
from measure import *
from cobra_flex.r2a_mobility.driver import Lane,follow,double_arc,Differential
from cobra_flex.r2a_mobility.mission import Dispatch
from cobra_flex.flow4h_physics.authority import front
from cobra_flex.r2a_mobility.bench import Bench
from cobra_flex.flow4h_physics.mission import turn_packet


class Check(unittest.TestCase):
    def test_actual_qualification(self):
        if not (ROOT/"qualification.json").exists():
            self.skipTest("still commissioning")
        from stages import selection
        q=selection()
        arms=[]
        for i,c,o,d in verified(q["source"]):
            if i not in q["slots"]:
                continue
            a=evaluate_lane(c,o,d)
            self.assertTrue(a["behavior"] and not a["contact"]["severe"])
            self.assertFalse(a["contact"]["C"])
            arms.append(c["sign"])
        self.assertEqual(sorted(arms),[-1,1])

    def test_arcs(self):
        for u in (.06,.30):
            for d in (-.32,.32):
                t=np.linspace(-2.08,-.18,201)
                a=np.array([double_arc(x,t[0],t[-1],0.,d,u) for x in t])
                np.testing.assert_allclose(a[[0,-1],:2],[[0.,0.],[d,0.]],atol=1e-9)
                np.testing.assert_allclose(np.gradient(a[:,0],t),np.tan(a[:,1]),atol=.003)
                self.assertLess(abs(a[:,2]).max(),.5)

    def test_memory(self):
        m=Differential()
        sample=np.zeros(22)
        x=sample[2:].reshape(4,5)
        x[:,3]=1
        u=np.array([0,4,0,4])
        m.receive(1,sample,u)
        self.assertAlmostEqual(m.memory,.002)
        x[0,2]=.11
        m.receive(2,sample,u)
        self.assertAlmostEqual(m.memory,.002)
        x[0,2]=.05
        m.receive(10,sample,u)
        self.assertAlmostEqual(m.memory,.002)

    def test_first_branch(self):
        if not (ROOT/"s5base/analysis.json").exists():
            self.skipTest("S5 not yet available")
        o,d=load_slot(ROOT/"s5base",2)
        a,b=load_slot(ROOT/"s5base",1)
        for key in b:
            np.testing.assert_equal(b[key],d[key][:len(b[key])])
        self.assertTrue(o[1461]["proposed"]==0 and not d["wire"][1462:].any())

    def test_signed_roundtrip(self):
        for psi in (-2.,2.):
            w=turn_packet(.09,psi,.03724474)
            self.assertTrue(w[0]==w[2] and w[1]==w[3])
            self.assertTrue(w[0]*psi<0<w[1]*psi)
            self.assertTrue((follow(.01,psi,.03724474)>=0).all())
            self.assertFalse(follow(0.,psi,.03724474).any())

    def test_transfer(self):
        from evidence import authority
        if not (ROOT/"S5_pass.json").exists():
            self.skipTest("no S5 completion")
        tag=read(ROOT/"S5_pass.json")["tag"]
        o,d=load_slot(ROOT/tag,2)
        tickets=authority(tag,2,o,d)
        self.assertEqual([q["role"] for q in tickets],
                         ["M3","supplement","stage","change","trial","return","final"])
        self.assertTrue(tickets[2]["stage_park"]["okay"])
        self.assertTrue(tail(d,o,len(o),5.6)["valid"])
        k=tickets[4]["first_nonzero"]
        o[k]["issued"]=k
        with self.assertRaises(AssertionError):
            authority(tag,2,o,d)

    def test_mirror(self):
        from evidence import side_stop
        if not (ROOT/"s6mirror/analysis.json").exists():
            self.skipTest("mirror pending")
        o,d=load_slot(ROOT/"s6mirror",2)
        a,b=side_stop("s6mirror",2,o,d)
        self.assertLess(a["first_load_s"],a["first_cross_s"])
        self.assertLess(a["min_margin_after_send_mm"],0.)
        self.assertGreater(b["min_margin_after_send_mm"],0.)
        self.assertAlmostEqual(a["body_progress_to_peak_mm"]+a["wheel_relative_change_mm"],
                               a["entry_margin_at_send_mm"]-a["min_margin_after_send_mm"])
        self.assertFalse(d["wire"][round(a["send_s"]/.05):].any())

    def test_next(self):
        b=Bench(dict(timeout=35,sign=1,v=.15,w=1.2))
        prev=np.zeros(4)
        for k in range(700):
            u,r=b.step(k,np.zeros(3),None,None,0.,0.,0.,.03725)
            np.testing.assert_equal(prev,u)
            prev=r["queued"]
            self.assertEqual(np.sign(u[1]-u[0]),1 if 80<=k<300 else -1 if 320<=k<540 else 0)

    def test_feed(self):
        p=np.zeros(3)
        d=Dispatch("a")
        d.pose=p
        self.assertIsNone(d.issue(0,"change",2,40,True))
        self.assertFalse(d.accept(("b",0,0),0))
        self.assertTrue(d.accept(d.raise_stop(1),1))
        self.assertIsNone(d.issue(1,"M3",2,40,True))
        q=d.issue(2,"M3",2,40,True)
        w=-np.ones(4)
        self.assertTrue(d.authorized(q,3,"M3",w))
        self.assertFalse(d.authorized(q,3,"M3",-w))
        self.assertFalse(d.authorized(q,43,"M3",w))
        self.assertTrue(d.finish(12,"M3"))
        self.assertFalse(d.authorized(q,13,"M3",w))
        self.assertIsNone(d.issue(13,"center",2,40,True))
        for k,role in enumerate(("stage","center","stage","change","trial","return","final"),13):
            g=d.issue(k,role,1,10,True)
            self.assertIsNotNone(g)
            self.assertFalse(d.authorized(g,k,role,w))
            self.assertTrue(d.finish(k+1,role))
        self.assertTrue(d.start_side("L"))
        self.assertFalse(d.start_side("L"))
        self.assertTrue(d.start_side("R"))
        self.assertFalse(d.start_side("R"))

    def test_permit(self):
        for scene,off in [("S5",0.),("S1",.0113)]:
            with self.assertRaises(AssertionError):
                Lane(dict(scene=scene,offset=off,sign=1))

    def test_hold_exit(self):
        x=np.zeros((8000,43))
        d=dict(raw=x,extra=np.zeros((8000,12)))
        self.assertFalse(parking(d,0,49)["okay"])
        self.assertTrue(parking(d,0,80)["okay"])
        x[7000,0]=.021
        self.assertFalse(parking(d,0,80)["okay"])
        x[7000,0]=0
        x[5999,8]=.011
        self.assertFalse(parking(d,0,80)["okay"])

    def test_severe(self):
        x=np.zeros((100,43))
        aux=np.zeros((100,12))
        x[:,19:23]=4.
        aux[:,5:9]=.037
        aux[:,11]=-1
        d=dict(raw=x,extra=aux,tiles=x[:,19:23,None])
        self.assertTrue(screen(d)["C"])
        x[:19,19:23]=0
        self.assertFalse(screen(d)["C"])
        self.assertFalse(screen(d)["severe"])
        x[19,19:23]=0
        self.assertTrue(screen(d)["severe"])

    def test_gate(self):
        self.assertEqual(identity(),read(REG)["models"])
        self.assertFalse(any("r2b" in x.name.lower() for x in source_list()))

    def test_frozen_demo(self):
        from evidence import authority
        from score import runtime
        if not (ROOT/"demo/analysis.json").exists():
            self.skipTest("no frozen public demonstration")
        self.assertEqual(runtime(),read(ROOT/"frozen.json")["runtime"])
        for i,c,o,d in verified("demo"):
            tag="s5trim_full" if i<3 else "s6mirror"
            dev=read(ROOT/tag/"launch.json")["cases"][i%3]
            self.assertEqual(c,dict(dev,offset=.01130))
            authority("demo",i,o,d)
            if i in (2,5):
                k=next(r["k"] for r in o if any(e["event"]=="safety_cancel" for e in r["events"]))
                self.assertEqual(o[k]["arc_guard"],41)
                self.assertFalse(d["wire"][k+1:].any())
                self.assertFalse(any(r["phase"]=="trial" for r in o))
        _,a=load_slot(ROOT/"demo",2)
        _,b=load_slot(ROOT/"demo",5)
        for k in ("raw","wire","rx"):
            np.testing.assert_equal(a[k],b[k])

    def test_actual(self):
        for folder in batches():
            if not (folder/"exit.json").exists() or not read(folder/"exit.json")["ok"]:
                continue
            if read(folder/"launch.json")["stage"]!="bench":
                continue
            for i,c,o,d in verified(folder.name):
                np.testing.assert_allclose(d["wire"][1:],[v["queued"] for v in o[:-1]],atol=1e-7)
                np.testing.assert_allclose(pairs(d["wire"])[1:],[v["request_delta"] for v in o[:-1]],
                                           atol=np.pi/300+1e-7)
                self.assertLessEqual(screen(d)["tile_error"],1e-4)


if __name__=="__main__":
    unittest.main(verbosity=2)
