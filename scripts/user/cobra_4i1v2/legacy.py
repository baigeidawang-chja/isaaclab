"""Separate historical comparator. Imported only in legacy or legacy_test launches."""
from setup_iv import *


def original(n,cases,m3):
    assert all(c["method"]=="old" for c in cases)
    from cobra_flex.robust_actor import Cache,MODEL,load
    from cobra_flex.axis_gru import load_policy
    from cobra_flex.r2a_mobility.driver import make
    sources=read(A/"qualification.json")["models"]
    y=next(Path(p) for p in sources if p.endswith("frozenY/policy.pt"))
    hu=next(Path(p) for p in sources if p.endswith("HU-Robust.pt"))
    assert sources[str(y)]==sha(y) and sources[str(hu)]==sha(hu)
    proposal=load_policy(y,"A")
    cars=[make(i,dict(c,method="R2A",path=dict(c["path"],return_s=2.85)),proposal,m3)
          for i,c in enumerate(cases)]
    return load(MODEL,None,hu.parent),Cache(n),cars
