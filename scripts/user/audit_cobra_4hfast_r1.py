"""Independent reloading and strictly causal replay of a public development prefix."""
import numpy as np
import torch

from run_cobra_4hfast_r1 import ROOT, read, sha
from analyze_cobra_4hfast_r1 import data
from fit_cobra_4hfast_r1 import FIT, KINDS, restore, points, probabilities
from cobra_flex.flow4h_r1.predict import Online


def replay():
    torch.set_num_threads(1)
    orders = {}
    for c, o, d, cfg in data("retreat"):
        prefix = c["scene"]
        if prefix not in orders:
            orders[prefix] = (o, d)
        else:
            a,u=orders[prefix]
            end=len(a)
            assert len(o)>end and a[-1]["done"]=="exit_not_confirmed"
            assert all(np.array_equal(z[:len(u[key])],u[key]) for key,z in d.items())
        if c["method"]!="R1":
            continue
        for i,row in enumerate(o):
            if row["src"] in ("M3","supplement") and d["wire"][i].any():
                assert i and i-1==row["issued"]
                np.testing.assert_allclose(d["wire"][i],o[i-1]["queued"])
            if row.get("mark"):
                m=row["mark"]
                assert m["sample"] <= m["arrival"] <= m["decision"] == i
        for kind in KINDS:
            path=FIT/f"{kind}.pt"
            online=Online(path)
            model,p=restore(path)
            actual=probabilities(model,p["mean"],p["scale"],torch.from_numpy(points(o,d)))
            for k,row in enumerate(o):
                y=online.step(k,d["rx"][k],d["wire"][k-1] if k else np.zeros(4),row["original"])
                if k<39:
                    assert y is None
                else:
                    np.testing.assert_allclose([y["early"],1-y["executable"]],actual[k],atol=2e-6)
            print(c["name"],kind,"packets",len(o),"stream/prefix OK",sha(path))
    assert set(orders)=={"S4","S5"}


if __name__=="__main__":
    replay()
