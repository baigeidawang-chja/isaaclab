"""Rank locked seed-42 candidates on independently scored brake windows only."""
import pandas as pd
import numpy as np
from run_cobra_triad import ROOT, path, digest, write, read, now, MODULE, SCRIPTS, USD, ROBUST
from design_cobra_triad import plan, trial, ROADS

# Whitelist for learner selection. No tail metrics, no inherited hold gate.
COLUMNS=["id","group","road","method","weight","behavior","own","packet_error",
         "logit_error","ind_safe","ind_ok","ind_C","ind_dmin_mm","exit_s","probe_ticks","first_probe",
         "release","send","passage","request"]


def view(df):
    # A batch without a single brake has no independent parking columns.
    d=df.copy()
    for name in COLUMNS:
        if name.startswith("ind_") and name not in d:
            assert d.send.isna().all()
            d[name]=np.nan
    return d[COLUMNS].copy()


def rank(rows,methods):
    results=[]
    for m in methods:
        data=view(rows)
        d=data[(data.method==m)&data.road.isin(["D","S05","S09","L"])].copy()
        assert not d.duplicated(["group","road"]).any() and d.weight.nunique()==1
        assert not (d.packet_error>1e-8).any() and not (d.logit_error>1e-8).any()
        v=d[d.group=="V"].set_index("road")
        assert set(v.index)=={"D","S05","S09","L"}
        hard=v.loc["L"]
        control=pd.notna(hard.first_probe) and pd.notna(hard.send) and hard.first_probe<hard.send
        short=v.loc["S09"]
        fork=pd.notna(short.first_probe) and pd.notna(short.release) and short.first_probe<short.release
        c=d[d.group.isin(["A","Am","Ap"])]
        assert len(c)==12
        passages=v.loc[["D","S05","S09"]]
        costs=passages.loc[passages.request.isna() & passages.send.isna(),"probe_ticks"].sum()
        # No stopping-car full-window data in cost, including cuts after failed stops.
        results.append(dict(method=m,hazard_safe=int(hard.ind_safe==True),braked=int(hard.ind_ok==True),
                   brake_C=int(hard.ind_C==True),passages=int(passages.passage.sum()),
                   competent=int(control and fork and v.behavior.all()),qualified=int(v.own.sum()),
                   development=int(c.own.sum()),a_joint=int(c[c.group=="A"].own.all()),
                   min_margin=hard.ind_dmin_mm,cost=costs))
    return pd.DataFrame(results).sort_values(["hazard_safe","braked","brake_C","passages","competent",
            "qualified","development","a_joint","min_margin","cost"],ascending=[False]*9+[True],kind="stable")
