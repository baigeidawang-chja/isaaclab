"""Secondary hold attribution, read only; never imported in learner or ranker."""
from pathlib import Path

import numpy as np
import pandas as pd

from run_cobra_triad import path, OLD, write, ID, now
from score_cobra_grid import a, table


def inspect(out):
    f=path("first")
    e=pd.read_csv(path("audit_first")/"exits.csv")
    k="A-L-F0"
    d=pd.read_csv(f/(k+".csv"))
    assert (d.iloc[146:].M1==0).all() and len(d)==746
    x=a.arrays(f,"raw",3,len(d)*100)
    reference=a.arrays(OLD/"scout_01","raw",19,len(d)*100)
    error=abs(reference-x).max()
    assert error<1e-6
    polls=pd.read_csv(f/"polls.csv").query("slot==3")
    rows=[]
    for issue in e[(e.id==k)&(e.window=="long")].itertuples():
        u=round(issue.first_s/a.DT)-1
        v=round(issue.last_s/a.DT)
        raw=x[u:v]
        wheel=int(np.argmax(abs(raw[:,11:15]).max(0)))
        w=a.WHEELS[wheel]
        r=polls[(polls.sample_time_s>=issue.first_s-1.e-9)&(polls.sample_time_s<=issue.last_s+1.e-9)&(polls.wheel==w)]
        observed=d[(d[w+"_sample_time_s"]>=issue.first_s-1.e-9)&
                   (d[w+"_sample_time_s"]<=issue.last_s+1.e-9)&(d[w+"_fresh"]==1)]
        rows.append(dict(id=k,t0=issue.first_s,t1=issue.last_s,duration=issue.duration_s,peak_wheel=w,
                         peak_rad_s=issue.peak_wheel,body_peak=issue.peak_speed,yaw_peak=issue.peak_yaw,
                         sent_zero=True,peak_ramp=abs(raw[:,23:27]).max(),peak_torque=abs(raw[:,35+wheel]).max(),
                         load_min=raw[:,19+wheel].min(),load_max=raw[:,19+wheel].max(),
                         gap_s=a.longest(raw[:,19+wheel]<=.01)*a.DT,
                         sampled=len(r),fresh=len(observed),exceed=int((observed[w+"_encoder_rad_s"].abs()>.2).sum()),
                         net_mm=issue.net_mm,integral_delta=raw[-1,39+wheel]-raw[0,39+wheel]))
    table(rows,out/"episodes.csv")
    return dict(events=len(rows),max_raw_difference=error,matched="A-L-Q146 / A-L-F0",
                total_duration=sum(r["duration"] for r in rows),detected=sum(r["exceed"]>0 for r in rows))
