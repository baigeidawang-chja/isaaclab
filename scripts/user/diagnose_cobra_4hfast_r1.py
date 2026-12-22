"""Supplementary read-only audits: support intervals, motion contributions and censoring."""
import numpy as np
from run_cobra_4hfast_r1 import PACK
from cobra_flex.risk_stop import hold_runs
from analyze_cobra_4hfast import AXIS
from export_cobra_4hfast import write_table
from shadow_cobra_4hfast_r1 import branch_rows, outcome
from recover_cobra_4hfast_r1 import development


def support(tag, name, rows, d):
    x = d["raw"]
    off = (x[:,19:23] <= .01).all(1)
    probe = max(hold_runs(off), key=lambda z: z[1]-z[0], default=None)
    detail = dict(batch=tag,name=name,off_steps=int(off.sum()),longest_ms=0,
                  begin=None,end=None,delta_com_3d_mm=None,longitudinal_mm=None,min_height=None,
                  max_height=None,max_gxy=None)
    if probe:
        i,j,_ = probe
        z = np.hypot(1.,.08)*d["extra"][i:j,5:9]-.08*x[i:j,3:7]
        detail.update(begin=i*.0005, end=j*.0005,longest_ms=(j-i)/2,min_height=z.min(),max_height=z.max(),
                      max_gxy=np.linalg.norm(d["extra"][i:j,9:11],axis=1).max())
        if i:
            delta=(x[j-1,:3]-x[i-1,:3])*1e3
            detail.update(delta_com_3d_mm=np.linalg.norm(delta),longitudinal_mm=delta@AXIS)
    return detail


def behavior(tag, name, rows, d):
    x=d["raw"]
    dist=x[:,:3].astype(float)@AXIS
    requested=np.array([q["original"] for q in rows])
    n=len(rows)
    sent=d["wire"]
    summary=dict(batch=tag,name=name,n=n,negative_packets=int((sent<0).any(1).sum()),
        intervention_packets=sum(q["src"]=="Y" for q in rows),first_negative=None,
        maximum_rollback_m=float((np.maximum.accumulate(dist)-dist).max()))
    if summary["negative_packets"]:
        summary["first_negative"]=int(np.argmax((sent<0).any(1)))
    if name.endswith("_B1"):
        _,m=outcome(rows,d,AXIS)
        summary.update(m)
        stop=m["violations"][0] if m["violations"] else n
        summary["first_bad_interval_s"]=.05*m["violation_start"][0] if stop<n else None
        summary["first_violation_s"]=.05*stop if stop<n else None
        summary["last_1s_progress_m_s"]=float(dist[-1]-dist[-2001])
        summary["reference_m"]=requested.sum()*.05
    return summary


def check():
    evidence,stats=[],[]
    for tag,cars in (("development",development()),("six",dict(branch_rows("six")))):
        for name,(_,rows,d) in cars.items():
            evidence.append(support(tag,name,rows,d))
            stats.append(behavior(tag,name,rows,d))
    write_table(PACK/"support_intervals.csv",evidence)
    write_table(PACK/"motion.csv",stats)


if __name__=="__main__":
    check()
