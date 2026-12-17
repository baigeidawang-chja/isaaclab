"""4F-1: audit raw records in fresh directories without rewriting the prior study."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from run_cobra_night import read, write, digest, stage, finished, routes
import analyze_cobra_risk as a
import compare_cobra_risk as c
from cobra_flex.night import Monitor, median_alert, RAD_S_PER_UNIT


def features(d):
    monitor=Monitor()
    return pd.DataFrame([monitor.update(f,t) for t,f in zip(d.t,a.reconstruct(d))])


def history(root,out):
    cfg=read(root/"preregistration.json")
    old=Path(cfg["old"])
    index=read(old/"raw_hashes.json")
    assert digest(old/"raw_hashes.json")==cfg["old_index"]
    for p,h in index.items():
        assert digest(old.parent/p)==h,p
    stages=["baseline","grid","reference","play"]
    for p in ["audit.json",*stages]:
        (out/p).symlink_to(old/p)
    for s in stages:
        a.batch(out,s)
    c.visibility(out)
    c.compare(out,stages)
    data=pd.read_csv(out/"analysis/conditions.csv").set_index("id")
    prev=pd.read_csv(old/"analysis/conditions.csv").set_index("id")
    cols=["n","first_center_s","rear_center_s","send_s","hold_breaks","strict_hold","contact_ok","dmin_mm","protection","exit_s"]
    pd.testing.assert_frame_equal(data[cols].sort_index(),prev[cols].sort_index())
    b=data[data.stage=="grid"]
    assert len(data)==59 and len(b)==29 and (b.dmin_mm>0).sum()==27 and b.confirm_s.notna().all()
    assert b.strict_hold.sum()==4 and b.hold_breaks.sum()==290
    assert b.loc[["O070-G128","O070-G129","O070-G130"],"hold_breaks"].tolist()==[46,0,12]
    peak={}
    for key in ("D","O080","O070"):
        d=pd.read_csv(out/"baseline"/(key+"-B1.csv"))
        f=features(d)
        mask=(d.ref>0)
        if key=="O070":
            mask &= d.t<data.loc["O070-B1","rear_center_s"]
        peak[key]=float(f.m10[mask].max())
    np.testing.assert_allclose(list(peak.values()),[.07330383,.18325957,.46076692],atol=1.e-6)
    write(out/"done.json",dict(ok=True,raw_verified=len(index),cases=len(data),grid=len(b),positive=27,strict=4,
          interruptions=290,peaks=peak,threshold=max(peak["D"],peak["O080"])+RAD_S_PER_UNIT))


def analyze(root,out,stages):
    import verify_cobra_night as verify
    for s in stages:
        (out/s).symlink_to(stage(root,s))
        verify.batch(out,s,finished(root,"history")["threshold"])
    agg=out/"analysis"
    for key in ("cases","windows","breaks","samples","support","geometry","gaps","progress","near"):
        tables=[pd.read_csv(agg/s/(key+".csv")) for s in stages if (agg/s/(key+".csv")).is_file()]
        if tables:
            a.table(pd.concat(tables,ignore_index=True),agg/(key+".csv"))
    df=pd.read_csv(agg/"cases.csv").set_index("id",drop=False)
    assert df.index.is_unique
    assessments=[]
    for r in df.itertuples():
        ref=df.loc[r.control]
        p=c.paired(out,ref,r)
        d=pd.read_csv(out/r.stage/(r.id+".csv"))
        v=c.protect(r,p,ref,d)
        if r.method.endswith("-Z"):
            other=df.loc[r.id[:-2]]
            direct=c.paired(out,other,r)
            np.testing.assert_allclose(r.first_request_s,other.first_request_s,equal_nan=True)
            p["z_prefix"]=direct["prefix_steps"]
        v["timely"]=v["timely"] and c.before(r.send_s,r.rear_center_s)
        v["protection"]=v["protection"] and v["timely"] and r.full_dmin_mm>0
        v["false_request"]=r.medium in ("D","O080") and r.requests>0
        v["continuous_decision"]=bool(pd.notna(r.first_request_s) and d.request.iloc[round(r.first_request_s*20):].all())
        v["normal_pass"]=bool(r.medium in ("D","O080") and not r.requests and not v["added_near"]
                                  and r.all_exited and not r.route_lost and not r.zero_ticks)
        assessments.append({**p,**v})
    df=df.join(pd.DataFrame(assessments).set_index("id").drop(columns="control"))
    df["qualified"]=[bool(r.contact_ok and not r.route_lost and "D-"+r.method in df.index
                          and df.loc["D-"+r.method,"dry_ok"]==True) for r in df.itertuples()]
    df["pair_ok"]=[r.qualified and df.loc[r.control,"qualified"] for r in df.itertuples()]
    a.table(df.reset_index(drop=True),agg/"conditions.csv")
    return df


def check(root,out):
    df=analyze(root,out,["start"])
    archive=stage(root,"history")
    old=pd.read_csv(archive/"analysis/conditions.csv").set_index("id")
    rows=[]
    for k,r in df.iterrows():
        key=k.replace("-L","-G")
        h=old.loc[key]
        n=int(h.n)
        for tail in (".npy","_yaw.npy","_frames.npy"):
            x=np.load(archive/"analysis"/h.stage/(key+tail))
            y=np.load(out/"analysis/start"/(k+tail))
            np.testing.assert_array_equal(x,y[:len(x)],err_msg=k+tail)
        d=pd.read_csv(out/"start"/(k+".csv"))
        o=pd.read_csv(archive/h.stage/(key+".csv"))
        fields=[f for f in o if f not in ("inference_ms",)]
        np.testing.assert_allclose(o[fields],d[fields].iloc[:len(o)],equal_nan=True,atol=1.e-8)
        if k.startswith("O070-L"):
            assert r.n==round((h.send_s+30)/a.DT) and r.hold_breaks==h.hold_breaks
        else:
            assert r.n==n
        rows.append(dict(id=k,old=key,prefix_steps=n,match=True))
    a.table(rows,out/"regression.csv")
    write(out/"done.json",dict(ok=True,prefixes=rows))


def evaluate_main(root,out):
    names=read(root/"state.json")["stages"]
    df=analyze(root,out,[s for s in names if s in ("start","rules","stress") or s.startswith("play_")])
    w=pd.read_csv(out/"analysis/windows.csv")
    success=False
    if "O070-H+" in df.index:
        r=df.loc["O070-H+"]
        long=w[(w.id==r.id)&(w.window=="long")&w.strict_hold]
        success=bool(r.protection and r.continuous_decision and pd.isna(r.rear_support_s) and len(long)
            and r.reported and df.loc[["D-H+","O080-H+"],"normal_pass"].all())
    write(out/"done.json",dict(ok=True,count=len(df),gate=success))


if __name__=="__main__":
    root,s,out=sys.argv[1:]
    {"history":history,"check":check,"main":evaluate_main}[s](Path(root),Path(out))
