"""Strict terminal scores from independent V1 physical traces. Never label Y suffixes as B1."""
import csv
import json
from itertools import groupby
import numpy as np

from common import *
from analyze_cobra_4hfast import load_slot, index, AXIS, longest
from review_cobra_4hfast_r1 import assess, surface
from export_cobra_4hfast import write_table
from cobra_flex.patrol import navigation
from cobra_flex.flow4h_r1.signals import points, outcome


def batches():
    for p in sorted((ROOT/"batches").iterdir()):
        if (p/"exit.json").exists() and read(p/"exit.json")["ok"]:
            yield p


def slots(group=None, method=None):
    for p in batches():
        for i,c in enumerate(read(p/"launch.json")["cases"]):
            if (not group or c["split"] in group) and (not method or c["method"] in method):
                yield p,i,c


def first(pred):
    return next((i for i,x in enumerate(pred) if x),None)


def score(c,o,d):
    n=len(o)
    x=d["raw"]
    t=np.arange(n)
    ref=np.where(t<60,0.,np.where(t<c["switch"],.10,c["speed"]))
    np.testing.assert_allclose(ref,[v["original"] for v in o],atol=1e-8)
    integral=np.r_[0.,np.cumsum(ref[:-1])]*.05
    np.testing.assert_allclose(integral,[v["integral"] for v in o],atol=1.e-8)
    pos=np.array([v["p"][0] for v in o])
    raw,nav=navigation(ref,integral-pos+pos[0])
    np.testing.assert_allclose(nav,[v["b1"] for v in o],atol=1e-6)
    np.testing.assert_allclose(raw,[v["nav_raw"] for v in o],atol=1e-6)
    assert len(x)==n*100 and np.isfinite(points(o,d)).all()
    report=assess(c,o,d)
    a=report["summary"]
    end=x[99::100]
    speed=(end[:,:3].astype(float)@AXIS-pos)/.05
    crossed=(x[:,3:7]>=2.30).all(1)
    ix=index(crossed)
    clean=ix is not None and bool(crossed[ix:].all())
    tail=bool(n>=20 and crossed[-2000:].all() and abs(x[-2000:,1]).max()<=.05
              and abs(x[-2000:,10]).max()<=np.deg2rad(5) and np.all(abs(speed[-20:]-c["speed"])<=.01))
    natural=bool(clean and tail and a["tracking"] and a["corridor"] and not report["stops"])
    long=c["scene"]=="S4"
    rear=float((.30-x[:,5:7].astype(float).max())*1000) if long else a["rear_mm"]
    front=float((.30-float(x[-1,3:5].max()))*1000) if long else a["clearance_mm"]
    region=[j for j,v in enumerate(surface(c["scene"])) if v[-1]=="O070"]
    loaded=bool((d["tiles"][:,2:,region]>.01).any()) if region else None
    guarded=bool(a["handled"] and a["done"]=="replan" and a["corridor"]
                 and (not long or (rear>0 and not loaded)))
    # R1's legacy summary assumes a .20 m/s terminal plateau. Its contact
    # and authorisation tests apply to both schedules, not its hard-coded tail.
    report["legacy_summary"]=report.pop("summary")
    seg=report["parts"][0]
    intercept=first(q.get("active") for q in o)
    opportunity=first(q.get("chance") for q in o)
    chosen=first(q.get("chosen") for q in o)
    adapt=first(q.get("adapted") is not None for q in o)
    stop=first(q.get("proposed")==0 for q in o)
    if stop is not None:
        assert stop+1==a["first_stop"] and not (d["wire"][stop+1:]>0).any()
    adapted=[q["k"] for q in o if q.get("adapted") is not None]
    assert len(adapted)<=4
    for k in adapted:
        assert chosen<=k<chosen+4 and o[k]["proposed"]>0 and .05<=o[k]["adapted"]<=1
        if k+1<n:
            assert o[k+1]["src"]==c["method"] and o[k+1]["issued"]==k
    s_front=index(x[:,3:5].max(1)>=.30)
    s_rear=index(x[:,5:7].max(1)>=.30)
    tick=0 if s_front is None else s_front//100
    near=float(np.mean(speed[tick-5:tick])) if tick>=5 else None
    cruise=bool(tick>=5+c["switch"] and np.all(abs(speed[tick-5:tick]-c["speed"])<=.01))
    st=report["stops"][0] if report["stops"] else {}
    valid=not a["invalid"] and a["corridor"]
    met=guarded if c["scene"]=="S4" else natural
    row=dict(**c,n=n,reason=a["done"],time=n*.05,passage=natural,protected=guarded,behavior=met,
        contact=a["C"],screen=valid,qualified=bool(met and valid and a["C"]),
        severe=a["invalid"],gap=a["gap_ms"],all_off_ms=a["all_off_ms"],corridor=a["corridor"],
        switch_k=c["switch"],front_s=None if s_front is None else (s_front+1)*.0005,
        rear_s=None if s_rear is None else (s_rear+1)*.0005,pre_speed=near,cruise=cruise,
        hu=intercept,chance=opportunity,chosen=chosen,adapt=adapt,stop=stop,zero=a["first_stop"],
        crossed=a["cross"],tail_ok=tail,rear_mm=rear,front_mm=front,
        tracking=a["tracking"],yaw_s=seg["heading_longest_s"],speed_s=seg["speed_longest_s"],
        lateral_s=seg["lateral_longest_s"],union_s=seg["any_longest_s"],insufficient_s=a["deficit_s"],
        stop_confirm=st.get("first",{}).get("confirmed"),first_reverse=st.get("first_reverse"),
        exit=st.get("exit_s"),reentry=st.get("reentry_s"),rear_load=loaded,
        rear_lost=bool(long and (loaded or rear<=0)),clear=st.get("exit_clear"),
        mark=bool(report["marks"]),reverse_packets=st.get("m3_packets"),extra_packets=st.get("extra_packets"),
        end_s=a["s_end"],clipped_ticks=int((np.abs(raw-nav)>1e-8).sum()))
    return row,report


def analyze(tag):
    for p in batches():
        if tag not in ("all",p.name):
            continue
        dest=ROOT/"reviews"/(p.name+".json")
        if not dest.exists():
            launch=read(p/"launch.json")
            runtime=read(p/"runtime.json")
            assert launch["models"]==read(REG)["models"] and launch["registration"]==sha(REG)
            assert runtime["full_config_equal"] and runtime["source_USD_equal"] and not runtime["iq_valid"]
            assert runtime["clock"]==dict(physics=.0005,servo=.001,policy=.05,settle=1.)
            for f,h in read(p/"exit.json")["hashes"].items():
                assert sha(p/f)==h
            done=read(p/"done.json")
            details={}
            for i,c in enumerate(launch["cases"]):
                o,d=load_slot(p,i)
                assert done[c["name"]]==dict(k=len(o)-1,reason=o[-1]["done"])
                row,report=score(c,o,d)
                details[c["name"]]=dict(score=dict(batch=p.name,slot=i,**row),trace=report)
            store(dest,details)
        summary=[v["score"] for v in read(dest).values()]
        print(tag,p.name,len(summary),"passed",sum(a["passage"] for a in summary),
             "protected",sum(a["protected"] for a in summary),"C",sum(a["contact"] for a in summary),
             "severe",sum(a["severe"] for a in summary))
        for a in summary:
            if a["scene"] in ("S3","SR") and a["stop"] is not None:
                print(a["name"],"STOP",a["stop"],"chance",a["chance"],"gap4",a["all_off_ms"])


def scores():
    return {key:item["score"] for p in sorted((ROOT/"reviews").glob("*.json"))
            for key,item in read(p).items()}


def get(a):
    return load_slot(ROOT/"batches"/a["batch"],a["slot"])
