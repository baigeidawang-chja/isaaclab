"""Offline management of development, selection and one-shot comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
from run_cobra_span import read, write, stage, finished, digest, base
from cobra_flex.span_plan import A,V,H,DEV,ARCH,Job,OLD
from analyze_cobra_retreat import csv


def prior(root):
    return Path(finished(root,"history")["prior"])


def actual(root,b):
    return read(stage(root,"score_"+b)/"rows.json")


def grade(root,b,out):
    from verify_cobra_span import inspect
    rows=inspect(root,b,out)
    write(out/"rows.json",rows)
    return dict(n=len(rows),MC=sum(r["MC"] for r in rows),excluded=sum(r["excluded"] for r in rows))


def old_rows(root):
    old=prior(root)
    rows=[]
    for k in ("labels","results","covers"):
        for r in read(stage(old,k)/"rows.json"):
            e=r["entry"]
            if e not in DEV:
                continue
            role=r["role"]
            if k=="labels" and not (role.startswith(("N","I14","I28")) and 38<=r["R"]<=56):
                continue
            p=Path(r["path"])
            job=read(p/"registered.json")[r["slot"]]
            f=job["forced"]
            s,d=(21,5) if job["override"] else (f.find("1")+1,f.count("1"))
            assert [s,d] in A
            r.update(kind="legacy" if not r["learned"] else "L_old",s=s,d=d,
                     MC=bool(r["motion"] and r["contact"] and not r["hazard"]),
                     excluded=not r["safe"] or r["hazard"] or not r["permission"])
            rows.append(r)
    return rows


def plan(root,b):
    if b=="anchors":
        batch=[Job(e,"C",s,d,n) for e in DEV for s,d in A[2:] for n in (43,46,48)
               if not (e=="P01" and s in (15,29) and n==43)]
        r=actual(root,"first")
        if sum(t["MC"] for t in r if t["s"]==0 and t["R"]>=47)<2 or not any(
                t["MC"] and t["R"]+1 not in t["gap_ticks"] for t in r if not t["s"]):
            batch.extend(Job(e,"C",n=n) for e in DEV for n in [49,50])
        batch.extend(Job(e,"C",21,5,n) for e in DEV for n in [49,50])
        return batch
    from design_cobra_span import matrix
    return matrix(root,b)


def execute(root,s,out):
    if s.startswith("score_"):
        return grade(root,s[6:],out)
    if s.startswith("plan_"):
        b=s[5:]
        jobs=plan(root,b)
        assert len({j.key for j in jobs})==len(jobs)
        return dict(n=len(jobs),batches={b:[j.row() for j in jobs]})
    from design_cobra_span import manage
    return manage(root,s,out)
