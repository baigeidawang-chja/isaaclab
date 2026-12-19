"""Choose sparse development branches from a completed, untouched challenge."""
from collections import defaultdict
from math import ceil
import sys
import numpy as np
import pandas as pd

from design_cobra_probe import trial, groups, plan, GO, STOP, PROBE
from run_cobra_probe_study import ROOT, path, write, digest, read, stages, DEV, GROUPS, Drive
from evidence_cobra_probe import log, find, routes, twins, first


def force(stage,r,j,action,wait=0,single=False,tag=""):
    assert r.group in DEV and r.replace_k==-1 and not r.task
    name=("X" if single else "F")+tag+("G","P","Z")[action]+str(j+wait+1)
    return Drive(**dict(r.row(),method=name,parent=stage+"/"+r.key,
                        replace_k=int(j+1),alternative=action,wait=int(wait),duration=1 if single else 1500))


def sample(stage,group,initial):
    # j is proposal time. Until the first non-PROBE, the probe and policy
    # prefixes can be the same; check again against the actual rerun.
    a=twins(stage,group,initial)
    p=twins(stage,group,"Probe")
    arms=[]
    if p["hu"] is None or p["hu_l"] is None:
        return [],p,a
    for road,side in [("L","long"),("S09","short")]:
        _,teacher=find(stage,f"{group}-{road}-Probe")
        _,pure=find(stage,f"{group}-{road}-{initial}")
        i=p["hu_l" if road=="L" else "hu"]
        split=p["feedback"]
        deadline=ceil(p["actual_rear"]*20) if p["actual_rear"] else i+34
        q=max(i,split if split is not None else deadline-6)
        wrong=a["first_"+side+"_exit"]
        j=q if wrong is None or wrong>deadline else max(i,wrong)
        commands=set()
        def submit(h,move):
            if h>=i and (h,move) not in commands:
                commands.add((h,move))
                # Pure's first exit has not changed any sent action at its
                # proposal boundary. Later alternatives use the measured
                # continued-probe parent, never the diverged Pure suffix.
                if wrong is not None and h>=wrong and wrong==j and h<=j+2:
                    arms.append(force(stage,pure,j,move,h-j))
                else:
                    arms.append(force(stage,teacher,h,move))
        move=STOP if road=="L" else GO
        for tick in (j,j+1,j+2):
            submit(tick,move)
        submit(q,move)
        if road=="L":
            for tick in (q+1,q+2,q+3,q+4,deadline):
                submit(tick,STOP)
            submit(q,GO)
        else:
            submit(q+1,GO)
        if wrong is not None and j==wrong:
            arms.append(force(stage,pure,j,PROBE if j<q else move,single=True))
    return arms,p,a


def chunks(name,rows,size=96):
    assert len({r.key for r in rows})==len(rows)
    names=[]
    for index in range(0,len(rows),size):
        name_i=name+chr(97+index//size)
        names.append(name_i)
        plan(name_i,rows[index:index+size])
    return names


def generate(stage,initial,suffix):
    vehicles=routes(stage)
    todo=[]
    notes=[]
    for g in dict.fromkeys(r.group for r in vehicles if r.mode=="Probe"):
        arms,p,a=sample(stage,g,initial)
        notes.extend([p,a])
        todo.append((g,p,arms))
        print(g,p["hu"],p["feedback"],p["wait"],p["actual_rear"],a["first_long_exit"],len(arms))
    # Prioritize extreme waits, then increasing distance from the median.
    sizes=defaultdict(int)
    for g,p,_ in todo:
        sizes[p["bin"]]+=1
    todo.sort(key=lambda item:(sizes[item[1]["bin"]],-abs((item[1]["wait"] or 10)-10)))
    result=ROOT/("evidence_"+suffix+".csv")
    if not result.exists():
        pd.DataFrame(notes).to_csv(result,index=False,na_rep="NA")
    return chunks("fork"+suffix,[r for g,p,arms in todo for r in arms])


if __name__=="__main__":
    generate(*sys.argv[1:])
