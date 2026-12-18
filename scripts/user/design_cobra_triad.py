"""Declarative, immutable batch plans. No model receives a route or a tick."""
import sys

from run_cobra_triad import ROOT, OFFSETS, SPEC, read, path, digest, write
from cobra_flex.triad import Trial

ROADS=["D","S05","S09","L","P"]


def trial(g,road,name,mode="Policy",model=None,cap=.05,task=False,**kw):
    info={}
    if model:
        stage,weight=model.split("/")
        p=path(stage)
        entry=next(x for x in read(p/"done.json")["models"] if x["name"]==weight.removesuffix("_init"))
        fn=p/(weight+".pt")
        h=entry["initial" if weight.endswith("_init") else "sha"]
        assert digest(fn)==h and cap==entry["cap"]
        info=dict(model=str(fn),sha=h,variant=entry["kind"])
    return Trial(g,road,name,mode,OFFSETS[g],SPEC["timing_extra_s"].get(g,0.),cap,task=task,**kw,**info)


def plan(stage,rows):
    file=ROOT/f"plan_{stage}.json"
    assert not file.exists() and not (ROOT/"freeze.json").exists()
    assert len(rows)==len(set(r.key for r in rows))
    write(file,[r.row() for r in rows])
    print(file,len(rows))


def config(stage,**settings):
    dest=ROOT/(stage+".json")
    assert not dest.exists() and not (ROOT/"candidates.json").exists()
    write(dest,settings)


def fit(stage,sources,models=(("history",42),),cap=.05,updates=400):
    config(stage,sources=sources,models=models,cap=cap,updates=updates)


def first():
    model="fit0/history42"
    rows=[trial("A",r,"F0",model=model) for r in ROADS]
    rows+=[trial("A",r,"Initial",model=model+"_init") for r in ("S09","L")]
    rows+=[trial("A",r,"F0Task",model=model,task=True) for r in ROADS]
    rows+=[trial("A",r,f"Probe{q}","Probe",cap=q/100) for q in (4,3) for r in ("S09","L")]
    rows+=[trial(g,r,method,mode,model=weight) for g in ("Am","Ap") for r in ROADS
           for method,mode,weight in (("B1","B1",None),("F0","Policy",model),("Probe5","Probe",None))]
    plan("first",rows)


def branches(g,road,q,ks,action):
    return [trial(g,road,f"{'R' if action==0 else 'Z'}{q}_{k}","Probe",cap=q/100,
                  replace_k=k,alternative=action,duration=1500) for k in ks]


def forks():
    # First observed differences from the two real slow probes: j=146/149;
    # exclusive high support at 7.3005/7.458. Include the early numerical changes.
    rows=[]
    for q,edge,stop in [(4,147,155),(3,150,162)]:
        rows+=branches("A","S09",q,range(edge,edge+4),0)
        rows+=branches("A","L",q,range(edge-1,stop+1),2)
        rows+=branches("A","S09",q,[edge+1],2)+branches("A","L",q,[edge+1],0)
        rows+=[trial("A",r,f"Probe{q}","Probe",cap=q/100) for r in ["D","S05"]]
    # The observed onset on the two new approaches differs by four polls.
    for g,start in [("Am",148),("Ap",144)]:
        rows+=branches(g,"L",5,range(start-1,start+5),2)
        rows+=branches(g,"S09",5,range(start,start+4),0)
        rows+=branches(g,"S09",5,[start],2)+branches(g,"L",5,[start],0)
    plan("forks",rows)


def errors():
    rows=[]
    for g,road,k in [("Am","S09",146),("Ap","S09",148),("Ap","L",147),("Am","S05",136),("Ap","P",139)]:
        # Single decision intervention followed by autonomous voting. Keep the same parent to k-1.
        for j in range(k-1,k+2):
            for alternative in range(3):
                import csv
                with (path("first")/f"{g}-{road}-F0.csv").open() as f:
                    old=int(list(csv.DictReader(f))[j-1]["decision"])
                if old==alternative:
                    continue
                rows.append(trial(g,road,f"E{j}_{alternative}",model="fit0/history42",
                                  replace_k=j,alternative=alternative))
    rows+=branches("Am","S05",5,[133,135,136,137,138],0)
    rows+=branches("Ap","P",5,[137,139,143],0)
    # Matched baselines and slower probe histories, no model selection outside A.
    rows+=[trial(g,r,f"Probe{q}","Probe",cap=q/100) for g in ("Am","Ap") for q in (4,3)
           for r in ("S09","L","D","S05")]
    rows+=[trial("Ad",r,n,m,w) for r in ROADS for n,m,w in (
        ("F0","Policy","fit0/history42"),("B1","B1",None),("Probe5","Probe",None))]
    plan("errors",rows)


if __name__=="__main__":
    {"first":first,"forks":forks,"errors":errors}[sys.argv[1] if len(sys.argv)>1 else "first"]()
