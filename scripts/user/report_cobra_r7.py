"""Traceable R7 exports. Keeps each timing panel separate, including all failures."""
from collections import Counter
import csv
import numpy as np
from plan_cobra_r7 import *
from audit_cobra_r7 import audit,cars
from ppo_cobra_r7 import COMPONENTS

def table(name, rows):
    assert rows
    def encode(v):
        if v is None:
            return "NA"
        if isinstance(v,(list,dict)):
            return json.dumps(v,ensure_ascii=False)
        return v
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (PACK/(name+".csv")).open("x",newline="") as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        for r in rows:
            w.writerow({k:encode(r.get(k)) for k in keys})


def summary(rows,clock):
    a=metrics(rows,clock)
    m=[s for s in rows if cell(s)==clock]
    detail=[{k:v for k,v in a[u].items()} for u in sorted(a)]
    count={k:sum(r[k] for r in detail) for k in detail[0]}
    strict=sum(a[s["um"]]["joint"] and s["double_limit"] is not None for s in m if s["road"]=="S06")
    return dict(n=len(a),vehicles=len(m),**count,double_joint=strict,
                C=sum(s["C"] for s in m),pre=sum(s["contact_class"]=="pre" for s in m),
                post=sum(s["contact_class"]=="post" for s in m),
                bypass_C=sum(s["contact_class"]=="bypass" for s in m),
                missed=sum(s["hu"] is None and s["road"]=="L" for s in m),
                late=sum(s["late_hu"] for s in m),no_opportunity=sum(s["no_chance"] for s in m),
                post_loss_restart=sum(s["restart_after_loss"] for s in m))


def axle(tag,rows):
    keys=("moves","room","split_packets","front_fast","rear_fast","gap_sum","response_sum","n_double","nlimit")
    a={k:sum(s[k] for s in rows) for k in keys}
    a["max_gap"]=max(r["maximum_gap"] for r in rows)
    for k,n in (("room","moves"),("split_packets","moves"),("gap_sum","moves"),("response_sum","split_packets")):
        a[k+"_per_"+n]=a[k]/a[n] if a[n] else None
    return dict(tag=tag,**a)


def monitors(tags):
    out=[]
    for tag in tags:
        test=comparison(tag)
        n,c=test["nominal"],test["joint"]
        out.append(dict(tag=tag,eligible=test["eligible"],fail=test["reasons"],rank=test["rank"],
                        **{k:n[k]["trial"] for k in ("safe","stop","restart","D","S05","S06","S06_active","S07","joint")},
                        shared=n["shared_hold"]["net"],comm=c["joint"]["trial"]))
    return out


def training(tags):
    batches,steps,rewards,distribution=[],[],[],[]
    for tag in tags:
        info=result(tag,"done.json")
        cfg=result(tag,"launch.json")["cfg"]
        row={k:v for k,v in info.items() if k not in ("epochs","changes","parts")}
        row.update(tag=tag,epoch_count=len(info["epochs"]),kl=info["epochs"][-1]["kl"],
                   delta=float(np.linalg.norm(list(info["changes"].values()))),
                   source=cfg["model"],time=read(stage_path(tag)/"exit.json")["seconds"],
                   optimizer_sha=info["restore_sha"],path=str(stage_path(tag)/"policy.pt"))
        batches.append(row)
        for ep,epoch in enumerate(info["epochs"]):
            for i,step in enumerate(epoch["steps"]):
                steps.append(dict(tag=tag,epoch=ep+1,minibatch=i+1,kl_full=epoch["kl"],**step))
        groups={}
        with np.load(stage_path(tag)/"returns.npz") as archive:
            for s in result(tag,"credit.json"):
                slot=s["slot"]
                flags={k:s.get(k) for k in ("um","road","slot","effective","safe","behavior","redrive","lost",
                                           "first_loss_id","pair_id","hu","room","split_packets","ticks","C")}
                item=dict(tag=tag,clock=cell(s),**flags,**dict(zip(COMPONENTS,s["credited"])))
                old,new=archive["old"+str(slot)],archive["new"+str(slot)]
                item.update(own_original=old.sum(),own_new=new.sum(),new_stability=new[:,6:10].sum(),
                            pair_offer=new[:,-1].sum(),used=sum(s["credited"]))
                rewards.append(item)
                if s.get("pair_id") is not None:
                    groups.setdefault(s["pair_id"],[]).append(item)
        assert len(groups)==16
        for p,vehicles in groups.items():
            assert len(vehicles)==2 and {v["road"] for v in vehicles}=={"S06","L"}
            assert len({(v["um"],v["clock"],v["pair_offer"]) for v in vehicles})==1
            for v in vehicles:
                assert v["pair"]==(0 if tag[0]=="A" else v["pair_offer"])
        for k in [*COMPONENTS,"used"]:
            a=np.array([r[k] for r in rewards if r["tag"]==tag])
            distribution.append(dict(tag=tag,part=k,cars=len(a),total=a.sum(),mean=a.mean(),low=a.min(),
                                     median=np.median(a),high=a.max(),nonzero=int(np.count_nonzero(a))))
    table("ppo",batches)
    table("steps",steps)
    table("training_cars",rewards)
    table("reward_distribution",distribution)


def evaluation(panels):
    vehicles,positions,rates,deltas,eligible=[],[],[],[],[]
    for phase,names in panels.items():
        y=None
        for model,tags in names.items():
            rows=[]
            for tag in tags:
                for s in cars(tag):
                    item=dict(s)
                    ix=item.pop("record")
                    item.update(tag=tag,clock=cell(s),phase_set=phase,policy=model,file=ix["path"],sha=ix["sha"])
                    vehicles.append(item)
                    rows.append(s)
            if model=="Y":
                y=rows
            for clock in TIMES:
                if not any(cell(s)==clock for s in rows):
                    continue
                base=dict(phase_set=phase,model=model,clock=clock)
                rates.append(dict(**base,**summary(rows,clock)))
                for u,vals in metrics(rows,clock).items():
                    l=next(s for s in rows if s["um"]==u and cell(s)==clock and s["road"]=="L")
                    st=next(s for s in rows if s["um"]==u and cell(s)==clock and s["road"]=="S06")
                    positions.append(dict(**base,um=u,**vals,double_joint=vals["joint"] and st["double_limit"] is not None,
                                          margin_mm=l["margin_mm"],zero=l["zero"],confirm=l["confirm"],
                                          exit_type=l.get("first_exit_type"),out_ms=l.get("out_ms")))
                if model!="Y":
                    for field,d in paired(y,rows,clock).items():
                        deltas.append(dict(**base,metric=field,**d))
    table("vehicles",vehicles)
    table("positions",positions)
    table("rates",rates)
    table("paired_changes",deltas)
    table("nomination",monitors(list(panels["D"])[1:]))


def collect():
    torch=__import__("torch")
    torch.set_num_threads(1)
    state=read(STATE)
    assert not state["active"]
    tags=[]
    experiments=[]
    for name,r in state["results"].items():
        p=ROOT/name
        rec=read(p/"exit.json")
        assert digest(p/"exit.json")==r["receipt"]
        launch=read(p/"launch.json")
        cfg=launch["cfg"]
        experiments.append(dict(name=name,tag=cfg["tag"],kind=cfg["kind"],model=cfg["model"],hash=cfg["sha"],
                                count=len(cfg["cases"]),start=launch["start"],end=rec["end"],seconds=rec["seconds"],
                                exit_code=rec["exit"],ok=rec["ok"],cmd=launch["cmd"],path=str(p),sha=r["receipt"]))
        if r["ok"]:
            tags.append(cfg["tag"])
    PACK.mkdir(parents=True,exist_ok=True)
    table("launch_index",experiments)
    train=[t for t in tags if t[0] in "ABC"]
    tests=[t[1:] for t in tags if t[0]=="D"]
    training(train)
    groups={"D":{tag:["D"+tag] for tag in tests}}
    leader=read(ROOT/"nomination.json")["model"]
    if "V7" in tags:
        groups["V"]=dict(Y=["VY"],**{leader:["V7"]})
    if "H37" in tags:
        groups["H"]={model:["H"+k+s for k in "123"] for model,s in (("Y","Y"),(leader,"7"))}
    evaluation(groups)
    checks=[]
    axes=[]
    for tag in tags:
        base=None
        if tag.startswith("D") and tag!="DY":
            base="DY"
        elif tag.startswith(("H","V")) and tag.endswith("7"):
            base=tag[:-1]+"Y"
        checks.extend(audit(tag,base))
        axes.append(axle(tag,cars(tag)))
        print("replayed",tag,len(checks),flush=True)
    table("replay",checks)
    table("axes",axes)
    print("completed",len(tags),len(checks),sum(q["executed"] for q in checks))


if __name__=="__main__":
    collect()
