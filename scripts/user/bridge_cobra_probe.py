"""Measured counterfactuals with a shared first motion. Development only."""
import sys
from dataclasses import replace
import pandas as pd
from design_cobra_probe import plan, ROOT, read, GROUPS
from fork_cobra_probe import find, force, log, PROBE, GO, STOP


def samples(stage,group,model,trigger,reference,leads=(1,2,4)):
    assert GROUPS[group]["split"] in ("A0","R1","R2","R3","R4","R5")
    todo=[]
    for road in ("S09","L"):
        key=group+"-"+road+"-"+model
        _,source=find(stage,key)
        f=log(stage,key,trigger+1)
        assert f.new.iat[trigger]
        for lead in leads:
            # This center is only a query, not a new response time. The
            # new response must be reconstructed on this bridge separately.
            q=max(trigger+lead+1,reference-lead)
            tag=f"Early{lead}_"
            def branch(j,m):
                a=force(stage,source,trigger,m,j-trigger,tag=tag)
                todo.append(replace(a,common_go=lead))
            branch(trigger+lead,PROBE)
            for j in range(q-1,q+2):
                branch(j,GO if road=="S09" else STOP)
    return todo


def challenge(n,picks):
    entry=read(ROOT/f"entry{n}.json")["entrant"]
    df=pd.read_csv(ROOT/f"evidence_{n}.csv")
    probe=df.loc[df.method=="Probe"].set_index("group")
    rows=[]
    for g in picks:
        g=f"R{n}"+g
        d=probe.loc[g]
        assert d.hu==d.hu_l and pd.notna(d.feedback)
        rows.extend(samples(f"challenge{n}",g,entry,int(d.hu),int(d.feedback)))
    plan("pulse"+str(n),rows)


def regression_second():
    from round_cobra_probe import groups,model,runset
    from evidence_cobra_probe import routes
    fits={n:model("fit2repair",n) for n in ("FixM1","FixM2","FixRecent")}
    rows=runset(groups("R1"),fits,["S09","L"])
    rows+=runset(["A","Ad","Am","Ap"],{"FixRecent":fits["FixRecent"]},["S09","L"])
    rows+=runset(groups("R2",True),{n:fits[n] for n in ("FixM1","FixM2")},["S09","L"])
    # R2m125's gap starts at 7.1205 s: use only motions that can change
    # the approach BEFORE that time. All choices are development probes.
    for lag,lead in ((1,1),(1,2),(2,1),(2,2),(3,1)):
        for road in ("L","S09"):
            _,p=find("challenge2","R2m125-"+road+"-Probe")
            j=137+lag
            for switch in [j+lead,148-lead,149-lead,150-lead]:
                alt=PROBE if switch==j+lead else STOP if road=="L" else GO
                b=force("challenge2",p,j,alt,switch-j,tag=f"Lag{lag}_{lead}_")
                rows.append(replace(b,common_go=lead))
    # Test the opposite outcome under the same actual common input for
    # four short-window-qualified brakes, not hypothetical L counterlabels.
    for group,lead,k in [("R2m65",2,146),("R2p125",4,141),("R2p5",1,146),("R2p5",4,143)]:
        suffix=f"FEarly{lead}_Z{k}"
        r=next(r for r in routes("pulse2") if r.group==group and r.method==suffix and r.road=="L")
        rows.append(replace(r,alternative=GO,method=suffix.replace("_Z","_G")))
    plan("fix2prev",rows)


def pulse_info(stage):
    """Recompute arrival times on the *actual* common-go parents."""
    from evidence_cobra_probe import twins, routes
    from run_cobra_probe_study import path
    from dataset_cobra_probe import action_prefix
    marks=[]
    audit=pd.read_csv(path("audit_"+stage)/"prefix.csv").set_index("id")
    for r in routes(stage):
        if r.alternative!=PROBE or not r.common_go or r.road!="L" or r.wait!=r.common_go:
            continue
        pair=twins(stage,r.group,r.method)
        if not all(audit.loc[pair["key_"+key],"admissible"] for key in ("S","L")):
            continue
        pair.update(begin=r.replace_k,lead=r.common_go)
        ds=[log(stage,pair["key_"+key],210) for key in ("S","L")]
        for j in range(r.replace_k+r.wait,min(200,len(ds[0]),len(ds[1]))):
            prefix=[action_prefix(d,j) for d in ds]
            if prefix[0]!=prefix[1]:
                break
            marks.append(dict(**pair,j=j,prefix_key=prefix[0]))
    return marks


if __name__=="__main__":
    challenge(int(sys.argv[1]),sys.argv[2:])
