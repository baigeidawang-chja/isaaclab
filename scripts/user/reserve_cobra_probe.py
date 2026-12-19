"""Recipes and independent anchors for the two reserved development cohorts."""
import sys
import pandas as pd

from round_cobra_probe import ROOT, configure, fit, model, plan, read, read_stages, runset, spec
from rank_cobra_probe import timer_rank

VERSIONS = {"M1":"history", "M2":"history", "Recent":"recent"}
ABLATIONS = {"OnlyCmd":"commands", "Sensors":"sensors", "Single":"single"}


def late_corrections(stage,group,method):
    """Look beyond the FIRST GO on a prefix which is not all-PROBE.

    Keep the divergent history up to the proposal. An old STOP can never
    become a valid later first-stop target, even if the later suffix works.
    """
    from fork_cobra_probe import force, find, log, twins, STOP, GO, PROBE
    pair=twins(stage,group,method)
    if pair["hu"] is None or pair["hu_l"]!=pair["hu"]:
        return []
    k0=pair["hu"]
    targets=[]
    for road,choice in [("S09",GO),("L",STOP)]:
        _,r=find(stage,group+"-"+road+"-"+method)
        d=log(stage,r.key,210)
        stops=d.index[d.request==1].tolist()
        stop=stops[0] if stops else 200
        # Only measured arrival on this prefix can anchor a terminal action.
        tick=pair["feedback"]
        if tick is None or tick>stop:
            if stop>=190 or stop<=k0:
                continue
            # Common history was cut short: continue probing to observe
            # what follows, plus a one-tick correction handed back to the net.
            if not (d.chosen.iloc[k0:stop]==GO).any():
                continue
            targets.append(force(stage,r,stop,PROBE,tag="Trace"))
            targets.append(force(stage,r,stop,PROBE,single=True,tag="Trace"))
            continue
        if not (d.chosen.iloc[k0:tick]==GO).any():
            continue
        for wait in range(4):
            targets.append(force(stage,r,tick,choice,wait,tag="Trace"))
        if d.chosen.iat[tick]!=choice:
            targets.append(force(stage,r,tick,choice,single=True,tag="Trace"))
    return targets


def extend(n,rows):
    from bridge_cobra_probe import samples
    from fork_cobra_probe import STOP
    root=f"challenge{n}"
    entrant=read(ROOT/f"entry{n}.json")["entrant"]
    baseline=read_stages(root)
    issues=baseline.loc[(baseline.method==entrant)&(~baseline.own)&baseline.road.isin(["S09","L"])]
    candidates=[]
    for g in issues.group.unique():
        candidates.append(late_corrections(root,g,entrant))
    # Carry forward observed late errors on genuinely different histories.
    if n==4:
        for s,g in [("fix3test","R3m85"),("fix3test","R3m105"),("fix3prev","R2m125"),
                    ("fix3prev","R3m85d"),("fix3test","Ap")]:
            candidates.append(late_corrections(s,g,"Tail2"))
    else:
        prev=read_stages("test4a")
        for g in prev.loc[(prev.method==entrant)&(~prev.own)&prev.road.isin(["S09","L"]),"group"].unique():
            candidates.append(late_corrections("test4a",g,entrant))
    probe=pd.read_csv(ROOT/f"evidence_{n}.csv").query("method=='Probe'")
    probe=probe.loc[probe.feedback.notna() & probe.hu.eq(probe.hu_l)]
    probe=probe.sort_values(["wait","group"],ascending=[False,True])
    bridge=[]
    for lead in (1,3,6):
        for p in probe.itertuples():
            if p.group not in issues.group.values or p.wait<2*lead+2:
                continue
            bridge.append((root,p.group,entrant,int(p.hu),int(p.feedback),(lead,)))
    def append(items):
        if len(rows)+len(items)<=192 and not {r.key for r in items}.intersection(r.key for r in rows):
            rows.extend(items)
    for trial in candidates:
        append(trial)
    for args in bridge:
        if len(rows)+8>192:
            break
        append(samples(*args))
    print("measured-prefix forks",sum("Trace" in r.method for r in rows),"bridges",
          sum(r.common_go>0 for r in rows),"slots",len(rows))
    # Pack shorter stop/exit branches together; individual scoring horizons
    # are unchanged. Avoid writing 75 s of inactive slots in both batches.
    return sorted(rows,key=lambda r: (r.alternative!=STOP and r.road=="L" or
                                      r.duration==1 or r.alternative==1,r.group,r.road))


def recipes(n,extra=()):
    assert n in (4,5)
    prev=read(ROOT/("data3repair.json" if n==4 else "data4.json"))
    add=read(ROOT/f"roll{n}.json")["physics"]
    sources=prev["sources"]+(["pilotPlus"] if n==4 else [])+add+list(extra)
    assert len(sources)==len(set(sources))
    configure(f"data{n}",dict(prev,sources=sources,signals=prev["signals"]+[str(n),f"C{n}"],
                              seen=prev["seen"]+[f"R{n}"],paired_short=True,matched_switches=True))
    main={}
    stability={}
    for name,kind in VERSIONS.items():
        for seed in ((42,43,44) if n==5 else (42,)):
            cfg=dict(spec(kind,seed,() if name=="M1" else (0,1),steps=450),tail=6)
            if n==5 and kind=="recent":
                cfg["hidden_dropout"]=.15
            if seed==42:
                main[name]=cfg
            else:
                stability[name+str(seed)]=cfg
    fit(f"fit{n}",f"data{n}",main)
    if n==5:
        fit("fit5seeds","data5",stability)
        fit("fit5ablation","data5",{name:dict(spec(kind,steps=450),tail=6)
                                    for name,kind in ABLATIONS.items()})


def trace4():
    from bridge_cobra_probe import samples
    from round_cobra_probe import trial
    entry=read(ROOT/"entry4.json")["entrant"]
    assert entry=="Tail2"
    goals=["R4m140","R4m20","R4p120","R4p140","R4m70"]
    arms=[]
    for g in goals:
        arms.extend(late_corrections("challenge4",g,entry))
    # Both delayed and nominal variants belong to the same development group.
    for s,g in [("fix3test","R3m85"),("fix3test","R3m105"),("fix3prev","R2m125"),
                ("fix3prev","R3m85d")]:
        arms.extend(late_corrections(s,g,entry))
    # Longest waiting condition. Check each new shared motion against
    # its own measured arrival, never the 33-tick timing of continuous P.
    arms.extend(samples("challenge4","R4m140",entry,128,161,(1,4,8)))
    plan("trace4",arms)


def anchors():
    fixed=int(timer_rank(read_stages("clockdev")).iloc[0].N)
    # test5a and regress5b carry A0 for the three new candidates.
    candidates={"F0":{},"Rule":dict(mode="Rule"),
                "Fixed":dict(mode="Rule",fixed=fixed)}
    controls={"Probe":dict(mode="Probe"),"Direct":dict(mode="HU")}
    plan("finalA",runset(["A","Am","Ap","Ad"],candidates|controls))


def lock():
    from seal_cobra_probe import candidates
    candidates({k:("fit5",k) for k in VERSIONS},{k:("fit5ablation",k) for k in ABLATIONS},
               ["test5a","regress5b","finalA"])


if __name__=="__main__":
    if sys.argv[1]=="fit":
        recipes(int(sys.argv[2]),sys.argv[3:])
    else:
        {"anchors":anchors,"lock":lock,"trace4":trace4}[sys.argv[1]]()
