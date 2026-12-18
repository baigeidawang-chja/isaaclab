"""Write-once conditional arms. No access to held observations."""
import sys
from run_cobra_grid import ROOT, write, read, digest, SPAN, now
from cobra_flex.grid_plan import matrix, FULL, SPLIT, FAMILY, fixed


def plan(s,cases):
    p=ROOT/("plan_"+s+".json")
    assert not p.exists() and not (ROOT/"freeze.json").exists()
    assert len(set(r.key for r in cases))==len(cases)
    write(p,[r.row() for r in cases])
    print(s,len(cases),digest(p))


def register():
    target=ROOT/"extension.json"
    assert not target.exists()
    write(target,dict(created=now(),reason="S09 first full support near 7.07, B1-L first rear support 7.2205, HU requests both at 6.8. At most two dispatches after 7.10. Test bounded Q.",
         Q="first positive HU p>.5: cap navigation from next tick to .05 for remainder; no release clock; fixed-zero diagnostics only. If timely evidence and a qualified stop, stand-alone continuation is a separate counterfactual.",
         probes="coarse B116:3:146 and same-prefix Q137:3:170; refine discrete frontier and fill gaps. Include first information 130,143. Diagnostics only.",
         V="all split methods A and V including D, plus B1/HU and Task. A, V, H never share branches. F effects versus dry must repeat, with qualification.",
         margin_start="2026-12-18T19:06:15+08:00",margin_limit_s=5400,
         margin="Only old A per round. Eligible single-transition suffixes: measured all-zero tails after 0,1,... more R. Prefer greatest tested two-sided +/-1 or +/-2 safe neighborhood then least overrun; discrepant pending actions need common evidence from each state, never label missing. Inherit all masks. Original M3 architecture and fit_one schedule, final only seeds42,43,44. If no changed input omit identical fit.",
         margin_test="New first-send W32x3, outside R2 registered A,V,G,H, P01/P06/R2. Plus nominal, P01-W21x5 and P06-W35x3. Reuse historical exact checks; compare M3 original, C50,T53,Odo75. No release to old task.",
         coordination="No exclusive successes in mirror first pass. Repeat A-family with V shift to test apparent AF improvements. A1 is same mean on equal input. If A4 superior with equivalent progress add matched mean replay."))
    extra=matrix("A",FULL,["Q"])+matrix("A",["L"],[f"Q{k}" for k in range(137,171,3)])
    extra+=matrix("A",["L"],["B130"])
    extra+=matrix("A",["S09","S05","D","P"],["B137","B143"])
    plan("scout",fixed()["coarse"]+extra)
    plan("vbase",matrix("V",FULL+SPLIT,["B1","HU","Task"])+matrix("V",["D",*SPLIT],FAMILY))


def refine():
    # Register before looking at the fine grid. R forks release the same Q prefix.
    known=set(range(116,147,3))|{130}
    brakes=[f"B{k}" for k in range(116,147) if k not in known]
    slow=[f"Q{k}" for k in range(137,153) if (k-137)%3]
    write(ROOT/"refinement.json",dict(created=now(),reason="Nonmonotone hold events; complete B116..146 and Q137..152. S09 vs L first recovery-aware action ticks 143 and 146. Diagnostic release including one tick before/after. No navigation grant in reverse.",
         rule="Rk=Q through send k-1 then continuous B1. Qk=Q through k-1 then zero. Include opposing S09 and L suffixes. Dry B1 no Q trigger. No use of clocks for learned actions.",
         active="Only fully observed post-recovery behavior and strict front stop plus contact may motivate a candidate. Distinguish missing complete B1/dry qualification. Never report a probe as closed-loop achievement."))
    plan("fine",matrix("A",["L"],brakes+slow)+matrix("A",["S09"],["B142","B144"])
         +matrix("A",["S09"],[f"Q{k}" for k in range(145,152)]))
    plan("release",matrix("A",["S09","L"],[f"R{k}" for k in range(145,152)]))


def combine():
    from run_cobra_grid import registry
    plan("rules",[c for g in ["A","V"] for c in matrix(g,FULL[1:],["AF","A1"])])
    plan("combined",sum((registry(s) for s in ("fine","release","rules")),[]))


def uniform():
    from run_cobra_grid import path
    from margin_cobra_grid import original_seeds
    from score_cobra_grid import a
    import pandas as pd
    rows=matrix("A",["D",*SPLIT],["UF","US","U4"])
    source=path("main")
    values={}
    for r in rows:
        partner=r.key[:-2]+"A"+r.method[-1]
        p=source/(partner+".csv")
        assert digest(p)==read(source/"hashes.json")[p.name]
        d=pd.read_csv(p,float_precision="round_trip")
        assert len(d)==600
        values[r.key]=dict(key=partner,sha=digest(p),target=(a.vec(d,"ratio").mean(1)*d.nav.values).tolist())
    dest=ROOT/"matched.json"
    assert not dest.exists()
    write(dest,dict(created=now(),values=values,method="A-only diagnostic replay of prequantization mean on same road. Clip by own B1. After 600 ticks use B1. Not autonomous.",
        seeds="Add missing original M3 43,44 as matched baselines, no tuning. Reuse 8 verified old G.",
        extra=[j.row() for j in original_seeds()]))
    plan("uniform",rows)


def repair():
    from run_cobra_grid import path
    d=path("vbase")
    assert not (ROOT/"correction.json").exists()
    write(ROOT/"correction.json",dict(created=now(),excluded="V-S09-HU",batch=d.name,
        reason="Observed clear of 40-frame history at k624 after passage endpoint during active protection tail. Max p error 1.685e-6; confirmed by exact reconstruction of zero history, no action mismatch. Reject original and restart only this V slot from birth, preserve all physics and thresholds.",
        source=digest(d/"V-S09-HU.csv"),gate="Same initial state, pre-clear raw trajectory and sent command. Do not splice."))
    plan("repair",matrix("V",["S09"],["HU"]))


def freeze():
    from run_cobra_grid import USD, ROBUST, M3, SCRIPTS, MODULE, registry
    from analyze_cobra_grid import result
    from evidence_cobra_grid import bundle
    from score_cobra_grid import table
    assert not read(ROOT/"state.json")["active"]
    sources=["main","bridge","scout","combined","vbase","uniform","repair"]
    for name in sources:
        assert read(result("score_"+name)/"done.json")["mismatch"]==0
    for s in ["shadowA","shadowV","tests","margin_check","margin_compare","fork_test"]:
        result(s)
    dev=bundle(sources)
    assert not dev.group.str.startswith("H").any()
    comparisons=[]
    for key,d in dev[dev.method.isin(["B1","HU","Task","A1","AF","AS","A4"])&
                     ~dev.id.str.startswith("old-")].groupby(["group","method"]):
        roads=d.set_index("road")
        line=dict(group=key[0],method=key[1],tested=len(d),own_C=int(d.contact.sum()),
                  completed=int(d.passage.sum()),dispatch_mismatches=int(d.mismatch_dispatch.sum()))
        for road in ("SL","SR"):
            if road in roads.index:
                line[road+"_max_y_mm"]=1000*roads.loc[road,"peak_y"]
                line[road+"_max_yaw_mrad"]=1000*roads.loc[road,"peak_heading"]
        if "L" in roads.index:
            line["both_windows_and_C"]=bool(roads.short_C.eq(True)["L"] and roads.long_C.eq(True)["L"])
        comparisons.append(line)
    assert not (ROOT/"selection.csv").exists()
    table(comparisons,ROOT/"selection.csv")
    gates={}
    for prefix in ["B","Q"]:
        mask=(dev.road=="L")&dev.method.str.fullmatch(prefix+r"\d{3}")
        arms=dev[mask].set_index("send")
        gates[prefix]={k:sorted(arms.index[arms[k].eq(True)].astype(int).tolist()) for k in ["short","long","short_C","long_C"]}
        assert not (arms.short_C.eq(True)&arms.long_C.eq(True)).any()
    methods=["B1","HU","Task","AF","A1"]
    cases=matrix("H7",["S07"],methods)+matrix("H",FULL+SPLIT,methods)
    cases+=matrix("H",["D",*SPLIT],["AS","A4"])
    cases+=matrix("HD",["D",*SPLIT],methods+["AS","A4"])
    plan("held",cases)
    paths=[USD,ROBUST,M3,*SCRIPTS.glob("*cobra*.py"),*MODULE.glob("*.py"),*MODULE.glob("*.json"),
           *result("fit_probe").glob("*.pt"),*result("margin_fit").rglob("*.pt"),ROOT/"matched.json",
           *ROOT.glob("plan*.json"),ROOT/"preregistration.json",ROOT/"extension.json",ROOT/"refinement.json",
           ROOT/"correction.json",ROOT/"selection.csv",result("fit_probe")/"training_plan.json"]
    write(ROOT/"freeze.json",dict(created=now(),gates=gates,plans={"held":[r.row() for r in registry("held")]},
         hashes={str(p):digest(p) for p in paths},
         extension="HD adds matched dry control only. H7 matches A-D. Keep mirror A1 AF AS A4 and B1 HU Task; no threshold or model selection on H.",
         selection="No qualified joint control label or consistent two-sided four-wheel benefit. Diagnostic history42, no dispatch, all ablations. HU and B1 frozen. AF and A1 also on full. No new grants for ineligible trajectories."))


if __name__=="__main__":
    if sys.argv[1]=="register":
        register()
    elif sys.argv[1]=="refine":
        refine()
    elif sys.argv[1]=="combine":
        combine()
    elif sys.argv[1]=="uniform":
        uniform()
    elif sys.argv[1]=="repair":
        repair()
    elif sys.argv[1]=="freeze":
        freeze()
    else:
        raise ValueError(sys.argv[1])
