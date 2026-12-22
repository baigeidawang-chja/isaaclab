"""Post-freeze read-only diagnostics. No inference, threshold decision or simulation launch."""
from collections import Counter
import csv

from charts import details, finish, plt
from pairing import compare, groups
from scoring import *


def prefix_cases(c,out):
    rows=[]
    paths={}
    for m in ("B1","Y0","YP"):
        ref=c["test1_SR_N_"+m]
        ro,rd=get(ref)
        for clock in ("N","L","T"):
            a=c["test1_SR_"+clock+"_"+m]
            o,d=get(a)
            v=compare((ro,rd),(o,d))
            rows.append(dict(name=a["name"],source=ref["name"],same_observation_0_148=bool(
                np.array_equal(points(ro,rd)[:149],points(o,d)[:149])),
                same_raw_0_148=bool(np.array_equal(rd["raw"][:14900],d["raw"][:14900])),
                stop=a["stop"],end=a["reason"],passage=a["passage"],lateral_s=a["lateral_s"],
                **v))
            if m=="B1":
                paths[clock]=details(a)
    write_table(out/"common_history.csv",rows)
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True,layout="constrained")
    for clock,color,style in zip("NLT",["#ac4035","#128278","#5644a0"],["-","--",":"]):
        t,v,o,d=paths[clock]
        axes[0].step(t,[q["original"] for q in o],color=color,ls=style,where="post",lw=2,label=clock)
        axes[1].plot(t+.05,v,color=color,ls=style,lw=1.6)
        axes[2].plot(t+.05,1000*d["raw"][99::100,1],color=color,ls=style,lw=2)
    for ax in axes:
        ax.axvline(6.85,color="black",ls="--",alpha=.8)
        ax.axvspan(0,7.45,color="#c1cad6",alpha=.25)
    axes[0].legend(ncol=3,loc="upper left")
    axes[0].set_ylabel("Demand (m/s)")
    axes[1].set_ylabel("Progress (m/s)")
    axes[2].set_ylabel("Lateral offset (mm)")
    for z in (-50,50):
        axes[2].axhline(z,color="#444444",ls="--",lw=1)
    axes[2].set_xlabel("Time from start (s); dashed vertical: original Y STOP proposal on separate Y0 runs")
    axes[0].set_title("V1 | +7.35 mm, SR, B1 | shaded: identical history before k149 | N fails, L and T pass")
    finish(fig,out,"06_common_history")


def response(out,c):
    fig,axes=plt.subplots(3,1,figsize=(10,7.5),sharex=True,layout="constrained")
    for key,col in [("test1_SR_L","#007884"),("test1_S4_L","#c35622")]:
        a=c[key+"_B1"]
        t,v,o,d=details(a)
        axes[0].plot(t+.05,v,label=key,color=col)
        axes[1].plot(t+.05,d["raw"][99::100,:3].astype(float)@AXIS,color=col)
        axes[2].plot(t,d["rx"][:,7]-d["rx"][:,17],color=col)
        for ax in axes:
            ax.axvline(a["front_s"],color=col,ls=":",lw=1)
    axes[0].step(t,[v["original"] for v in o],where="post",color="k",ls="--",label="Plan")
    axes[0].set_ylim(-.13,.25)
    axes[0].legend(loc="upper left",ncol=3)
    axes[0].set_title("V1 | B1 +7.35 mm | dotted: front at 0.30 m | asynchronous, not wheel slip truth")
    axes[0].set_ylabel("Progress (m/s)")
    axes[1].set_ylabel("Uphill position (m)")
    axes[2].set_ylabel("Received FR - RR (rad/s)")
    axes[2].set_xlabel("Time from start (s) | 50 ms control intervals")
    finish(fig,out,"01_right_response")


def additional(out,c):
    pairs=[]
    for key,g in groups(c).items():
        if "YL" in g:
            a=g["YL"]
            other=g["Y0" if a["adapt"] is None else "YP"]
            delta=compare(get(other),get(a))
            pairs.append(dict(key=key,observed_arm=other["method"],**delta))
    write_table(out/"observed_vs_branch.csv",pairs)
    test=[a for a in c.values() if a["split"]=="test"]
    rows=[]
    for scene in ROADS:
        for clock in SCHEDULE:
            for m in ("B1","Y0","YP"):
                g=[v for v in test if v["scene"]==scene and v["clock"]==clock and v["method"]==m]
                assert len(g)==3
                rows.append(dict(scene=scene,clock=clock,method=m,n=len(g),
                    **{k:sum(int(a[k]) for a in g) for k in
                       ("passage","behavior","screen","contact","rear_lost","protected","severe","qualified")},
                    new_stop=sum(v["stop"] is not None for v in g),mean_duration_s=np.mean([a["time"] for a in g]),
                    min_rear_mm=min((v["rear_mm"] for v in g if v["rear_mm"] is not None),default=None),
                    min_front_mm=min((v["front_mm"] for v in g if v["front_mm"] is not None),default=None)))
    write_table(out/"independent_table.csv",rows)


def package():
    src=ROOT/"handoff"
    audit=read(ROOT/"regression.json")
    assert audit["rescored"]==754 and audit["test"]==225
    for folder in ("fit","plans","handoff","supplement"):
        for p in sorted((ROOT/folder).glob("*")):
            if p.is_file() and p.suffix in (".png",".pdf",".json",".csv"):
                q=PACK/folder/p.name
                q.parent.mkdir(exist_ok=True)
                with q.open("xb") as f:
                    f.write(p.read_bytes())
    for name in ("regression.json","test_plan.json","freeze.json","selector.json","selector_single.json",
                 "development_cases.csv","development_contrasts.csv","split.json"):
        with (PACK/name).open("xb") as f:
            f.write((ROOT/name).read_bytes())
    summary=read(src/"summary.json")
    with (ROOT/"development_contrasts.csv").open() as f:
        comparisons=list(csv.DictReader(f))
    initial=next(a for a in comparisons if a["key"]=="reserve0_S3_N" and a["arm"]=="YP")
    packet=next(a for a in comparisons if a["key"]=="train2_S3_N" and a["arm"]=="YP")
    assert initial["gain"]=="True" and initial["eligible_gain"]=="False"
    summary.update(first_changed_outcome=initial,first_packet_effect=packet,first_contact_limited=True,
        prior_Y={"scope":"unchanged V1","historical_sha256":identity()},
        protocol="One MOVE at HU takeover with valid history; 0.8 times Y ratio, floor .05, at most four ticks, STOP overrides.",
        verdict="Shadow only. No validation rescue. Fixed probe 0 unilateral rescues; S2 3 gained, 1 lost (severe); S4 6/15 handled, 6 rear losses, no new breach.",
        recommendation="Do not integrate. New V2 validation would require fresh paired comparisons.",
        directory=str(ROOT),selector_sha256=sha(ROOT/"selector.json"))
    tests=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(HERE),
            "-p","test_p2.py","-v"],capture_output=True,text=True,check=True)
    store(PACK/"checks.json",dict(python=sys.executable,stdout=tests.stdout,stderr=tests.stderr,
         code=tests.returncode,command=tests.args,post_sha256=sha(Path(__file__)),time=stamp()))
    assert not (X/"B_result.json").exists()
    atomic(X/"B_result.json",summary)
    store(PACK/"B_result.json",summary)
    store(PACK/"audit_index.json",{str(p.relative_to(PACK)):sha(p) for p in PACK.rglob("*") if p.is_file()})


if __name__=="__main__":
    if "--publish" in sys.argv:
        package()
    else:
        out=ROOT/"supplement"
        out.mkdir()
        c=scores()
        prefix_cases(c,out)
        response(out,c)
        additional(out,c)
