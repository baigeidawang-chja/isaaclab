"""Issue a maneuver permit only for this campaign's measured two-sided route."""
from measure import *


def qualify(tag):
    folder=ROOT/tag
    batch=read(folder/"launch.json")
    assert batch["stage"]=="lane"
    if not (folder/"analysis.json").exists():
        evaluate(tag)
    reports=read(folder/"analysis.json")
    assert len(reports)==2
    paths={}
    for i,one in enumerate(reports):
        print(one["name"],one["tests"],one["contact"]["C"])
        if not one["behavior"] or one["contact"]["severe"]:
            continue
        rows,data=load_slot(folder,i)
        samples=[]
        for phase,start,end in blocks(rows):
            if phase in ("change","return"):
                x,y,h=pose(data["raw"][100*start:100*end:200])
                samples.append(np.stack([x-x[0],y-y[0],h],1).tolist())
        paths["L" if one["sign"]>0 else "R"]=samples
    if set(paths)=={"L","R"}:
        controls={p:h for p,h in batch["sources"].items() if p.endswith(("driver.py","fleet.py"))}
        variant=batch["cases"][0]["path"].get("allocation")
        name="qualification"+("_"+variant if variant else "")+".json"
        controls.update({p:h for p,h in batch["sources"].items() if p.endswith("rl4i1v2/control.py")})
        put(ROOT/name,dict(tag=tag,paths=paths,track=dict(batch["cases"][0]["path"],length=2.),
            passed=True,source=controls,report=sha(folder/"analysis.json"),both_C=all(x["contact"]["C"] for x in reports)))


if __name__=="__main__":
    qualify(sys.argv[1])
