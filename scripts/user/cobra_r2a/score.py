"""Recompute only complete, identified trajectories; never use a historical lease."""
from campaign import *
from measure import *
from stages import selection,done


def runtime():
    return {k:v for k,v in sources().items() if "/cobra_r2a/" not in k or
            Path(k).name in ("sim.py","campaign.py","stages.py","run.py")}


def issue(tag,results,launch):
    chosen=[]
    for j in range(0,len(results),2):
        a,b=results[j:j+2]
        c,e=launch["cases"][j:j+2]
        assert c["path"]==e["path"] and a["sign"]==-b["sign"]==1
        if a["behavior"] and b["behavior"]:
            spans=[item["s_span_m"] for r in (a,b) for item in r["phases"]
                   if item["phase"] in ("change","return")]
            length=np.ceil((max(spans)+.08)*100)/100
            if length<2.35:
                chosen.append((not (a["contact"]["C"] and b["contact"]["C"]),length,j))
    if not chosen:
        if len(done("correction"))==2 and launch["stage"]=="correction" and not (ROOT/"qualification.json").exists():
            assert all((ROOT/x["tag"]/"analysis.json").exists() for x in done("correction"))
            store(ROOT/"qualification.json",dict(model=launch["model"],models=identity(),source=tag,
                  measured=False,released=False,evidence=sha(ROOT/tag/"analysis.json"),strict_C=False,
                  reason="no complete passing matched pair",allowed="longitudinal regression only"))
        return
    limited,length,j=min(chosen)
    folder=ROOT/tag
    motion={k:h for k,h in launch["sources"].items() if k.endswith(("/fleet.py","/driver.py","/sim.py"))}
    assert len(motion)==3 and all(sha(REPO/f)==h for f,h in motion.items())
    track=launch["cases"][j]["path"]
    profile=track.copy()
    profile["arc_length"]=profile.pop("length")
    out=dict(measured=True,model=launch["model"],label="V1" if launch["model"]=="A0" else "V2",
         source=tag,launch=sha(folder/"launch.json"),end=sha(folder/"done.json"),motion_code=motion,
         evidence=sha(folder/"analysis.json"),models=identity(),grade=8,offset=0,strict_C=not limited,
         slots=[j,j+1],reservation_m=length,track=profile,grade_percent=8)
    dst=ROOT/"qualification.json"
    if dst.exists():
        assert read(dst)==out
    else:
        store(dst,out)
    print("Qualified",out["label"],j,length,"C",not limited)


def assess(tag):
    folder=ROOT/tag
    launch=read(folder/"launch.json")
    stage=launch["stage"]
    result=[]
    for i,c,o,d in verified(tag):
        screen0=screen(d)
        if stage in ("bench","seam"):
            a=list(sections(tag,i,c,o,d))
            result.append(dict(name=c["name"],contact=screen0,phases=a))
            print(c["name"],"C",screen0["C"],"severe",screen0["severe"])
            for r in a:
                if r["phase"] in ("initial","reverse","release","guard"):
                    print(r["phase"]," ".join(str(round(float(r[k]),5)) if r[k]!=None else "NA" for k in
                         ("actual","delta_applied_Nm","saturation","yaw_tail_rad_s","end_heading_deg",
                          "end_y_m","end_s_m","onset_150ms_s","drive_moment_Nm","lateral_moment_Nm")))
        elif stage in ("maneuver","correction"):
            result.append(evaluate_lane(c,o,d))
            a=result[-1]
            print(a["name"],a["result"],a["tests"],a["stop"]["okay"],"C",screen0["C"])
            print([(t["phase"],round(t["s"],3),round(t["y"],3),round(t["heading_deg"],2),
                    round(t.get("any_longest_s",0),2)) for t in a["phases"]])
        else:
            from review_cobra_4hfast_r1 import assess as original
            a=original(c,o,d)
            a["screen"]=screen0
            result.append(a)
            r=a["summary"]
            print(r["name"],r["done"],r["case_status"],r["handled"],r["rear_mm"],r["C"],r["first_failure"])
    dst=folder/"analysis.json"
    if dst.exists():
        assert json.dumps(read(dst),sort_keys=True)==json.dumps(result,sort_keys=True,default=lambda v:v.item())
    else:
        store(dst,result)
    if stage in ("maneuver","correction"):
        issue(tag,result,launch)
    if stage=="regression" and not (ROOT/"regression.json").exists():
        store(ROOT/"regression.json",dict(tag=tag,results=[r["summary"] for r in result],sha=sha(dst)))
    if stage=="task" and result[-1]["summary"]["name"]=="S5_R2A":
        h=result[-1]
        if h["summary"]["exploration"] and not h["screen"]["severe"]:
            # Two verified 320 mm shifts with a separate retreat after centering.
            q=selection()
            side_room=q["reservation_m"]+.42+.15<2.8
            proof=dict(chain=True,tag=tag,sha=sha(dst),side_room=bool(side_room),
                       qualification=sha(ROOT/"qualification.json"))
            path=ROOT/"S5_pass.json"
            if path.exists():
                assert read(path)==proof
            else:
                store(path,proof)


def process(a):
    if a.stage=="score":
        assess(a.tag)
    elif a.stage=="freeze":
        selection()
        assert done("task")
        store(ROOT/"frozen.json",dict(runtime=runtime(),qualification=sha(ROOT/"qualification.json"),
                                      models=identity(),at=stamp()))
    else:
        from publish import finish
        finish()
