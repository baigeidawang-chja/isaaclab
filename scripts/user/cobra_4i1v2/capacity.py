"""Publish measured cold and steady rates separately; incomplete data stays NA."""
from measure import *


def rates():
    recs=[]
    fits={i['stats'].get('tag'):i for i in map(read,(ROOT/"weights").glob("*.json"))}
    for path in sorted(ROOT.glob("*/launch.json"),key=lambda p:p.stat().st_mtime):
        root=path.parent
        if not (root/"exit.json").exists():
            continue
        ex=read(root/"exit.json")
        cfg=read(path)
        n=len(cfg["cases"])
        tag=root.name
        fit=fits.get(tag,{}).get("stats",{})
        info=read(root/"profile.json") if (root/"profile.json").exists() else {}
        device=np.loadtxt(root/"device.csv",delimiter=",",ndmin=2) if (root/"device.csv").exists() else None
        wall=ex["elapsed"]+fit.get("seconds",0)
        out=dict(tag=tag,stage=cfg["stage"],n=n,status=ex["ok"],seconds=ex["elapsed"],peak_MiB=max(ex["peak_MB"]),
                 steady_MiB=ex["peak_MB"][1],gpu=cfg.get("inference","cpu"),fit_s=fit.get("seconds"),
                 optimizer_s=fit.get("update_s"),optimizer_steps=fit.get("update_steps",0),
                 update_device=fit.get("device"),**info)
        if device is not None and device.size and device.shape[1]>=6:
            out.update(avg_compute=device[:,3].mean(),avg_cpu=device[1:,4].mean() if len(device)>1 else None,
                       free_ram_min_GiB=device[:,5].min()/GIB)
        if ex["ok"]:
            result=read(root/"done.json")
            total=sum(v["k"]+1 for v in result.values())
            closed=sum(result[c["name"]]["reason"]!="cut" and c["method"]=="C" for c in cfg["cases"])
            count=fit.get("decisions",info.get("decisions",0))
            # The trial-only actor update has no policy gradient on the
            # earlier drive, even though the critic sees those transitions.
            actor_samples=fit.get("trial_decisions",count)
            out["physics_intervals"]=total*100
            out["wall_with_fit_s"]=wall
            out["setup_and_fit_input_s"]=fit["seconds"]-fit["update_s"] if fit.get("update_s") else None
            if fit:
                slots=[e["slot"] for e in fit["episodes"]]
                metrics=read(root/"analysis.json")
                actors=[metrics[i]["summary"] for i in slots]
                assert sum(e["n"] for e in fit["episodes"])==count
                out.update(training_slots=len(slots),active_steps=count,
                    attempt_slots=sum(bool(r["attempts"]) for r in actors),
                    second_brakes=sum(len(metrics[i]["stops"])>1 for i in slots),
                    brake_slots=sum(r["first_stop"] is not None for r in actors),
                    clips=sum(r["clip"] for r in actors),
                    altered_packets=sum(r["new_packets"] for r in actors),
                    severe_slots=sum(bool(r["invalid"]) for r in actors))
                if (root/"replay.json").exists():
                    actual=[row for row in read(root/"replay.json") if row["slot"] in slots]
                    out.update(nonstop_sent=sum(r["send_count"] for r in actual),
                        max_logp_error=max(r["lp_error"] for r in actual),
                        rank4=sum(r.get("rank")==4 for r in actual))
                    for j,name in enumerate(("common","axle","lateral","diagonal")):
                        out["nonzero_"+name]=sum(round(row["send_count"]*row["effects"][j])
                                                 for row in actual if row["send_count"])
            out.update(complete=closed,cuts=sum(v["reason"]=="cut" for v in result.values()),all_steps_s=total/wall,effective_s=count/wall,
                       optimized_actor_samples=actor_samples if fit else None,
                       optimized_actor_s=actor_samples/wall if fit else None,
                       training_episodes_h=3600*closed/wall if cfg["stage"]=="train" else None,
                       overhead=ex["elapsed"]-info["loop_s"] if info else None)
        recs.append(out)
    return recs


if __name__=="__main__":
    for r in rates():
        print(*(round(r[k],2) if isinstance(r.get(k),float) else r.get(k)
                for k in ("tag","n","peak_MiB","avg_compute","all_steps_s","effective_s","training_episodes_h","optimizer_steps")))
