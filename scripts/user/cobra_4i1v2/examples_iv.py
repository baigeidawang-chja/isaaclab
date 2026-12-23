"""Examples from a training cohort. Not independent evaluation."""
from figures import *
from light import load


def example(folder,out,success,denial):
    cfg=read(folder/"launch.json")
    assert cfg["stage"]=="train"
    scores=read(folder/"analysis.json")
    fig,ax=plt.subplots(3,1,figsize=(10,7.6),gridspec_kw={"height_ratios":[1.1,1,1]})
    for i in (success,denial):
        case=cfg["cases"][i]
        o,d=load(folder,i)
        q=scores[i]
        s=q["summary"]
        t=np.arange(1,len(o)+1)*.05
        p=np.array([r["p"] for r in o])
        if i==success:
            assert s["exploration"]
            a=ax[0]
            for name,x0,x1,y0,y1,m in surface(case["scene"]):
                if m=="O070":
                    a.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor="#eac48b",alpha=.65))
            a.axvline(case["goal"],ls=":",color="#434948")
            a.text(case["goal"]+.035,.29,"goal")
            seen=set()
            for block,j,k in blocks(o):
                mode=0 if block in ("forward","trial","final") else 1 if block in ("M3","supplement","stage") else 2 if block in ("change","center","return") else 3
                sl=slice(max(0,j-1),k)
                a.plot(p[sl,0],p[sl,1],color=colors[mode],lw=1.65,
                       label=("policy","reverse","maneuver","brake")[mode] if mode not in seen else None)
                seen.add(mode)
            a.set_xlim(-2.55,6.35)
            a.set_ylim(-.16,.43)
            a.set_xlabel("Uphill coordinate (m)")
            a.set_ylabel("Lateral (m)")
            a.set_title(f'{case["name"]}: completed at {s["seconds"]:.2f} s, rear minimum {s["rear_mm"]:.2f} mm  |  '+quality(q),fontsize=10)
            a.legend(ncol=4,loc="lower left",fontsize=8)
        else:
            stop=q["stops"][1]
            k=stop["a"]
            rel=t-.05*(k+1)
            for j,side in enumerate(("left","right")):
                ax[1].step(rel,d["wire"][:,j::2].mean(1),where="post",color=colors[j],lw=1.3,label=f"{side} mean")
            ax[1].set_ylabel("T11 (rad/s)")
            ax[1].set_title(f'{case["name"]}: second braking, {s["done"]}, rear minimum {stop["rear_mm"]:.2f} mm  |  '+quality(q),fontsize=10)
            ax[2].plot(rel,np.rad2deg(p[:,2]),color=colors[2],lw=1.5,label="heading")
            ax[2].axhspan(-5,5,color=colors[0],alpha=.15,label="heading gate")
            ax[2].set_ylabel("Heading (deg)")
            ax[2].set_xlabel("Time relative to second applied zero packet (s)")
            for b in ax[1:]:
                b.axvline(0,color="#343b40",ls=":")
                b.set_xlim(-2.5,4.)
                b.legend(loc="upper right",ncol=2,fontsize=8)
    ck=cfg["cases"][success]["checkpoint"]
    fig.suptitle(f"{folder.name} | {ck} stochastic training examples, not held-out scores")
    save(out,"04_training",fig,"Continuous simulation. Pose and commands shown at 20 Hz; event audit at 2 kHz. Orange = evaluation terrain. Axes not to scale.")


if __name__=="__main__":
    out=PACK/"sample"
    out.mkdir(exist_ok=True)
    example(ROOT/"t10",out,56,60)
