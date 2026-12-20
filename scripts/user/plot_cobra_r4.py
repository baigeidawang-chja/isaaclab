"""Post-seal figures. No selection, fitting or online decisions."""
import os
import fcntl
import numpy as np
from cobra_r4_config import bind, ROOT, STATE, PACK, LOCK, read, write, space, MiB, B
bind()
from record_cobra_r3 import restore
from report_cobra_r4 import export,table,grouped,metrics


def grid(data):
    rows=[]
    for model in ("Y","R4"):
        rows.append(grouped([r for r in data["cars"] if r["policy"]==model and r["stage"].startswith(("H1","H2"))]))
    assert rows[0].keys()==rows[1].keys() and len(rows[0])==12
    return [dict(um=u,metric=m,Y=int(rows[0][u,d,t][m]),R4=int(rows[1][u,d,t][m]))
            for u,d,t in sorted(rows[0]) for m in rows[0][u,d,t]]


def examples(data):
    pairs=[a for a in data["pairs"] if a["stage"] in ("H1R","H2R") and a["road"]=="S06"]
    cars={(a["stage"],a["slot"]):a for a in data["cars"]}
    def rear(p):
        return cars[p["stage"],p["long"]]
    # Prefer an autonomous B06 pass nearest origin, then a B06 failure with least clearance.
    a=min(pairs,key=lambda p:(not p["autonomous"],not p["behavior"],-rear(p)["margin_mm"] if not p["behavior"] else 0,abs(p["um"])))
    b=min((p for p in pairs if p!=a),key=lambda p:(p["behavior"],rear(p)["margin_mm"]))
    rows=[]
    for col,pair in enumerate((a,b)):
        folder=ROOT/pair["stage"]
        for k in ("short","long"):
            r=read(folder/"vehicles.json")[pair[k]]
            d=restore(folder,r["record"])
            for j,v in enumerate(d["est"]):
                if j<100 or j>198 or 100*j>r["scored"]:
                    continue
                at=100*j-1
                y=d["labels"][j]
                active=bool(d["active"][j])
                box=d["raw"][at:at+100,5:7].astype(float)
                rows.append(dict(example=col,stage=pair["stage"],um=pair["um"],road=r["road"],slot=pair[k],
                    behavior=r["behavior"],B06=pair["behavior"],active06=pair["autonomous"],
                    j=j,t_s=.05*j,HU=r["hu"],first_proposal=r["proposal"],first_zero=r["zero"],
                    p_recovered=v[1],confidence=v[5],rho=v[2],M_pred_mm=v[4]*154,
                    M_stop_label_mm=y[7]*154 if np.isfinite(y[7]) else None,
                    dry_support_proxy=y[1] if np.isfinite(y[1]) else None,
                    p_stop=1/(1+np.exp(-d["proposal"][j,0])) if active else None,
                    proposal_ratio=d["proposal"][j,5] if active else None,
                    applied_ratio=d["applied"][j],sent_rad_s=d["wire"][j,0],
                    rear_clear_mm=(.30-box[0].max())*1000,first_loss_s=r["loss_s"] if k=="long" else None,
                    long_min_mm=r["margin_mm"] if k=="long" else None))
    return rows


def render(source,clock,dest):
    os.environ["MPLCONFIGDIR"]=str(ROOT/"cache/mpl")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42})
    hues=["#dce1e4","#00726c","#b43c25","#395e8f"]
    tags=["D","S05","S06","S07","safe","complete_stop","B06","active06","J06"]
    labels=["D passage","S05 passage","S06 passage","S07 passage","L rear protected",
            "L full stop","B06","Active B06","J06"]
    values=np.array([[2*r["Y"]+r["R4"]for r in source if r["metric"]==m] for m in tags])
    us=[r["um"]for r in source if r["metric"]=="D"]
    f,ax=plt.subplots(figsize=(11.8,5.75))
    f.subplots_adjust(top=.86,left=.16,right=.85,bottom=.25)
    ax.imshow(values,aspect="auto",cmap=ListedColormap(hues),vmin=0,vmax=3)
    ax.set_xticks(range(len(us)),[f"{u/1000:+.2f}"for u in us])
    ax.set_yticks(range(len(labels)),labels)
    ax.tick_params(length=0,pad=8)
    ax.set_xticks(np.arange(.5,12),minor=True)
    ax.set_yticks(np.arange(.5,9),minor=True)
    ax.grid(which="minor",color="white",linewidth=2)
    ax.tick_params(which="minor",length=0)
    for i,row in enumerate(values):
        ax.text(11.7,i,f"{sum(row>=2):2d}   /   {sum(row%2):2d}",va="center",family="monospace")
    ax.text(11.7,-.8," Y   /   R4",va="center",family="monospace")
    f.suptitle("Cobra Flex  |  H4 nominal: matched outcomes at 12 unseen starting offsets",fontweight="bold")
    ax.set_xlabel("Along-slope offset (mm)   |   8% grade, O070, 50 ms decisions",labelpad=10)
    f.legend(handles=[Patch(color=hues[j],label=t) for j,t in [(3,"Both pass"),(1,"R4 only"),(2,"Y only"),(0,"Neither")]],
             loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,.064))
    f.text(.5,.027,"B06 = S06 passage + L full stop.  Active B06 also requires reduced S06 dispatch.  J06 adds both contact gates.",ha="center",fontsize=9)
    save(f,dest,"outcomes")
    plt.close(f)

    f,axs=plt.subplots(5,2,figsize=(12.6,10),sharex=True,sharey="row")
    colors={"S06":"#00726c","L":"#b43c25"}
    f.subplots_adjust(left=.11,right=.97,top=.835,bottom=.11,hspace=.18,wspace=.12)
    f.suptitle("Cobra Flex  |  Frozen R4 decisions and physical response",y=.985,fontweight="bold")
    for col in range(2):
        points=[r for r in clock if r["example"]==col]
        label=points[0]
        title=f'{label["stage"]}   {label["um"]/1000:+.2f} mm   |   B06 '+("pass" if label["B06"] else "fail")
        axs[0,col].set_title(title,fontsize=11)
        for road,c in colors.items():
            q=[r for r in points if r["road"]==road]
            x=[r["t_s"]for r in q]
            for i,key in enumerate(("p_recovered","M_pred_mm","p_stop","sent_rad_s","rear_clear_mm")):
                ax=axs[i,col]
                ax.grid(True,alpha=.20)
                y=[r[key] if r[key] is not None else np.nan for r in q]
                ax.plot(x,y,color=c,lw=1.6,ls="--" if road=="S06" else "-",
                        drawstyle="steps-post" if i==3 else "default")
                if i in (1,4):
                    ax.axhline(0,color="#666666",lw=.7,zorder=0)
                if i in (0,2):
                    ax.set_ylim(-.05,1.05)
            for i,key,marker in ((2,"first_proposal","o"),(3,"first_zero","s")):
                for r in q:
                    if r["j"]==r[key]:
                        v=r["p_stop" if i==2 else "sent_rad_s"]
                        axs[i,col].plot(r["t_s"],v,marker=marker,color=c,ms=6,mec="#222222")
            if road=="L" and q[0]["first_loss_s"] is not None:
                axs[4,col].axvline(q[0]["first_loss_s"],ls=":",color=c)
        axs[4,col].set_xlabel("Episode time (s)")
    for i,s in enumerate(("Predicted recovery","Predicted brake\nmargin (mm)","STOP probability","Sent speed\n(rad/s)","Rear clearance\ntruth (mm)")):
        axs[i,0].set_ylabel(s)
    handles=[Line2D([0],[0],color=colors["S06"],ls="--",label="S06"),Line2D([0],[0],color=colors["L"],label="L"),
        Line2D([0],[0],color="#333333",marker="o",lw=0,label="First STOP proposal"),
        Line2D([0],[0],color="#333333",marker="s",lw=0,label="First zero dispatch")]
    f.legend(handles=handles,ncol=4,loc="upper center",bbox_to_anchor=(.5,.953),frameon=False)
    f.text(.5,.033,"50 ms: dispatch at j + 1 uses current navigation. STOP probability is absent before HU. Rear clearance is offline truth at each tick.",ha="center",fontsize=9)
    save(f,dest,"decision")
    plt.close(f)


def save(f,dest,name):
    for ext in ("png","pdf"):
        path=dest/(name+"."+ext)
        assert not path.exists()
        f.savefig(path,dpi=240,bbox_inches="tight")


if __name__=="__main__":
    with LOCK.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read(STATE)
        assert not state["active"] and not state["closed"]
        space(32*MiB,"close")
        data=export(PACK)
        matrix=grid(data)
        clock=examples(data)
        table(PACK/"outcomes.csv",matrix)
        table(PACK/"clock.csv",clock)
        render(matrix,clock,PACK)
