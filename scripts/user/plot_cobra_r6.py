"""Two figures only. Use a complete nominal panel, not a mixture of best cells."""
from cobra_r6_config import *
bind()
import numpy as np
from report_cobra_r3 import table
from record_cobra_r3 import restore


def sources(folder,phase,models):
    flags=[r for r in csvrows(folder/"positions.csv") if r["phase_set"]==phase and r["clock"]=="nominal"
           and r["model_id"] in models]
    bank={(int(r["um"]),r["model_id"],r["road"]):r for r in csvrows(folder/"vehicles.csv")
           if r["phase_set"]==phase and r["clock"]=="nominal" and r["model_id"] in models}
    origins=sorted({int(r["um"]) for r in flags})
    assert len(flags)==len(origins)*len(models)
    ticks=[]
    for road in ("L","S06"):
        def priority(u):
            p,q=[bank[u,m,road] for m in (models[0],models[-1])]
            return (p["behavior"]!=q["behavior"],p["zero"]!=q["zero"],
                    p["behavior"]=="False" or q["behavior"]=="False",-abs(u))
        u=max(origins,key=priority)
        for model in models:
            v=bank[u,model,road]
            name=v["stage"]
            p=(R5 if name=="fixedY" else ROOT)/name
            if (p/"pure_00").exists():
                p=p/"pure_00"
            r=read(p/"vehicles.json")[int(v["slot"])]
            d=restore(p,r["record"])
            for j in range(min(len(d["rx"]),r["scored"]//100)):
                proposal=d["proposal"][j]
                raw="raw" in d
                if raw:
                    a=d["raw"][j*100:(j+1)*100]
                ticks.append(dict(phase_set=phase,um=u,model_id=model,road=road,stage=name,slot=r["slot"],
                             j=j,t=j*.05,k=d["issued"][j],proposal=d["proposal"][j,5] if d["active"][j] else None,
                             applied=d["applied"][j],wire=d["wire"][j,0],nav=d["nav"][j],
                             est_recovery=d["est"][j,1],est_margin_mm=d["est"][j,4]*154,
                             pstop=1/(1+np.exp(-proposal[0])) if d["active"][j] else None,
                             zero=r["zero"],hu=r["hu"],safe=r.get("safe"),behavior=r["behavior"],
                             recovery_proxy_s=r["recovered_both"],confirm=r["confirm"],break_s=r["first_break"],
                             rear_clearance_mm=1000*(.3-a[:,5:7].max()) if raw else None,
                             actual_progress_mps=d["dx"][j]/.05))
    return flags,ticks,origins


def plot(folder,phase,models):
    os.environ["MPLCONFIGDIR"]=str(ROOT/"cache/mpl")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    plt.rcParams.update({"pdf.fonttype":42,"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    flags,ticks,origins=sources(folder,phase,models)
    table(folder/"figure_outcomes.csv",flags)
    table(folder/"figure_decision.csv",ticks)
    def save(fig,name):
        for suffix in ("pdf","png"):
            file=folder/(name+"."+suffix)
            assert not file.exists()
            fig.savefig(file,dpi=212,bbox_inches="tight")
        plt.close(fig)

    title={"H6":"H6 | held-out","V6":"V6 | selection only","development":"Development | not held-out"}[phase]
    size=len(origins)
    fig,axes=plt.subplots(1,len(models),figsize=(4.6*len(models),2.3+.38*size),sharey=True,squeeze=False)
    fields=["D","S05","S06","S07","S06_active","safe","stop","B06","joint","J06"]
    names=["D","S05","S06","S07","A06","Safe","Hold","B06","Joint","J06"]
    for ax,m in zip(axes[0],models):
        values=sorted((r for r in flags if r["model_id"]==m),key=lambda r:int(r["um"]))
        a=np.array([[int(r[k]=="True") for k in fields] for r in values])
        ax.imshow(a,cmap=ListedColormap(["#fae1d5","#007567"]),aspect="auto",vmin=0,vmax=1)
        for (i,j),z in np.ndenumerate(a):
            ax.text(j,i,str(z),ha="center",va="center",color="white" if z else "#8a2c12",fontsize=9)
        ax.set_xticks(range(len(names)),names,rotation=55,ha="right")
        ax.set_yticks(range(size),[f"{u/1000:+.2f}" for u in origins])
        for j,n in enumerate(a.sum(0)):
            ax.text(j,-.99,str(n),ha="center",va="center",fontweight="bold")
        ax.set_ylim(size-.5,-1.55)
        ax.set_title(m,pad=4,fontweight="bold")
        for i in [3.5,6.5]:
            ax.axvline(i,color="white",lw=2)
    axes[0,0].set_ylabel("Origin offset (mm)")
    fig.suptitle(f"{title} | nominal timing, n = {size} origins | top row: totals",fontsize=13)
    fig.tight_layout(rect=[0,.08,1,.98])
    fig.text(.5,.02,"1 = met, 0 = failed. A06 = active S06; Joint = A06 + full L hold. J06 includes contact qualification.",ha="center",fontsize=9)
    save(fig,"outcomes")

    palette=["#324f85","#cb591c","#008166"]
    styles=["-","--",":"]
    fig,axes=plt.subplots(5,2,figsize=(12,10),sharex="col")
    for col,road in enumerate(("L","S06")):
        example=[r for r in ticks if r["road"]==road]
        origin=example[0]["um"]/1000
        axes[0,col].set_title(f"{road} | {origin:+.2f} mm")
        for i,model in enumerate(models):
            series=[r for r in example if r["model_id"]==model]
            t=[r["t"] for r in series]
            signals=["proposal","wire","pstop","est_margin_mm" if not col else "est_recovery","actual_progress_mps"]
            for ax,f in zip(axes[:,col],signals):
                ax.plot(t,[r[f] for r in series],color=palette[i],ls=styles[i],lw=1.7,drawstyle="steps-post")
                ax.grid(alpha=.14)
            proxy=series[0]["recovery_proxy_s"]
            if col and proxy is not None:
                axes[3,col].axvline(proxy,color=palette[i],ls=styles[i],lw=1.)
        for ax,y in zip(axes[:,col],["Proposed ratio","Sent (rad/s)","P(STOP)","Pred. margin (mm)" if not col else "Pred. recovery","Progress (m/s)"]):
            ax.set_ylabel(y)
        axes[2,col].axhline(.5,color=".6",lw=.8)
        axes[4,col].set_xlim(5.7,9.2)
        axes[4,col].set_xlabel("Mission time (s)")
    fig.suptitle(title+" | nominal examples, 50 ms frames",fontsize=14)
    fig.legend(handles=[Line2D([],[],color=palette[i],ls=styles[i],label=m,lw=2) for i,m in enumerate(models)],
               loc="upper center",bbox_to_anchor=(.5,.955),ncol=len(models),frameon=False)
    fig.tight_layout(rect=[0,.045,1,.93])
    fig.text(.5,.018,"Proposal j, dispatch j+1. Vertical lines: offline two-front recovery. Progress: simulated displacement / 50 ms.",ha="center")
    save(fig,"decision")


if __name__=="__main__":
    plot(PACK,sys.argv[1],sys.argv[2:])
