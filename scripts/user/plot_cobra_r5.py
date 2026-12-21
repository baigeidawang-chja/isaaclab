"""Two paper figures from the sealed H5 pairs; one chart point per original dispatch interval."""
from cobra_r5_config import *
bind()
import numpy as np
from report_cobra_r3 import table
from report_cobra_r5 import panel_metrics
from record_cobra_r3 import restore


def sources():
    bank={}
    flags=[]
    for h in ("H1","H2"):
        for a in ("Y","R"):
            name=h+a
            rows=read(ROOT/name/"vehicles.json")
            for r in rows:
                bank[r["um"],a,r["road"]]=(name,r)
            for u,v in panel_metrics(rows).items():
                flags.append(dict(stage=name,um=u,model="Y" if a=="Y" else "R5",**v))
    # Show both directions wherever possible. Never use shifted/timing runs for
    # a nominal example and never let example selection influence the policy.
    def quality(u):
        y,z=[bank[u,k,"L"][1] for k in ("Y","R")]
        return (int(z["safe"])-int(y["safe"]),int(z["behavior"])-int(y["behavior"]),
                int(z["behavior"]),z["margin_mm"]-y["margin_mm"])
    ranked=sorted(GROUPS["H"],key=quality)
    ticks=[]
    for c,u in enumerate([ranked[-1],ranked[0]]):
        for a in ("Y","R"):
            name,r=bank[u,a,"L"]
            d=restore(ROOT/name,r["record"])
            x=d["raw"][:r["scored"]]
            for j in range(min(len(d["base"]),len(x)//100)):
                use=d["active"][j]
                q=d["est"][j]
                row=x[100*j:100*j+100]
                ticks.append(dict(example=c,um=u,stage=name,slot=r["slot"],road="L",
                            model="Y" if a=="Y" else "R5",tick=j,t=j*.05,end=(j+1)*.05,
                            estimated_recovery=q[1],estimated_M_mm=q[4]*154,
                            pstop=(1./(1+np.exp(-d["proposal"][j,0]))) if use else None,
                            proposal=d["proposal"][j,5] if use else None,applied=d["applied"][j],
                            wire=d["wire"][j,0],first_reduction=r["limit"],zero=r["zero"],
                            confirm=r["confirm"],first_exit=r["first_break"],safe=r["safe"],complete=r["behavior"],
                            actual_mm=1000*(.3-float(row[:,5:7].max())),
                            max_abs_rad_s=float(abs(row[:,11:15]).max()),
                            violation_rad_s=None if not r["confirm"] or r["confirm"]>(j+1)*.05 else
                              max(0.,float(abs(row[max(0,round(r["confirm"]/.0005)-j*100-1):,11:15]).max())-.2)))
    return flags,ticks


def plot(dest):
    os.environ["MPLCONFIGDIR"]=str(ROOT/"cache/mpl")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({"pdf.fonttype":42,"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    flags,rows=sources()
    table(dest/"figure_outcomes.csv",flags)
    table(dest/"figure_decision.csv",rows)
    def save(fig,name):
        for suffix in ("pdf","png"):
            assert not (dest/(name+"."+suffix)).exists()
            fig.savefig(dest/(name+"."+suffix),dpi=230,bbox_inches="tight")
        plt.close(fig)
    cols=["#e7ebef","#b24024","#087b61","#294769"]
    u=sorted(GROUPS["H"])
    metrics={"D":"Dry","S05":"Short 0.5 B","S06":"Short 0.6 B","S07":"Short 0.7 B","real06":"Active 0.6 B",
             "safe":"Rear protected","active_safe":"Active + protected","complete_stop":"Complete stop",
             "B06":"B06","active06":"Active B06","J06":"Qualified J06"}
    grid={(r["um"],r["model"]):r for r in flags}
    mat=np.array([[int(grid[i,"Y"][k])+2*int(grid[i,"R5"][k]) for i in u] for k in metrics])
    f,ax=plt.subplots(figsize=(11,5.7))
    ax.imshow(mat,aspect="auto",vmin=0,vmax=3,cmap=ListedColormap(cols))
    ax.set_xticks(range(len(u)),[f"{i/1000:+.2f}" for i in u],rotation=35,ha="right")
    ax.set_yticks(range(len(mat)),list(metrics.values()))
    ax.set_xticks(np.arange(.5,len(u),1),minor=True)
    ax.set_yticks(np.arange(.5,len(mat),1),minor=True)
    ax.grid(which="minor",color="white",lw=2)
    ax.tick_params(which="both",length=0)
    for j,v in enumerate(mat):
        ax.text(12,j,f"{sum(v%2):2d}  /  {sum(v//2):2d}",va="center",fontfamily="monospace")
    ax.text(12,-1,"Y  /  R5",fontweight="bold")
    ax.set_xlabel("Along-grade start offset (mm)")
    f.suptitle("H5   |   Matched nominal starts, 12 positions per policy",fontweight="bold",y=.99)
    f.legend(handles=[Patch(color=v,label=k) for v,k in zip(cols,("Neither","Y only","R5 only","Both"))],
             ncol=4,loc="upper center",bbox_to_anchor=(.52,.94),frameon=False)
    f.subplots_adjust(top=.82,left=.2,bottom=.2,right=.89)
    save(f,"outcomes")
    f,axes=plt.subplots(6,2,figsize=(12.4,11.2),sharex="col",sharey="row")
    colors={"Y":"#3f609d","R5":"#c64a23"}
    for c in range(2):
        sub=[r for r in rows if r["example"]==c]
        axes[0,c].set_title(f"Long strip   |   {sub[0]['um']/1000:+.2f} mm start",fontweight="bold")
        for k,col in colors.items():
            series=[r for r in sub if r["model"]==k and r["t"]>=5.5]
            for i,key in enumerate(("estimated_recovery","estimated_M_mm","pstop","applied","actual_mm","violation_rad_s")):
                ax=axes[i,c]
                t=[r["end" if i>=4 else "t"] for r in series]
                v=[np.nan if r[key] is None else r[key] for r in series]
                ax.plot(t,v,color=col,lw=1.55,ls="--" if k=="Y" else "-",drawstyle="steps-post" if i==3 else "default",
                        zorder=4 if k=="Y" else 3)
                if i==3:
                    for name,marker in [("first_reduction","v"),("zero","s")]:
                        for r in series:
                            if r["tick"]==r[name]:
                                ax.scatter(r["t"],r[key],marker=marker,color=col,s=40,edgecolors="black",lw=.45,zorder=6)
                if i in (1,4):
                    ax.axhline(0,color="#666666",lw=.7,ls=":")
                if i==5 and series[0]["confirm"]:
                    ax.axvline(series[0]["confirm"],color=col,lw=.9,ls=":")
                ax.grid(axis="y",alpha=.22)
                ax.set_xlim(5.5,max(r["end"] for r in sub)+.1)
        axes[-1,c].set_xlabel("Time from patrol start (s)")
    for ax,label in zip(axes[:,0],("Recovery estimate","Predicted margin (mm)","STOP probability","Sent ratio","Rear clearance (mm)","Excess (rad/s)")):
        ax.set_ylabel(label)
    for i in (0,2,3):
        axes[i,0].set_ylim(-.08,1.08)
    f.suptitle("H5   |   Critical decisions and raw physical response",fontweight="bold",y=.98)
    f.legend(handles=[Line2D([],[],ls="--" if k=="Y" else "-",color=v,label=k)for k,v in colors.items()]+
        [Line2D([],[],color="#444444",marker=m,ls="none",label=l) for m,l in [("v","First reduction"),("s","First zero")]],
        loc="upper center",ncol=4,bbox_to_anchor=(.5,.955),frameon=False)
    f.text(.5,.035,"Decision j dispatched at j + 1 (50 ms). Clearance: minimum over each interval. Excess: raw wheel peak above 0.20 rad/s after confirmation (dotted).",ha="center",fontsize=9)
    f.subplots_adjust(top=.88,left=.11,right=.98,hspace=.22,bottom=.11)
    save(f,"decision")


if __name__=="__main__":
    plot(PACK if len(sys.argv)==1 else ROOT/sys.argv[1])
