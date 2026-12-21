"""Plot only complete panels; decisions and field annotations are not policy inputs."""
from report_cobra_r7 import *
from record_cobra_r3 import restore
os.environ["MPLCONFIGDIR"]=str(ROOT/"cache/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from score_cobra_r3 import AXIS

COLORS=["#292f32","#007466","#c55c12","#5043aa"]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"axes.titleweight":"bold","axes.axisbelow":True})


def save(fig,name,rows):
    assert not (PACK/(name+".png")).exists()
    table("source_"+name,rows)
    for fmt in ("png","pdf"):
        fig.savefig(PACK/(name+"."+fmt),dpi=220,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def curves(rates):
    tags={r["model"]:r for r in rates if r["phase_set"]=="D" and r["clock"]=="nominal"}
    keys=["joint","safe","stop","S06_active"]
    fig,axes=plt.subplots(2,2,figsize=(11,6.8))
    names=["Joint success","Rear protection","Uninterrupted short hold","S06 active passage"]
    markers=["o","s","^"]
    ticks=sorted({int(k[1:]) for k in tags if k!="Y"}|{0})
    for ax,key,title in zip(axes.flat,keys,names):
        ax.set_title(title,loc="left")
        y=int(tags["Y"][key])
        ax.axhline(y,ls=":",lw=2,c=COLORS[0])
        for i,arm in enumerate("ABC"):
            pts=sorted((int(k[1:]),int(r[key])) for k,r in tags.items() if k.startswith(arm))
            xs,ys=zip(*([(0,y)]+pts))
            plot=dict(color=COLORS[i+1],lw=1.8,marker=markers[i],mfc="white",ms=9-2*i)
            main=[(x,j) for x,j in zip(xs,ys) if x<=8]
            ax.plot(*zip(*main),**plot)
            if max(xs)>8:
                parent=read(stage_path(arm+"10")/"launch.json")["cfg"]["model"].split("/")[0]
                extra=[(x,j) for x,j in zip(xs,ys) if x>8]
                ax.plot(*zip(*([(int(parent[1:3]),int(tags[parent][key]))]+extra)),ls="--",**plot)
        ax.set(xticks=ticks,yticks=range(9),ylim=(-.25,8.25),xlabel="Online batches",ylabel="Starts / 8")
        ax.grid(axis="y",alpha=.18)
    handles=[Line2D([],[],color=COLORS[0],ls=":",label="Frozen Y")]
    for i,v in enumerate(("A   Original","B   New reward","C   New + axle")):
        handles.append(Line2D([],[],color=COLORS[i+1],marker=markers[i],mfc="white",label=v))
    fig.suptitle("4G-1R7   |   D7 nominal, same eight starts",fontsize=16,x=.08,ha="left",fontweight="bold")
    fig.legend(handles=handles,ncol=4,loc="upper center",bbox_to_anchor=(.5,.935),frameon=False)
    fig.subplots_adjust(top=.81,bottom=.13,hspace=.5,wspace=.27,left=.08,right=.98)
    fig.text(.08,.012,"Deterministic development only. Counts use strict R3 behavior, before contact qualification."+
             ("  Dashed: extra training." if max(ticks)>8 else ""),fontsize=9)
    save(fig,"01_training",list(tags.values()))


def matrix(rows):
    phase=rows[-1]["phase_set"]
    rr=[r for r in rows if r["phase_set"]==phase]
    m=list(dict.fromkeys(r["model"] for r in rr))
    if phase=="D":
        m=["Y"]+[max((s for s in m if s[0]==a and int(s[1:])<=8),key=lambda s:int(s[1:])) for a in "ABC"]
        rr=[r for r in rr if r["model"] in m]
    keys=["S06_active","safe","stop","joint","restart"]
    clocks=list(dict.fromkeys(r["clock"] for r in rr))
    label={"nominal":"Nominal","joint":"Delay + phase","delay":"Delay","phase":"Phase"}
    sizes=[len(set(r["um"] for r in rr if r["clock"]==c)) for c in clocks]
    fig,axes=plt.subplots(len(clocks),len(keys),squeeze=False,figsize=(13,2.2+sum(sizes)*.43),
                         gridspec_kw={"height_ratios":sizes})
    for i,c in enumerate(clocks):
        values={(int(r["um"]),r["model"]):r for r in rr if r["clock"]==c}
        us=sorted(set(u for u,_ in values))
        for j,k in enumerate(keys):
            ax=axes[i,j]
            z=np.array([[values[u,model][k]=="True" for model in m] for u in us])
            good=z if k!="restart" else ~z
            ax.imshow(good,aspect="auto",vmin=0,vmax=1,cmap=ListedColormap(["#a73839","#197667"]))
            for y,x in np.ndindex(z.shape):
                ax.text(x,y,int(z[y,x]),ha="center",va="center",color="white",weight="bold")
            ax.set_xticks(range(len(m)),m)
            ax.tick_params(length=0,pad=5)
            ax.set_yticks(range(len(us)),[f"{u/1000:+.2f}" for u in us] if j==0 else [])
            ax.set(xticks=range(len(m)))
            if j==0:
                ax.set_ylabel(label[c]+"  |  offset (mm)",labelpad=10)
            if i==0:
                ax.set_title(["S06 active","L protected","L short hold","Joint","L redrive"][j])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_xticks(np.arange(.5,len(m)-1),minor=True)
            ax.set_yticks(np.arange(.5,len(us)-1),minor=True)
            ax.tick_params(which="minor",length=0)
            ax.grid(which="minor",color="white")
    title={"D":"D7 development only","V":"V7 model selection only","H":"H7 independent evaluation"}[phase]
    fig.suptitle(f"4G-1R7   |   {title}   |   {sizes[0]} starts",x=.10,ha="left",fontsize=16,fontweight="bold")
    fig.subplots_adjust(top=1-.96/fig.get_figheight(),bottom=.78/fig.get_figheight(),left=.10,right=.99,wspace=.15,hspace=.32)
    fig.text(.10,.02,"1 = event; 0 = absent. Green = desired (including NO redrive). Same starts across timing tests. Behavior, not contact qualification.")
    save(fig,"02_pairs",rr)


def signals(rows):
    # Pick the last common C arm on D7 without consulting V/H, then rank by actual packet contrast.
    tag=max(t for t in rows if t[0]=="C" and int(t[1:])<=8)
    context="D"+tag
    ctl=cars(context)
    ref=cars("DY")
    scored={r["um"]:r for r in ctl if cell(r)=="nominal" and r["road"]=="L"}
    options=[r for r in ctl if cell(r)=="nominal" and r["road"]=="S06" and r["hu"] is not None]
    u=max(options,key=lambda r:(r["gap_sum"]+scored[r["um"]]["gap_sum"],-abs(r["um"])))["um"]
    fig,axes=plt.subplots(4,2,figsize=(13,9.7),sharex="col")
    points=[]
    for i,road in enumerate(["S06","L"]):
        ax=axes[:,i]
        ax[0].set_title(["Short strip (92.4 mm)","Long strip (2000 mm)"][i],loc="left")
        for model,vehicles in (("Y",ref),(tag,ctl)):
            s=next(q for q in vehicles if q["road"]==road and q["um"]==u and cell(q)=="nominal")
            d=restore(stage_path("D"+model),s["record"])
            w=d["wire"]
            v=d["velocity"] if "velocity" in d else d["raw"][99::100,7:10].astype(float)@AXIS
            o=d["omega"] if "omega" in d else d["raw"][99::100,11:15]
            t=np.arange(len(w))/20
            for k in range(len(w)):
                points.append(dict(road=road,offset_um=u,model=model,t_command_s=t[k],t_response_s=t[k]+.05,
                                   front_rad_s=w[k,0],rear_rad_s=w[k,2],front_actual=o[k,:2].mean(),
                                   rear_actual=o[k,2:].mean(),uphill_m_s=v[k],stop_request=d["stop"][k],
                                   first_stop=s["proposal"],first_zero=s["zero"],first_exit_s=s["first_break"],
                                   difference=w[k,0]-w[k,2]))
            if model=="Y":
                ax[0].step(t,w[:,0],where="post",c=COLORS[0],lw=1,ls=":")
                ax[3].plot(t+.05,v,c=COLORS[0],lw=1,ls=":")
                continue
            for a,b in enumerate((0,2)):
                kw=dict(c=COLORS[a+1],ls=["-","--"][a],lw=1.5)
                ax[0].step(t,w[:,b],where="post",**kw)
                ax[2].plot(t+.05,o[:,b:b+2].mean(1),**kw)
            ax[1].step(t,w[:,0]-w[:,2],where="post",c=COLORS[3],lw=1.4)
            ax[3].plot(t+.05,v,c=COLORS[3],lw=1.5)
            for a in ax:
                for mark,c,ls in ((None if s["proposal"] is None else s["proposal"]*.05,"#2679bc","--"),
                                  (s["first_break"],"#bd2c4e","-.")):
                    if mark is not None:
                        a.axvline(mark,c=c,ls=ls,lw=1.1)
                a.grid(alpha=.18)
            ax[-1].set_xlim(5,20 if road=="S06" else 14.5)
            ax[-1].set_xlabel("Mission time (s)")
    for ax,label in zip(axes[:,0],("Packet (rad/s)","Front - rear (rad/s)","Wheel (rad/s)","Uphill (m/s)")):
        ax.set_ylabel(label)
    fig.subplots_adjust(top=.84,bottom=.105,hspace=.12,wspace=.18,left=.09,right=.985)
    handles=[Line2D([],[],label=l,c=c,ls=s) for l,c,s in
             (("Y",COLORS[0],":"),(tag+" front",COLORS[1],"-"),(tag+" rear",COLORS[2],"--"),
              (tag+" difference / body",COLORS[3],"-"),(tag+" STOP proposal","#2679bc","--"),
              (tag+" hold exit","#bd2c4e","-."))]
    fig.legend(handles=handles,ncol=6,loc="upper center",bbox_to_anchor=(.52,.938),frameon=False)
    fig.suptitle(f"4G-1R7   |   D7 nominal, offset {u/1000:+.2f} mm   |   {tag} vs Y",fontsize=16,x=.09,ha="left",weight="bold")
    fig.text(.09,.02,"Illustration: maximum paired cumulative packet difference. Responses sampled at 50 ms endpoints; scoring uses all 0.5 ms endpoints.",fontsize=9)
    save(fig,"03_axles",points)


if __name__=="__main__":
    rates=csvrows(PACK/"rates.csv")
    curves(rates)
    matrix(csvrows(PACK/"positions.csv"))
    signals([r["model"] for r in rates if r["phase_set"]=="D"])
