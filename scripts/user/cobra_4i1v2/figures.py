"""Render nominated runs only. Use the raw kHz-domain traces for physical clearance."""
from measure import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.size":9,"figure.dpi":115,"axes.grid":True,"grid.alpha":.18,
    "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.titlelocation":"left"})
colors=("#087669","#c2432c","#3b60b3","#8954a4")
def get(tag,label,scene,method,model=None):
    folder=ROOT/tag
    cfg=read(folder/"launch.json")
    opt=[(i,c) for i,c in enumerate(cfg["cases"]) if c["name"].split("_")[1]==label and
         c["clock"]=="N" and c["scene"]==scene and c["method"]==method and
         (model is None or c.get("checkpoint")==model)]
    assert len(opt)==1,(tag,label,scene,method,model)
    i,c=opt[0]
    o,d=load_slot(folder,i)
    return o,d,c,read(folder/"analysis.json")[i]


def axis(d):
    x=d["raw"]
    return x,np.arange(1,len(x)+1)*DT,x[:,:3].astype(float)@AXIS


def quality(q):
    s=q['summary']
    return "behavior=%d, C=%d, severe=%d"%(s['task'],s['C'],s['invalid'])


def save(out,name,fig,note):
    fig.align_ylabels()
    fig.text(.012,.01,note,fontsize=8,color="#434948")
    fig.tight_layout(rect=(0,.045,1,.97))
    for ext in ("png","pdf"):
        target=out/(name+"."+ext)
        assert not target.exists()
        fig.savefig(target,dpi=200)
    plt.close(fig)


def pair(out,tag,label):
    fig,ax=plt.subplots(3,1,sharex=True,figsize=(9,6.6))
    legend=[]
    for j,m in enumerate(("C","C0","B1")):
        o,d,c,q=get(tag,label,"S4",m)
        t=np.arange(len(o))*.05
        r,x,s=axis(d)
        name=c.get("checkpoint",m)
        col=colors[j]
        legend.append(f"{name}: "+quality(q))
        if m!="B1":
            p=np.array([v["prob"][2] if "d" in v else np.nan for v in o])
            ax[0].plot(t,1.e3*p,label=name,color=col)
        ax[1].step(t,d["wire"].mean(1),where="post",color=col,label=name,alpha=.9,lw=1.)
        ax[2].plot(x,s,label=name,color=col,lw=1.25)
        if m=="C":
            for h in q["stops"]:
                for a in ax:
                    a.axvline(.05*h["a"],color="#73292c",ls=":",lw=1)
    level=read(ROOT/tag/"launch.json")["threshold"]
    if level is not None:
        ax[0].axhline(1000*level,color="black",ls="--",label="frozen readout")
    ax[1].legend(ncol=3,loc="upper right")
    ax[0].legend(ncol=3)
    ax[0].set_ylabel("P(protect) x 1000")
    ax[1].set_ylabel("Mean sent (rad/s)")
    ax[2].set_ylabel("Uphill COM (m)")
    ax[2].set_xlabel("Simulation time (s)")
    ax[2].set_xlim(2,30)
    fig.suptitle(f"{tag} | S4 N | {label}, {1000*c['offset']:+.2f} mm | first 30 s; dotted = applied stop")
    save(out,"01_action",fig,"   ".join(legend))


def retreat(out,tag,label,model):
    o,d,c,q=get(tag,label,"S4","C",model)
    fig,ax=plt.subplots(3,1,sharex=True,figsize=(9,6))
    r,x,s=axis(d)
    for j in range(2):
        ax[0].plot(x,(.3-r[:,5+j])*1000,color=colors[j],label=("RL","RR")[j])
        ax[0].axhline(0,color="black",lw=.8)
        ax[1].plot(x,(.3-r[:,3+j])*1000,color=colors[j],label=("FL","FR")[j])
    ax[1].axhline(0,color="black",lw=.8)
    for a in ax[:2]:
        a.legend(ncol=2)
    for h in q["stops"]:
        for when,kind,col in ((.05*h["a"],"ACK",colors[1]),(h["first_reverse"],"M3",colors[0]),
                (h["supplement_start"],"extra",colors[3]),(h["exit_s"],"clear",colors[2])):
            if when is not None:
                for a in ax:
                    a.axvline(when,color=col,ls=":",lw=1.2)
                ax[2].plot([],[],color=col,ls=":",label=kind)
    region=[i for i,b in enumerate(surface("S4")) if b[-1]=="O070"]
    ax[2].plot(x,d["tiles"][:,:2,region].sum((1,2)),label="front load",color="#343b40",lw=.55)
    ax[2].legend(ncol=5)
    ax[0].set_ylabel("Rear margin (mm)")
    ax[1].set_ylabel("Front margin (mm)")
    ax[2].set_ylabel("O070 normal (N)")
    ax[2].set_xlabel("Simulation time (s)")
    ax[2].set_xlim(5,min(x[-1],35))
    fig.suptitle(f"{tag} | {model}, S4 N | {label}, {c['offset']*1000:+.2f} mm | {q['summary']['done']}")
    save(out,"02_rear",fig,quality(q)+"   Wheel centers; positive = upstream. FL/RL: left, FR/RR: right. Original 0.5 ms samples.")


def routes(out,tag,label,model):
    fig,ax=plt.subplots(2,1,figsize=(10,6.6))
    for a,scene in zip(ax,("S5","S6")):
        o,d,c,q=get(tag,label,scene,"C",model)
        for name,x0,x1,y0,y1,m in surface(scene):
            if m=="O070":
                a.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor="#eac48b",edgecolor="none",alpha=.65))
        r,x,s=axis(d)
        a.axvline(5.60,color="black",ls="--")
        a.axhline(0,color="gray",ls=":",lw=.9)
        seen=set()
        for block,i,j in blocks(o):
            mode=0 if block in ("forward","trial","final") else 1 if block in ("M3","supplement","stage") else 2 if block in ("change","center","return") else 3
            sl=slice(max(0,i*100-1),j*100)
            a.plot(s[sl],r[sl,1],color=colors[mode],lw=1.6,alpha=.88,
                  label=("drive","reverse","maneuver","brake")[mode] if mode not in seen else None)
            seen.add(mode)
        for j,h in enumerate(q["stops"]):
            at=h["a"]*100-1
            a.scatter(s[at],r[at,1],s=36,marker="x",color="black",zorder=4)
            a.annotate(f"#{j+1} {x[at]:.2f}s",(s[at],r[at,1]),xytext=(7,9),textcoords="offset points")
        a.scatter(s[-1],r[-1,1],color="black",s=20,zorder=4)
        a.set_xlim(-2.65,max(6.2,s.max()+.12))
        y=max(.58,abs(r[:,1]).max()+.2)
        a.set_ylim(-y,y)
        a.legend(loc="lower right",ncol=len(seen),fontsize=8)
        a.set_title(f"{scene}  {q['summary']['done']} at {x[-1]:.2f} s   |   "+quality(q),fontsize=10)
        a.set_ylabel("Lateral (m)")
    a.set_xlabel("Uphill coordinate (m)")
    fig.suptitle(f"{tag} | {model} N | {label}, {c['offset']*1000:+.2f} mm | continuous COM trajectories")
    save(out,"03_routes",fig,"Orange: O070 (evaluation only). Cross: stop packet. Dot: final pose. Horizontal and lateral scales differ.")


if __name__=="__main__":
    folder,short,pt,stop,pt2,route,pt3,model=sys.argv[1:]
    out=PACK/folder
    out.mkdir(exist_ok=False)
    pair(out,short,pt)
    retreat(out,stop,pt2,model)
    routes(out,route,pt3,model)
