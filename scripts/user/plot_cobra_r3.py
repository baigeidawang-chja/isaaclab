"""Generate two small, auditable plots from sealed independent runs only."""
import os
import fcntl
import numpy as np
from cobra_r3_config import ROOT, PACK, LOCK, read, csvrows, space
from report_cobra_r3 import epochs,table


def story():
    choices=[q for q in csvrows(PACK/"pairs.csv") if q["stage"]=="Hmain" and q["road"]=="S06"]
    assert len(choices)==6
    rows=list(epochs("Hmain"))
    success=sorted(choices,key=lambda q:(q["behavior"]!="True",rows[int(q["short"])][0]["hu"] is None,abs(int(q["um"]))))[0]
    others=[q for q in choices if q!=success]
    failure=sorted(others,key=lambda q:(q["behavior"]!="False",rows[int(q["long"])][0]["margin_mm"]))[0]
    frame=[]
    for number,which in enumerate((success,failure)):
        for axis in ("short","long"):
            row,d=rows[int(which[axis])]
            for j in range(min(len(d["base"]),181)):
                if j<102:
                    continue
                active=d["active"][j]
                e=d["est"][j]
                y=d["labels"][j]
                frame.append(dict(pair=number,road=row["road"],um=row["um"],behavior=row["behavior"],
                                  j=j,seconds=.05*j,ax=float(d["rx"][j,0]),imu_yaw=float(d["rx"][j,1]),
                                  syncL=d["base"][j,38],syncR=d["base"][j,39],
                                  recover=e[1],rho=e[2],truth=y[2] if np.isfinite(y[2]) else None,
                                  M_hat=e[4]*154,M_actual=y[7]*154 if np.isfinite(y[7]) else None,
                                  p_stop=1/(1+np.exp(-d["proposal"][j,0])) if active else None,
                                  sent=d["wire"][j,0],alert=row["alert"],first_stop=row["proposal"]))
    table(PACK/"clock.csv",frame)
    return frame


def draw(frame):
    os.environ["MPLCONFIGDIR"]=str(ROOT/"cache/mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors={"S06":"#007775","L":"#bb4633"}
    fig,axes=plt.subplots(6,2,figsize=(11,10),sharex=True,sharey="row")
    titles=[("syncL","FL - RL aligned (rad/s)"),("recover","Recovery prob."),("rho","Net travel / B"),
            ("M_hat","Brake margin (mm)"),("p_stop","STOP prob."),("sent","Sent speed (rad/s)")]
    for col in range(2):
        for road,c in colors.items():
            q=[r for r in frame if r["pair"]==col and r["road"]==road]
            for ix,(key,label) in enumerate(titles):
                ax=axes[ix,col]
                time=[r["seconds"]for r in q]
                ax.plot(time,[r[key]for r in q],color=c,lw=1.5,label=road,
                        drawstyle="steps-post" if ix==5 else "default")
                if ix==2:
                    ax.plot(time,[r["truth"]for r in q],lw=1,linestyle="--",color=c)
                if ix==3:
                    points=[r for r in q if r["M_actual"] is not None]
                    ax.scatter([p["seconds"] for p in points],[p["M_actual"]for p in points],marker="X",s=45,color="black",zorder=6)
                if ix in (1,4):
                    ax.set_ylim(-.04,1.04)
                if col==0:
                    ax.set_ylabel(label,fontsize=9)
                ax.grid(alpha=.18)
                ax.spines[["right","top"]].set_visible(False)
        axes[0,col].set_title(f'H3 / grid 10 / offset {q[0]["um"]/1000:+.2f} mm',size=11)
        axes[-1,col].set_xlabel("Task time (s)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.05,1,.96))
    fig.text(.5,.017,"S06 / L, nominal. Dashed: offline COM/B. X: observed brake margin at request only. Blank: unavailable or bypass.",
             ha="center",fontsize=9)
    fig.savefig(PACK/"decision.png",dpi=180)
    plt.close(fig)
    pairs=csvrows(PACK/"pairs.csv")
    cars=csvrows(PACK/"cars.csv")
    counts=[]
    for st,road in (("Hmain","S05"),("Hmain","S06"),("Hmain","S07"),("Hnew","U55"),("Hnew","U65"),("Hcomm","S06")):
        vs=[v for v in cars if v["stage"]==st]
        group=[v for v in pairs if v["stage"]==st and v["road"]==road]
        assert len(group)==(2 if st=="Hcomm" else 6)
        counts.append(dict(grid=group[0]["grid"],stage=st,road=road,n=len(group),
            passage=sum(r["road"]==road and r["behavior"]=="True" for r in vs),
            stopped=sum(r["road"]=="L" and r["behavior"]=="True" for r in vs),
            both=sum(r["behavior"]=="True"for r in group),strict=sum(r["joint"]=="True" for r in group)))
    table(PACK/"rates.csv",counts)
    fig,ax=plt.subplots(figsize=(10,4.3))
    x=np.arange(len(counts))
    for i,(key,c) in enumerate(zip(("passage","stopped","both","strict"),("#007775","#bb4633","#334562","#82789d"))):
        h=[p[key]/p["n"] for p in counts]
        bars=ax.bar(x+(i-1.5)*.205,h,color=c,width=.18,label=key)
        ax.bar_label(bars,[str(p[key])+"/"+str(p["n"]) for p in counts],fontsize=8,padding=2)
    ax.set_xticks(x,["S05","S06","S07","U55","U65","S06 + comm"])
    ax.axvline(2.5,color="0.5",ls=":")
    ax.axvline(4.5,color="0.5",ls=":")
    ax.set_ylabel("Fraction of matched origins")
    ax.set_ylim(0,1.15)
    ax.set_title("H3: trained lengths (grid 10)  |  held lengths (grid 8)  |  +10 ms / phase 0.25")
    ax.legend(loc="lower center",ncol=4,bbox_to_anchor=(.5,-.28),frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PACK/"outcomes.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    with LOCK.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        space(16<<20,kind="close")
        assert not read(ROOT/"state.json")["closed"] and (ROOT/"reload.json").is_file()
        draw(story())
