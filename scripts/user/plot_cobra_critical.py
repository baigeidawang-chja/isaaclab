"""4E-0 review figures. No policy inputs or state changes."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from run_cobra_critical import SPEC, read, ORDER
from analyze_cobra_critical import WHEELS


MODES = ["H", "B1", "R", "W"]
MEDIA = list(SPEC["materials"])
COLORS = ["#606d7a", "#006d77", "#c94422", "#7849a6"]
STYLES = ["-", "--", "-.", ":"]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})


def finish(fig,dest,stem):
    fig.savefig(dest/(stem+".png"),dpi=300)
    fig.savefig(dest/(stem+".pdf"))
    plt.close(fig)


def grid(ax, switch):
    ax.grid(alpha=.20)
    ax.set_axisbelow(True)
    ax.axvline(switch,color="#263544",ls=":",lw=1.1)


def plot(root,through):
    out=root/"analysis"
    dest=root/"figures"
    dest.mkdir(exist_ok=True)
    frame=pd.read_csv(out/"conditions.csv").set_index("id")
    media=list(frame.medium.unique())
    switch=read(root/"clock.json")["t_star"]
    data={}
    for b in ORDER[:ORDER.index(through)+1]:
        for key in SPEC["order"][b]:
            data[key]=pd.read_csv(out/(key+".csv"))
    fig,ax=plt.subplots(figsize=(11,1.3*len(media)+1.75),layout="constrained")
    ax.set(xlim=(-.5,3.5),ylim=(len(media)-.5,-.5))
    ax.set_xticks(range(4),["H  |  low demand","B1  |  navigation","R  |  rate limit","W  |  wait + rate limit"])
    ax.set_yticks(range(len(media)),media)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=7)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i,m in enumerate(media):
        for j,b in enumerate(MODES):
            r=frame.loc[m+"-"+b]
            passed=pd.notna(r.exit_s)
            restored=pd.notna(r.recovery_confirm_s)
            color=("#d6ede5" if restored or b=="H" else "#fff0c7") if passed else "#f9dcd5"
            ax.add_patch(Rectangle((j-.49,i-.47),.98,.94,color=color))
            label=f"Exit {r.exit_s:.4f} s" if passed else "No exit by 75 s"
            if r.outcome=="edge_limited":
                label=f"Deck limit {r.end_s:.3f} s"
                color="#f8e8d2"
            ax.text(j,i-.22,label,ha="center",va="center",weight="bold",fontsize=11)
            ax.text(j,i,"H: no step" if j==0 else (f"Speed confirmed {r.recovery_confirm_s:.2f} s" if restored
                    else "Speed not confirmed"),ha="center",va="center",fontsize=9)
            ax.text(j,i+.23,"Partial window only" if not r.geometry_ok else
                    "Contact passed" if r.contact_ok else "Contact limited",ha="center",va="center",
                    color="#144434" if r.contact_ok else "#9b3717")
    fig.suptitle("4E-0    |    Passage and first 1 s at 0.20 +/- 0.01 m/s after demand change",weight="bold")
    ax.set_xlabel("Time since settled start   /   Contact uses full effective window   /   One development run per cell")
    finish(fig,dest,"01_passage")

    n=len(media)
    fig,axes=plt.subplots(n,2,figsize=(11,2.3*n+1.1),squeeze=False,layout="constrained")
    for i,m in enumerate(media):
        for j,b in enumerate(MODES):
            r=data[m+"-"+b]
            style=dict(label=b,color=COLORS[j],ls=STYLES[j],lw=1.55)
            axes[i,0].step(r.t,r.v,where="post",**style)
            axes[i,1].plot(r.t+r.dt,r.actual,**style)
        for ax in axes[i]:
            grid(ax,switch)
            ax.step(r.t,r.ref,where="post",color="#1b2631",lw=.9,alpha=.7,label="Task (B1/R/W)")
        axes[i,0].set_xlim(switch-1,switch+3.6)
        axes[i,0].set_ylabel(m+"   (m/s)")
        axes[i,1].set_xlim(2,max(frame[frame.medium==m].end_s)+.2)
        axes[i,1].set_ylim(min(-.045,axes[i,1].get_ylim()[0]),max(.245,axes[i,1].get_ylim()[1]))
    axes[0,0].set_title("Sent speed before quantization    /    step detail")
    axes[0,1].set_title("Along-slope COM progress    /    full motion")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    axes[0,1].legend(loc="upper left",bbox_to_anchor=(1.01,1))
    fig.suptitle(f"4E-0   |   Original demand change at {switch:.2f} s   |   H stays at 0.10 m/s",weight="bold")
    finish(fig,dest,"02_commands")

    fig,axes=plt.subplots(n,2,figsize=(11,2.3*n+1),squeeze=False,layout="constrained")
    for i,m in enumerate(media):
        for j,b in enumerate(MODES):
            r=data[m+"-"+b]
            for a,wheels in enumerate((WHEELS[:2], WHEELS[2:])):
                w=r[[w+"_omega" for w in wheels]].mean(axis=1)
                axes[i,a].plot(r.t+r.dt,w,label=b,color=COLORS[j],ls=STYLES[j],lw=1.4)
                axes[i,a].set_xlim(5,12)
                if a==0:
                    axes[i,a].set_ylabel(m+"   (rad/s)")
        for ax in axes[i]:
            grid(ax,switch)
    axes[0,0].set_title("Front axle")
    axes[0,1].set_title("Rear axle")
    axes[0,1].legend(loc="upper left",bbox_to_anchor=(1.01,1))
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle("4E-0    |    Actual wheel speeds   /   left-right mean at 50 ms endpoints",weight="bold")
    finish(fig,dest,"03_axles")

    fig,axes=plt.subplots(n,2,figsize=(11,2.35*n+1),squeeze=False,layout="constrained")
    for i,m in enumerate(media):
        for j,b in enumerate(MODES):
            r=data[m+"-"+b]
            for a,ax in enumerate(axes[i]):
                if a==0:
                    for l,w in enumerate(["front_left","rear_left"]):
                        if j==0:
                            ax.plot(r.t+r.dt,(r[w+"_s"]-.3)*1000,label=["FL","RL"][l],
                                    color=["#287ba0","#bf681f"][l],lw=1.4)
                    ax.set_xlim(5.3,switch)
                    ax.set_ylim(-230,210)
                    ax.set_ylabel(m+"   (mm)")
                else:
                    ax.plot(r.t+r.dt,(r[["rear_left_s","rear_right_s"]].min(axis=1)-.3)*1000,
                            label=b,color=COLORS[j],ls=STYLES[j],lw=1.5)
                    ax.set_xlim(6.9,9.3)
                    ax.set_ylim(-55,420)
        for ax in axes[i]:
            grid(ax,switch)
            ax.axhline(0,color="black",lw=.8)
    axes[0,0].set_title("Before step   /   H front and rear on left side")
    axes[0,1].set_title("At step   /   trailing rear center")
    axes[0,0].legend(loc="upper left")
    axes[0,1].legend(loc="upper left",bbox_to_anchor=(1.01,1))
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle("4E-0    |    Along-slope wheel center distance from entry (+ inside)",weight="bold")
    finish(fig,dest,"04_entry")

    fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout="constrained")
    for j,m in enumerate(media):
        r=data[m+"-B1"]
        enc=r[[w+"_encoder_rad_s" for w in WHEELS]].values
        axle=enc[:,:2].mean(axis=1)-enc[:,2:].mean(axis=1)
        for ax,y in zip(axes.flat,(axle,r.imu_ax,r.imu_yaw,r.nav)):
            mask=(r.t>=5.1)&(r.t<=switch+1e-10)
            ax.plot(r.t[mask],y[mask],color=COLORS[j],ls=STYLES[j],label=m,marker=".",ms=4,lw=1.2)
    for ax,y in zip(axes.flat,("Front minus rear (rad/s)","IMU specific force (m/s²)",
                                "IMU yaw rate (rad/s)","Navigation speed (m/s)")):
        grid(ax,switch)
        ax.set_ylabel(y)
        ax.set_xlabel("Decision time (s)")
    axes[0,1].legend(bbox_to_anchor=(1.02,1),loc="upper left")
    fig.suptitle("4E-0    |    Received B1 observations up to the first intervention decision",weight="bold")
    finish(fig,dest,"05_received")

    fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout="constrained")
    for ax,m in zip(axes.flat,media):
        for j,b in enumerate(MODES):
            r=data[m+"-"+b]
            style=dict(label=b,color=COLORS[j],ls=STYLES[j],lw=1.45)
            x=r.pos
            ax.plot(x,r.lateral,**style)
            if frame.loc[m+"-"+b,"outcome"]=="edge_limited":
                ax.scatter(x.iat[-1],r.lateral.iat[-1],marker="x",color=COLORS[j],zorder=10)
        ax.set_title(m)
        ax.grid(alpha=.17)
        ax.set_xlabel("Along-slope COM (m)")
        ax.set_ylabel("Lateral COM (m)")
        xmax=max(.65,ax.get_xlim()[1])
        ax.set_xlim(-.12,xmax)
        ax.axvspan(.30,2.30,color="#c1cdd8",alpha=.33)
        if frame[frame.medium==m].max_abs_y_m.max()>1.6:
            ax.set_ylim(-2.07,2.07)
            for edge in (-2.,2.):
                ax.axhline(edge,color="#262f38",lw=1.)
                ax.axhline(edge*.9,color="#69554a",ls=":",lw=.9)
    axes[0,1].legend(loc="upper left",bbox_to_anchor=(1.01,1))
    fig.suptitle("COM paths    |    Shading: middle tile    /    x: last valid sample before deck limit",weight="bold")
    finish(fig,dest,"06_paths")

    rows=[m+"-H" for m in media if m in ("O075","O070")]
    if not rows or not all("rear_left_strip_N" in data[name] for name in rows):
        return
    fig,axes=plt.subplots(len(rows)*2,2,figsize=(11,4*len(rows)+1),layout="constrained")
    for i,name in enumerate(rows):
        r=data[name]
        for j,label in enumerate(("rear_left","rear_right")):
            ax=axes[2*i,j]
            time=r.t+r.dt
            ax.plot(time,1000*(r[label+"_s"]-.30),lw=1,color="#126277")
            ax.set_ylim(-55,205)
            ax.axhline(0,lw=.8,color="black")
            ax.set_title(name+"    |    "+label.replace("_"," "))
            ax.set_ylabel("From entry (mm)")
            ax=axes[2*i+1,j]
            ax.plot(time,r[label+"_strip_N"],lw=1,label="Middle",color="#006d77")
            ax.plot(time,r[label+"_approach_N"],lw=1,label="Upstream",color="#b74112")
            ax.set_ylabel("Mean normal Z (N)")
            ax.set_xlabel("Time since formal start (s)")
            for a in axes[2*i:2*i+2,j]:
                a.set_xlim(6.85,time.max())
                grid(a,switch)
    axes[1,1].legend(loc="upper left",bbox_to_anchor=(1,1))
    fig.suptitle("Rear centers and PhysX contact by tile    |    End position and 50 ms mean load",weight="bold")
    finish(fig,dest,"07_support")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--through",choices=ORDER[1:],default="O070")
    args=parser.parse_args()
    plot(args.root,args.through)
