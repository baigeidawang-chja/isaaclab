"""4E-1R publication panels. All times are post-settling physical seconds."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_cobra_coordination import WHEELS

plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
                     "pdf.fonttype":42,"axes.axisbelow":True,"legend.frameon":False})
COLORS=["#1d253d","#088575","#ca5125","#7758a9","#247cb1","#cb3782","#908239"]
W=["FL","FR","RL","RR"]


def figures(root,preview):
    a=root/"analysis"
    dest=root/("preview" if preview else "figures")
    dest.mkdir(exist_ok=True)
    f=pd.read_csv(a/"conditions.csv").set_index("id")
    mats=[m for m in ["O070","D","O080","O075"] if m+"-B1" in f.index]
    def trace(m,b):
        key=m+"-"+b
        return pd.read_csv(a/f.loc[key,"stage"]/(key+".csv"))
    def finish(fig,name,title):
        fig.suptitle(title,fontsize=13,fontweight="bold",y=.99)
        for ax in fig.axes:
            ax.grid(True,alpha=.22,linewidth=.6)
        fig.tight_layout(rect=(0,.03,1,.965),h_pad=1.1)
        fig.text(.01,.008,"4E-1R    |    8% grade    |    seed 42    |    one development trajectory per condition    |    0.5 ms physics, 50 ms control    |    gaps = unavailable",fontsize=8)
        for ext in ["png","pdf"]:
            fig.savefig(dest/(name+"."+ext),dpi=270,bbox_inches="tight")
        plt.close(fig)
    def series(ax,m,methods,key,style="line"):
        for j,b in enumerate(methods):
            if m+"-"+b not in f.index:
                continue
            d=trace(m,b)
            y=d[key]
            ax.plot(d.t+d.duration,y,color=COLORS[j],lw=1.35,ls=["-","--","-.",":"][j%4],label=b)
        ax.set_title(m,loc="left",weight="bold")
        ax.set_xlabel("Time (s)")
        ax.axvline(7.45,ls=":",color="0.5",lw=.8)
    methods=["B1","F4-N","U0","U1"] if preview else ["B1","F4-N","U0","H4-N","H2-N","S4-N"]
    for j,label,title in [(1,"pos","Along-grade progress and the wheel-center exit"),(4,"y","Lateral displacement on the finite test deck")]:
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        for ax,m in zip(axes.flat,mats):
            series(ax,m,methods,label)
            if j==1:
                ax.set_ylabel("COM grade coordinate (m)")
                ax.axhspan(.3,2.3,color="#dae5ec",alpha=.45)
                ax.axhline(2.3,color="0.4",ls="--",lw=.8)
                for k,b in enumerate(methods):
                    if m+"-"+b not in f.index: continue
                    r=f.loc[m+"-"+b]
                    if pd.notna(r.exit_s):
                        ax.scatter(r.exit_s,2.30,marker="^",s=35,edgecolors="white",linewidths=.35,zorder=3,color=COLORS[k])
            else:
                ax.set_ylabel("COM lateral Y (m)")
                if m in ("O075","O070"):
                    ax.axhline(1.8,ls="--",color="0.4")
                    ax.axhline(-1.8,ls="--",color="0.4")
        axes[0,0].legend(loc="best" if j==1 else "upper right",ncol=2,
                         bbox_to_anchor=(1.,.94),frameon=True,framealpha=.96)
        finish(fig,"0"+str(j)+"_"+label,title+("   |   triangles: all wheels out" if j==1 else "   |   dashed limits at +/-1.8 m"))
    fig,ax=plt.subplots(figsize=(11,8))
    subset=f[f.medium=="O070"].copy().iloc[::-1]
    for j,(_,r) in enumerate(subset.iterrows()):
        if pd.notna(r.first_front_s):
            ax.plot([r.first_front_s,r.first_rear_s],[j,j],lw=6,color="#c6ded5",solid_capstyle="butt")
        for x,sym,col,title in [(r.first_front_s,"|",COLORS[0],"First front"),(r.first_rear_s,"|",COLORS[2],"First rear"),
                                 (r.first_packet_s,"o",COLORS[4],"Different T=11"),(r.effect_s,"x",COLORS[3],"Target and torque")]:
            if pd.notna(x):
                ax.scatter(x,j,color=col,marker=sym,s=60,zorder=5)
    for s,c,l in [("|",0,"First front"),("|",2,"First rear"),("o",4,"Different T=11"),("x",3,"Target and torque")]:
        ax.scatter([],[],marker=s,color=COLORS[c],label=l,s=60)
    ax.set_yticks(range(len(subset)),subset.method)
    for t in [5.75,7.45]:
        ax.axvline(t,ls=":",color="0.4")
    ax.set_xlabel("Time (s)   |   dotted lines: 5.75 and 7.45 s permissions, diagnostic branches only")
    ax.set_ylim(-1,len(subset)+1)
    ax.legend(ncol=4,loc="upper center",frameon=True,framealpha=1)
    finish(fig,"02_timing","O070   |   actual entry window vs first different command and wheel response relative to B1")
    branches=["F-E4","T-E4"] if preview else ["F-E4","T-E4","H4-N"]
    fig,axes=plt.subplots(4,len(branches),figsize=(12,9))
    for j,b in enumerate(branches):
        d=trace("O070",b)
        for i,w in enumerate(WHEELS):
            ax=axes[i,j]
            ax.step(d.t,d[w+"_sent"],where="post",lw=1.2,color=COLORS[0],label="T=11 target")
            ax.plot(d.t+d.duration,d[w+"_omega"],color=COLORS[2],lw=1,label="Actual")
            ax.set(xlim=(5,12),ylabel=W[i]+" (rad/s)")
            ax.axvline(7.45,color=".4",ls=":")
            if not i:
                ax.set_title(b)
            if i==3:
                ax.set_xlabel("Time (s)")
    axes[0,0].legend(loc="best")
    finish(fig,"03_wheels","O070   |   per-wheel speed command and response at control boundaries")
    fig,axes=plt.subplots(2,1,figsize=(10,7))
    for ax,m in zip(axes,["D","O080"]):
        for i,b in enumerate(methods):
            if m+"-"+b not in f.index: continue
            r=f.loc[m+"-"+b]
            if pd.isna(r.exit_s):
                continue
            d=trace(m,b)
            sub=d[d.t>=r.exit_s]
            ax.plot(sub.t+sub.duration-r.exit_s,sub.actual,color=COLORS[i],ls=["-","--","-.",":"][i%4],label=b)
            if pd.notna(r.post_exit_confirm_s):
                ax.scatter(r.post_exit_confirm_s-r.exit_s,.20,color=COLORS[i],s=28,zorder=5)
        ax.set(title=m,xlabel="Time after all-wheel exit (s)",ylabel="Progress (m/s)")
        ax.axhspan(.19,.21,color="#cbebd8",alpha=.5)
        ax.legend(ncol=3)
    finish(fig,"05_recovery","Exit-aligned speed of passing branches   |   markers: 1 s inside 0.19-0.21 m/s")
    fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True)
    dry=f[f.medium=="D"].copy()
    for ax,col,label in zip(axes,["exit_s","deficit30_m","withheld_m"],["Exit time (s)","30 s deficit (m)","Withheld (m)"]):
        ax.bar(dry.method,dry[col],color=[COLORS[1] if ok else COLORS[0] for ok in dry.qualified])
        ax.set_ylabel(label)
    axes[-1].tick_params(axis="x",rotation=60)
    for ax in axes[1:]:
        ax.set_yscale("symlog",linthresh=.015)
    finish(fig,"06_dry","Dry cost   |   green: qualified, navy: audit limited, blank exit bar: no exit")
    if preview:
        return
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for j,model in enumerate(["H4","H2","S4"]):
        df=pd.read_csv(root/("train_"+model)/"updates.csv")
        for ax,col,title in zip(axes.flat,["reward","action","param_delta","grad"],["Mean active reward","Mean sampled ratio","Actor parameter change (L2)","Mean gradient norm"]):
            ax.plot(df["update"],df[col],marker=".",lw=1,color=COLORS[j],label=model)
            ax.set(ylabel=title,xlabel="PPO update")
    axes[0,0].legend()
    finish(fig,"07_learning","Three fixed-budget window policies   |   development training only")
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for (ax,diff),methods in zip(axes,[["H4-N","H4-N1","H4-N2","H4-NS"],["H4-L4","H4-E1","H4-E2","H4-E4"]]):
        series(ax,"O070",methods,"pos")
        ax.set(xlim=(3,18),ylabel="COM grade coordinate (m)")
        ax.legend(ncol=2,loc="best")
        ref=trace("O070",methods[0])
        diff.axhline(0,color=COLORS[0],lw=.7)
        for j,method in enumerate(methods[1:],1):
            d=trace("O070",method)
            np.testing.assert_array_equal(d.t,ref.t)
            diff.plot(d.t+d.duration,(d.pos-ref.pos)*1000,color=COLORS[j],
                      ls=["-","--","-.",":"][j],lw=1.2,label=method)
        diff.axvline(7.45,ls=":",color="0.5",lw=.8)
        diff.set(xlim=(3,18),xlabel="Time (s)",ylabel="Difference (mm)")
        diff.set_title("Grade coordinate minus "+methods[0],loc="left",weight="bold")
    finish(fig,"08_projections","Same H4 weights   |   O070 entry detail, independent closed loops")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--preview",action="store_true")
    args=p.parse_args()
    figures(args.root,args.preview)
