"""Figures for the developer review. Curves use unfiltered control intervals."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

COLORS=dict(B0="#546678",B1="#007269",B2="#c24c1c",A1="#1c68ad",A2="#9d3281",A3="#b48214")
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})


def finish(fig,root,name):
    for ax in fig.axes:
        ax.grid(alpha=.19)
        ax.set_axisbelow(True)
    fig.savefig(root/(name+".png"),dpi=300)
    fig.savefig(root/(name+".pdf"))
    plt.close(fig)


def plot(root):
    data=root/"analysis"
    dest=root/"figures"
    dest.mkdir(exist_ok=True)
    read=lambda name: pd.read_csv(data/(name+".csv"))
    results=read("conditions")
    for v, modes, name, title in [
        ("V2",["B1","A1","A2","A3"],"01_actions","V2    |    Open-loop ratio interventions on navigation"),
        ("V2",["B0","B1","B2"],"02_navigation","V2    |    Progress feedback and encoder hysteresis"),
        ("V1",["B0","B1","B2"],"03_low_speed","V1    |    Low-speed patrol")]:
        fig,axs=plt.subplots(3,2,figsize=(11,7.8),layout="constrained")
        fig.suptitle(title+"    /    8% grade",weight="bold")
        for j,m in enumerate(["dry","oil"]):
            for i,c in enumerate(modes):
                d=read(f"{v}-{c}-{m}")
                if i==0:
                    for row in (0,1):
                        axs[row,j].step(d.t,d.ref,where="post",color="#24272a",ls=":",lw=1.6,label="Task")
                style=dict(label=c,color=COLORS[c],lw=1.45,ls=["-","--","-.",":"][i])
                axs[0,j].step(d.t,d.v,where="post",**style)
                axs[1,j].plot(d.t+.05,d.actual,**style)
                axs[2,j].plot(d.t+.05,d.eligible_loss,**style)
            for i,label in enumerate(["Command (m/s)","COM progress (m/s)","Deficit (m)"]):
                ax=axs[i,j]
                ax.set_xlim((14,30) if v=="V2" else (0,30))
                if j==0:
                    ax.set_ylabel(label)
            axs[0,j].set_title(["Dry","Low-traction strip"][j])
            axs[2,j].set_xlabel("Time since formal start (s)")
        axs[0,1].legend(loc="upper left",bbox_to_anchor=(1.01,1))
        finish(fig,dest,name)

    fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    for j,m in enumerate(["dry","oil"]):
        df=results[results.medium==m]
        for _,row in df.iterrows():
            x=row.deficit30_m
            axs[j].barh(row.id.rsplit("-",1)[0],x,color=COLORS[row["mode"]])
        for bar,(_,row) in zip(axs[j].patches,df.iterrows()):
            axs[j].text(bar.get_width()+df.deficit30_m.max()*.02,bar.get_y()+.4,
                f"{bar.get_width():.3f}   /   {row.exit_s:.2f} s"+("" if row.contact_ok else " *"),va="center",fontsize=9)
        axs[j].set_xlim(0,df.deficit30_m.max()*1.55)
        axs[j].invert_yaxis()
        axs[j].set_title(["Dry","Low-traction strip"][j])
        axs[j].set_xlabel("0-30 s eligible shortfall (m)   /   Exit (s)")
    fig.suptitle("Original task demand    |    * full-run contact gate failed",weight="bold")
    finish(fig,dest,"04_comparison")
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for name,color in zip(("V1-D","V1-O","V2-D","V2-O"),COLORS.values()):
        f=read(name+"_consistency")
        axs[0].plot(f.t,f.single,color=color,lw=2,label=name)
        axs[0].plot(f.t,f.parallel,color="white",ls="--",lw=.8)
        axs[1].plot(f.t,f.error_mm*1e12,color=color,lw=.9)
    axs[0].legend()
    axs[0].set_ylabel("Along-slope COM (m)")
    axs[1].set_ylabel("Parallel minus single ($10^{-15}$ m)")
    for ax in axs:
        ax.set_xlabel("Time (s)")
    fig.suptitle("B0    |    Historical single (solid) and batched replay (white dashes)",weight="bold")
    finish(fig,dest,"05_consistency")

    b=read("benchmark")
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),layout="constrained")
    for ax,col,label in zip(axs,["steps_s","samples_s","gpu_used_mib"],
            ["Vector steps/s","Transitions/s","Whole GPU used (MiB)"]):
        bars=ax.bar(b.n.astype(str),b[col],color="#147a76")
        ax.bar_label(bars,fmt="%.1f",size=9)
        ax.set_ylim(0,1.18*b[col].max())
        ax.set_title(label)
        ax.set_xlabel("Parallel environments")
    fig.suptitle("RTX 4060    |    80 measured control intervals per size",weight="bold")
    finish(fig,dest,"06_throughput")

    u=read("learning")
    fig,axs=plt.subplots(2,3,figsize=(11,6),layout="constrained")
    for ax,col,label in zip(axs.flat,["reward","action","policy_loss","value_loss","entropy_loss","delta_pi"],
            ["Mean reward / step","Mean action","Policy loss","Value loss","Entropy term","Actor parameter change (L2)"]):
        ax.plot([1,2,3],u[col],"o-",color="#025a7a")
        ax.set_xticks([1,2,3])
        ax.set_title(label)
        ax.set_xlabel("PPO update")
    fig.suptitle("MLP-PPO    |    Three consecutive rollouts, different task phases",weight="bold")
    finish(fig,dest,"07_training")
    f=read("play_curves")
    fig,axs=plt.subplots(3,2,figsize=(11,7),layout="constrained")
    for j,v in enumerate(["V1","V2"]):
        for medium,color,style in [("dry","#17677d","-"),("oil","#ca4b18","--")]:
            sub=f[(f.demand==v)&(f.ground==medium)]
            for ax,y in zip(axs[:,j],[sub.action,sub.v,sub.dx/.05]):
                ax.plot(sub.t,y,color=color,ls=style,label=medium,lw=1.1)
        for ax in axs[1:,j]:
            ax.step(sub.t,sub.ref,color="black",where="post",ls=":",label="Task")
        axs[0,j].set_title(v)
        axs[2,j].set_xlabel("Interval start (s)")
    for ax,label in zip(axs[:,0],["Policy ratio","Command (m/s)","COM progress (m/s)"]):
        ax.set_ylabel(label)
    axs[1,1].legend(loc="upper left",bbox_to_anchor=(1,1))
    fig.suptitle("Reloaded policy    |    Deterministic 30 s developer replay",weight="bold")
    finish(fig,dest,"08_replay")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    plot(p.parse_args().root)
