"""4F-0 development figures. Evaluate on raw samples; never use display reductions for acceptance."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_cobra_risk import TANGENT, WHEELS, SPEC, DT

INK, GOOD, BAD, ALT, GRAY = "#203b5e", "#00785d", "#bc412d", "#754f9b", "#627480"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.alpha":.22,"axes.axisbelow":True,
                     "legend.frameon":False,"axes.titlelocation":"left","axes.titleweight":"bold",
                     "pdf.fonttype":42,"path.simplify":False})


def export(fig,root,name,title):
    path=root/"figures"
    path.mkdir(exist_ok=True)
    fig.suptitle("4F-0   /   "+title,fontsize=14,color=INK,weight="bold")
    fig.tight_layout(rect=(.01,.04,.995,1))
    fig.text(.02,.015,"Cobra Flex    |    8% grade    |    0.5 ms physics, 1 ms servo, 50 ms decisions    |    deterministic development data; contact limits apply",color=GRAY,fontsize=8)
    for suffix in ("png","pdf"):
        fig.savefig(path/(name+"."+suffix),dpi=240)
    plt.close(fig)


def grid(root,brakes):
    fig,ax=plt.subplots(3,1,sharex=True,figsize=(11,8))
    s=brakes.send_s
    colors=np.where(brakes.physical_stop,GOOD,np.where(brakes.dmin_mm>0,INK,BAD))
    ax[0].axhline(0,color=BAD,ls=":")
    ax[0].bar(s,brakes.dmin_mm,width=.034,color=colors)
    ax[0].set_ylabel("Min. rear clearance (mm)")
    ax[0].set_title("Green: held with clearance     /     Navy: hold interrupted     /     Red: crossed")
    ax[1].scatter(s,brakes.confirm_s-s,marker="D",s=17,c=colors,label="First confirmation")
    ax[1].scatter(s,brakes.hold_exit_s-s,marker="x",s=25,color=BAD,label="First interruption")
    ax[1].axhline(4,color=GRAY,ls=":",label="2 s left to observe")
    ax[1].set_ylabel("Time from send (s)")
    ax[1].legend(loc="upper center",bbox_to_anchor=(.5,1.18),ncol=3)
    ax[2].bar(s,brakes.hold_breaks,width=.034,color=colors)
    ax[2].set_ylabel("Hold exits (events)")
    ax[2].set_xticks(s)
    ax[2].set_xticklabels([f"{t:.2f}" for t in s],rotation=55)
    ax[2].set_xlabel("Scheduled zero-packet time (s)   /   No autonomous decision")
    for t in s[brakes.physical_stop]:
        ax[2].scatter(t,0,c=GOOD,s=48,marker="o",clip_on=False,zorder=5)
    export(fig,root,"01_brake_grid","O070  |  29 clock interventions, observed to send + 6 s")


def raw(root,key,stage):
    x=np.load(root/"analysis"/stage/(key+".npy"),mmap_mode="r")
    t=(np.arange(len(x))+1)*DT
    return t,x,pd.read_csv(root/stage/(key+".csv"))


def physical(root,b):
    # Illustrative adjacent pair, not used for choosing actions or training.
    g=b[b.physical_stop].iloc[0]
    prev=b[b.send_s<g.send_s].iloc[-1]
    fig,axes=plt.subplots(4,2,figsize=(11,8),sharex="col")
    for col,r in enumerate((prev,g)):
        t,x,d=raw(root,r.id,r.stage)
        for j,w in enumerate(WHEELS):
            a=axes[j,col]
            a.step(d.t,d[w+"_sent"],where="post",ls="--",lw=1.3,color=GRAY,label="Packet")
            a.plot(t,x[:,23+j],ls=":",lw=1.6,color=ALT,label="Ramp")
            a.plot(t,x[:,11+j],lw=.8,color=INK,label="Measured")
            a.axvline(r.send_s,color=BAD,lw=.8)
            a.axvline(r.confirm_s,color=GOOD,lw=.9)
            a.axhspan(-.2,.2,color=GOOD,alpha=.08)
            a.set_xlim(r.send_s-.25,r.send_s+6)
            a.set_ylabel(("FL","FR","RL","RR")[j]+" (rad/s)")
            if j==0:
                a.set_title(f"{r.id}   /   {r.send_s:.2f} s send   /   {r.hold_status}")
            if j==3:
                a.set_xlabel("Task time (s)")
        axes[0,col].legend(ncol=3,fontsize=8,loc="upper right")
    export(fig,root,"02_wheels","O070  |  red: scheduled send; green: first stop confirmation")
    fig,ax=plt.subplots(3,1,figsize=(10,8))
    for r,c in ((prev,INK),(g,GOOD)):
        t,x,_=raw(root,r.id,r.stage)
        rel=t-r.send_s
        pos=x[:,:3].astype(float)@TANGENT
        v=x[:,7:10].astype(float)@TANGENT
        a,b0=round(r.send_s/DT)-1,round(r.confirm_s/DT)-1
        ax[0].plot(rel,v*1000,lw=.8,c=c,label=r.id+"  "+r.hold_status)
        ax[1].plot(rel[a:],(pos[a:]-pos[a])*1000,lw=1.1,c=c)
        ax[2].plot(rel[b0:],(pos[b0:]-pos[b0])*1000,lw=1.1,c=c)
        for panel in ax:
            panel.axvline(rel[b0],ls="--",c=c,lw=.85)
            panel.set_xlim(-.1,6.03)
    ax[0].legend(loc="upper right")
    ax[0].set_ylabel("Uphill speed (mm/s)")
    ax[1].set_ylabel("From send (mm)")
    ax[2].set_ylabel("From confirmation (mm)")
    ax[2].set_xlabel("Time after zero packet (s)   /   dashed lines: first stop confirmation")
    export(fig,root,"03_drift","O070  |  continuous zero command does not lock position")


def distinguish(root,g):
    out=root/"analysis"
    fig,ax=plt.subplots(3,1,figsize=(10,7),sharex=True)
    ticks=g[g.physical_stop].send_s.values-.05
    for m,c in [("D",GRAY),("O080",INK)]:
        z=pd.read_csv(out/f"difference_{m}.csv")
        z=z[z.t.between(5.44,7.36)]
        for i,k in enumerate(["raw_encoder_rad_s","raw_ax","raw_yaw"]):
            ax[i].plot(z.t,z[k],c=c,marker=".",lw=1.1,label="O070 vs "+m)
    for a,k,level in zip(ax,["Max |Δω| (rad/s)","|Δ specific force| (m/s²)","|Δ yaw rate| (rad/s)"],[2*np.pi/600,*SPEC["imu_tolerance"]]):
        for tick in ticks:
            a.axvline(tick,color=GOOD,lw=.95,ls="--")
        a.axhline(level,color=BAD,lw=.95,ls=":")
        a.set_ylabel(k)
        a.set_xlim(5.45,7.35)
        a.autoscale(enable=True,axis="y")
    ax[0].legend(ncol=2,loc="upper left")
    ax[2].set_xlabel("Task time (s)   /   green: one decision tick before a held stop; red: one code or IMU tolerance")
    export(fig,root,"04_visibility","B1  |  paired received samples, not a single-vehicle detector")


def timeline(root,methods):
    focus=methods[(methods.medium=="O070")&~methods.method.isin(["H0","B0"])]
    order=["B1","R1","RH","S","H","H-Z"]
    df=focus.set_index("method").loc[order]
    fig,(ax,detail)=plt.subplots(2,1,figsize=(11,8),gridspec_kw={"height_ratios":[3,2]})
    events=[("first_center_s","First front",INK,"o"),("rear_center_s","First rear",BAD,"o"),
            ("first_request_s","Decision",ALT,"^"),("send_s","Send",GRAY,"s"),
            ("effect_s","Ramp + torque","#c07a00","x"),("confirm_s","Confirmed",GOOD,"D")]
    ticks=np.arange(len(df))
    for i,(field,label,c,marker) in enumerate(events):
        ax.scatter(df[field],ticks+(i-2.5)*.098,marker=marker,label=label,color=c,s=37,zorder=6)
    ax.set_yticks(ticks,order)
    ax.set_ylim(len(df)-.5,-.5)
    ax.axvline(7.45,c=GRAY,ls=":",lw=1)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.0),ncol=6,fontsize=9)
    ax.set_xlabel("Task time (s)    /    dotted: demand step; missing symbol: event not observed")
    fired=methods[methods.send_s.notna()]
    y=np.arange(len(fired))
    for field,label,c,marker in (events[2],events[3],events[4],("slower_than_reference_s","Lower speed vs paired",INK,"+")):
        detail.scatter((fired[field]-fired.send_s)*1000,y,label=label,c=c,marker=marker,s=42)
    detail.set_yticks(y,fired.id)
    detail.invert_yaxis()
    # Separate a 0.5 ms physical response from a 50 ms queued decision.
    detail.set_xscale("symlog",linthresh=.5)
    detail.set_xlim(-90,13)
    detail.set_xticks([-50,-10,-1,0,.5,1,10],["-50","-10","-1","0","0.5","1","10"])
    detail.legend(loc="lower center",bbox_to_anchor=(.5,1.),ncol=4,fontsize=9)
    detail.set_xlabel("All triggered cases: time from first zero packet (ms, symmetric log scale)")
    export(fig,root,"05_timing","O070  |  own wheel geometry vs actual decisions (top)")


def normal(root,methods):
    fig,axes=plt.subplots(4,2,figsize=(12,9),sharex="col")
    for j,m in enumerate(["D","O080"]):
        col=axes[:,j]
        col[0].set_title(m+"   /   paired navigation trajectory")
        for label,c in [("B1",GRAY),("S",ALT),("RH","#ad6900"),("H-Z",BAD),("H",GOOD),("R1",INK)]:
            r=methods[methods.id==m+"-"+label].iloc[0]
            t,x,d=raw(root,r.id,r.stage)
            n=len(x)//100
            if label=="B1":
                col[0].plot(d.t,d.score,color=INK)
                col[0].axhline(SPEC["threshold_rad_s"],c=BAD,ls="--")
            if label in ("H","S"):
                col[1].plot(d.t,d.prob*100,color=c,label=label)
            if label!="B1":
                where=["H","S","H-Z","RH","R1"].index(label)
                col[2].hlines(where,0,r.end_s,color=GRAY,alpha=.45)
                col[2].scatter(d.t[d.request==1],np.full(int(d.request.sum()),where),s=50,color=BAD,marker="x",zorder=4)
                col[2].scatter(d.t[d.applied==1],np.full(int(d.applied.sum()),where),s=4,color=INK)
            col[3].plot(d.t[:n]+.05,d.dx[:n]*20,lw=1.1,c=c,alpha=.85,label=label)
        col[2].set_yticks(range(5),["H","S","H-Z","RH","R1"])
        col[1].legend(ncol=2,fontsize=8)
        col[3].legend(loc="upper right" if m=="O080" else "lower right",ncol=3,fontsize=8)
        col[3].set_xlabel("Task time (s)")
        for a in col:
            a.axvline(7.45,lw=.8,c=GRAY,ls=":")
    for a,label in zip(axes[:,0],["B1 axle gap (rad/s)","Stop preference (%)","Alert × / forced zero","50 ms speed (m/s)"]):
        a.set_ylabel(label)
    export(fig,root,"06_passable","D and O080  |  entire trajectories; exact overlaps possible")


def learning(root):
    fig,axes=plt.subplots(3,2,figsize=(10,8),sharex=True)
    for method,c in (("H",GOOD),("S",ALT)):
        q=pd.read_csv(root/f"train_{method}/updates.csv")
        for a,k,label in zip(axes.flat,["valid","p","attempts","reward","grad","delta"],
                ["Valid transitions","Mean stop preference","Window stop ticks (all)","Mean reward / valid tick","Gradient norm","Policy shift (L2)"]):
            a.plot(q["update"],q[k],marker=".",c=c,label=method)
            a.set_ylabel(label)
            a.set_xticks([1,4,8,12,16,20,24])
    axes[0,0].legend(ncol=2)
    for a in axes[-1]:
        a.set_xlabel("PPO update")
    export(fig,root,"07_learning","H vs S  |  seed 42, 32 slots, 128 ticks per update")


def preferences(root):
    data=pd.read_csv(root/"analysis/shadow.csv")
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for m,c in [("D",GRAY),("O080",GOOD),("O070",BAD),("O075",ALT)]:
        d=data[(data.id==m+"-B1")&data.t.between(2.49,11.01)]
        for a,k in zip(axes,["H","S","masked"]):
            a.plot(d.t,d[k]*100,label=m,color=c)
    for a,k in zip(axes,["H","S","H, past masked"]):
        a.set_ylabel(k+" (%)")
        a.set_xlim(2.5,11)
        a.axvline(7.45,ls=":",color=GRAY)
    axes[0].legend(ncol=4,loc="upper center",bbox_to_anchor=(.5,1.24))
    axes[2].set_xlabel("B1 task time (s)   /   offline shadow only; dotted: demand step")
    export(fig,root,"08_shadow","Stop preference on the passive trajectory, not failure probability")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    args=cli.parse_args()
    root=args.root
    brakes=pd.read_csv(root/"analysis/brakes.csv")
    grid(root,brakes)
    physical(root,brakes)
    distinguish(root,brakes)
    methods=pd.read_csv(root/"analysis/methods.csv")
    if len(methods)==30:
        timeline(root,methods)
        normal(root,methods)
        learning(root)
        preferences(root)
