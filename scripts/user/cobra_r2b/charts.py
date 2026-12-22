"""Figures from archived physical records only. No resimulation, no view-dependent fitting."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from scoring import ROOT, AXIS, get
from learning import FIT, KINDS, restore, probabilities, points


def finish(fig,out,name):
    fig.align_ylabels()
    for ax in fig.axes:
        ax.grid(alpha=.23)
    for ext in ("pdf","png"):
        fig.savefig(out/(name+"."+ext),dpi=220,bbox_inches="tight")
    plt.close(fig)


def details(a):
    o,d=get(a)
    t=np.arange(len(o))*.05
    ds=(d["raw"][99::100,:3].astype(float)@AXIS-np.array([v["p"][0] for v in o]))
    return t,ds/.05,o,d


def figures(out,cases,base,pairs,seal):
    torch.set_num_threads(1)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    colors=["#007884","#c35622","#6645a5","#40454b"]
    # Select an informative discrepancy only for illustration, not to choose any algorithm.
    checks=[a for a in pairs if a["arm"]=="YP" and a["scene"] in ("S3","SR")]
    choice=max(checks,key=lambda a:(a["gain"],a["baseline_false"],a["road_loss"],a["effective"],a["comparable"]))
    side=choice["key"]
    tag,road,clock=side.split("_")
    danger=tag+"_S4_"+clock
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True,layout="constrained")
    for j,key in enumerate([side,danger]):
        a=cases[key+"_B1"]
        t,v,o,d=details(a)
        xy=d["raw"][99::100,:3].astype(float)@AXIS
        axes[0].plot(t+.05,v,label=key,color=colors[j],lw=1.4)
        axes[1].plot(t+.05,xy,color=colors[j])
        feedback=d["rx"][:,2::5]
        axes[2].plot(t,feedback[:,0]-feedback[:,2],color=colors[j],lw=1.2)
        for ax in axes:
            if a["front_s"] is not None:
                ax.axvline(a["front_s"],color=colors[j],alpha=.5,ls=":")
        if not j:
            axes[0].step(t,[q["original"] for q in o],where="post",label="Original demand",color="k",ls="--")
    axes[0].set_title("V1 B1 | same plan, new start %+.2f mm | dotted: first front at 0.30 m"%(a["um"]/1000))
    axes[0].legend(loc="upper left",ncol=3,bbox_to_anchor=(0,1.02),fontsize=9)
    axes[0].set_ylabel("Progress (m/s)")
    axes[1].set_ylabel("Uphill position (m)")
    axes[2].set_ylabel("Received FL - RL (rad/s)")
    axes[2].set_xlabel("Task time (s), 50 ms intervals")
    finish(fig,out,"01_same_demand")
    b=cases[danger+"_B1"]
    t,v,o,d=details(b)
    x=torch.from_numpy(points(o,d))
    ref=cases[danger+"_Y0"]
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True,layout="constrained")
    axes[0].step(t,[a["original"] for a in o],where="post",color="k",ls="--",label="Demand")
    axes[0].plot(t+.05,v,label="Physical B1",color=colors[0])
    for j,kind in enumerate(KINDS):
        model,h=restore(FIT/f"{kind}.pt")
        q=probabilities(model,h["mean"],h["scale"],x)
        for i in range(2):
            ax=axes[i+1]
            p=q[:,i]
            th=h["threshold"][i]
            ix=np.flatnonzero((p>=th)&(t>=3))
            at="none" if not len(ix) else "%.2fs"%t[ix[0]]
            ax.plot(t,p,label=f"{kind} (first: {at})",color=colors[j])
            ax.axhline(th,color=colors[j],alpha=.38,lw=1,ls="--")
            if len(ix):
                ax.scatter(t[ix[0]],p[ix[0]],s=32,color=colors[j],edgecolor="k",zorder=6)
            ax.set_ylim(-.06,1.37)
    for ax in axes:
        for k,lab,cl in [(ref["chance"],"Y: MOVE","#227359"),(ref["stop"],"Y: STOP","#a54021")]:
            if k is not None and k<len(t):
                ax.axvline(k*.05,label=lab if ax is axes[0] else None,color=cl,ls=":")
        ax.legend(loc="upper left",fontsize=9,ncol=4)
    axes[0].set_ylim(top=max(v.max(),b["speed"])*1.36)
    axes[0].set_ylabel("Progress (m/s)")
    axes[1].set_ylabel("Shortage score")
    axes[2].set_ylabel("Tracking score")
    axes[2].set_xlabel("Task time (s) | dashes: validation thresholds | markers: first assertion")
    axes[0].set_title("V1 "+danger+" | B1 shadow forecasts; Y markers from a separate run (not a deadline)")
    finish(fig,out,"02_first_alarms")
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True,layout="constrained")
    for j,m in enumerate(seal["test_arms"]):
        a=cases[side+"_"+m]
        t,v,o,d=details(a)
        style=["-", "--", "-.",":"][j]
        axes[0].step(t,d["wire"][:,0],where="post",lw=1.4,color=colors[j],ls=style,
              label=m+(" pass" if a["passage"] else " fail"))
        axes[1].plot(t+.05,v,color=colors[j],ls=style)
        axes[2].plot(t+.05,d["raw"][99::100,5:7].min(1),color=colors[j],ls=style)
        if m!="B1" and a["zero"] is not None:
            axes[0].scatter(a["zero"]*.05,0,marker="x",color=colors[j])
    axes[0].legend(ncol=4,loc="upper left")
    axes[0].set_ylim(top=axes[0].get_ylim()[1]*1.35)
    axes[0].set_ylabel("FL sent (rad/s)")
    axes[1].set_ylabel("Progress (m/s)")
    axes[2].set_ylabel("Rear minimum (m)")
    axes[2].axhline(2.30,color="k",ls=":",alpha=.6)
    axes[2].set_xlabel("Task time (s) | x: first STOP packet | dotted: goal")
    extra="YL included" if seal["physical_YL"] else "YL not admitted; no synthetic trajectory"
    axes[0].set_title(f"V1 {side} | {extra} | behavior only; inspect contact flags separately")
    finish(fig,out,"03_physical")
    development(out,cases)
    return side


def development(out,cases):
    fig,axes=plt.subplots(3,2,figsize=(11,7.3),layout="constrained",sharex="col")
    colors=["#555555","#007884","#c35622","#6645a5"]
    for j,key in enumerate(("reserve0_S3_N","reserve3_SR_F")):
        for h,m in enumerate(("B1","Y0","YP","YL")):
            a=cases[key+"_"+m]
            t,v,o,d=details(a)
            style=["-", "--", "-.",":"][h]
            axes[0,j].step(t,d["wire"][:,0]*300/np.pi,where="post",label=m,color=colors[h],ls=style,lw=1.9)
            axes[1,j].plot(t+.05,v,color=colors[h],ls=style,lw=1.8)
            axes[2,j].plot(t+.05,d["raw"][99::100,5:7].min(1),color=colors[h],ls=style,lw=2,
                   label=m+(" pass" if a["passage"] else " fail"))
            if a["zero"] is not None:
                axes[0,j].scatter(a["zero"]*.05,0,marker="x",color=colors[h],zorder=7)
        axes[2,j].axhline(2.3,color="#444444",lw=1)
        for ax in axes[:,j]:
            ax.axvline(cases[key+"_Y0"]["chance"]*.05,color="#333333",alpha=.45,lw=1)
        axes[0,j].set_title(key+" | "+("severe support flag" if not a["screen"] else "C restricted"))
        axes[2,j].set_xlabel("Task time (s)")
        axes[2,j].legend(fontsize=8,ncol=2,loc="upper left")
    axes[0,0].set_ylabel("FL packet (0.1 rpm)")
    axes[1,0].set_ylabel("Progress (m/s)")
    axes[2,0].set_ylabel("Rear minimum (m)")
    fig.suptitle("Development V1 | vertical: MOVE opportunity | x: STOP | superposed curves retained")
    finish(fig,out,"04_development")

    fig,axes=plt.subplots(1,2,figsize=(11,3.2),layout="constrained")
    for j,key in enumerate(("reserve0_S3_N","reserve3_SR_F")):
        for h,m in enumerate(("B1","Y0","YP","YL")):
            a=cases[key+"_"+m]
            k=cases[key+"_Y0"]["chance"]
            t,v,o,d=details(a)
            axes[j].step(t-k*.05,d["wire"][:,0]*300/np.pi,where="post",color=colors[h],lw=2,
                     ls=["-", "--", "-.",":"][h],label=m)
        axes[j].set_xlim(-.1,.9)
        axes[j].set_title(key+" | "+("YL = YP" if a["adapt"] is not None else "YL = Y0"))
        axes[j].set_xlabel("Time relative to opportunity (s)")
        axes[j].legend(ncol=2,fontsize=8,loc="lower left")
    axes[0].set_ylabel("FL packet (0.1 rpm)")
    finish(fig,out,"05_packet_zoom")
