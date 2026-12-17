"""Rebuild R7 paper panels from sealed physical, deployment and training records only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run_cobra_robust import stage, digest, write
from diagnose_cobra_robust import table
from cobra_flex.robust_plan import MODEL, REFERENCE, Route

CASES=["R0","R1","R2","R3+","R3-","C1"]
A,B,C,D="#315482","#007D71","#BF452F","#94651B"


def plot(root,out):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,"pdf.fonttype":42,
        "axes.spines.top":False,"axes.spines.right":False,"axes.labelsize":10,"font.size":10,"legend.fontsize":9,
        "axes.titlepad":10,"axes.titlesize":12,"axes.axisbelow":True,"legend.frameon":False,
        "axes.edgecolor":"#79909F","text.color":"#172F40","axes.labelcolor":"#172F40"})
    dev,audit,fit,evidence,wh=[stage(root,k) for k in ("freeze","audit","fit","evidence","wheels")]
    danger=table(evidence,"danger").set_index("id")
    marks=table(evidence,"dual_windows")
    long=marks[marks.window=="long"].set_index("id")
    def draw(fig,name):
        for ax in fig.axes:
            if not ax.images and ax.get_label()!="<colorbar>":
                ax.grid(axis="y",lw=.45,color="#CEE0E5")
        for ext in ("png","pdf"):
            fig.savefig(out/(name+"."+ext),dpi=300,bbox_inches="tight",pad_inches=.14)
        plt.close(fig)
    def data(df,name):
        df.to_csv(out/(name+".csv"),index=False,na_rep="NA")

    # R6 frozen histories are deliberately different from a new closed-loop suffix.
    raw=table(dev,"fixed_diagnostic")
    fixed=raw[raw.role=="R6 fixed input"]
    data(fixed,"01_timing")
    fig,axs=plt.subplots(1,2,figsize=(10.4,4.1),layout="constrained")
    for ax,c,t in zip(axs,["R1","R2"],["6.75","7.90"]):
        d=fixed[fixed.id.str.contains("-"+c+"_")].set_index("actor")
        for j,(label,color) in enumerate(((REFERENCE,A),(MODEL,B))):
            x=[j-.18,j+.18]
            ys=d.loc[label,["prob_R0","prob_case"]].to_numpy(float)
            bars=ax.bar(x,ys,width=.30,color=[color,color],edgecolor=color)
            bars[0].set_alpha(.35)
            ax.bar_label(bars,labels=[f"{v:.5f}" for v in ys],padding=4,fontsize=9)
        ax.set_title(f"{c}  ·  {t} s    "+("轮询相位 +11.375 ms" if c=="R1" else "接收时延 +10 ms"))
        ax.axhline(.5,color=C,ls="--",lw=1)
        ax.set(ylim=(0,1.13),xticks=[0,1],xticklabels=[REFERENCE,MODEL],ylabel="制动请求概率")
    fig.suptitle("固定历史交叉推理  |  浅色为标称，深色为时序扰动，虚线为 0.5 门槛",fontsize=13)
    draw(fig,"01_timing")

    curves=table(fit,"loss")
    views=table(fit,"per_view")
    data(curves,"02_loss");data(views,"02_views")
    fig,axs=plt.subplots(2,1,figsize=(10,6.8),layout="constrained")
    for key,name,color,ls in [("nominal","标称",A,"-"),("aug","增强八视图均值",B,"--"),("worst","最差视图",C,":")]:
        axs[0].semilogy(curves.epoch,curves[key],color=color,label=name,ls=ls,lw=2)
    axs[0].set(ylabel="视图损失（对数轴）",xlim=(0,300))
    axs[0].legend(loc="lower left",ncol=3)
    errors=views.pivot(index="view",columns="epoch",values="errors")
    img=axs[1].imshow(np.log1p(errors),cmap="YlGnBu",aspect="auto",interpolation="nearest",
                       extent=(-.5,300.5,8.5,-.5),vmin=0)
    axs[1].grid(False)
    axs[1].set(xlabel="完整参数更新次数",ylabel="通信视图",yticks=np.arange(9),
               yticklabels=[f"V{j}" for j in range(9)])
    bar=fig.colorbar(img,ax=axs[1],location="bottom",shrink=.75,aspect=45,pad=.12)
    ticks=[0,1,3,10,30,100,300,600]
    bar.set_ticks(np.log1p(ticks),labels=[str(t) for t in ticks])
    bar.set_label("错误拍数（对数色阶）")
    fig.suptitle("HU-Robust  |  同一示范九个通信视图，每视图 1,756 个决定",fontsize=14)
    draw(fig,"02_training")

    paired=[]
    for c in CASES:
        for model in (REFERENCE,MODEL):
            for mode in ("pure","task","Z"):
                key=Route(c,"O070",model,mode).key
                r=danger.loc[key]
                z=long.loc[key]
                paired.append(dict(id=key,model=model,case=c,mode=mode,send=r.send_s,front=r.first_center_s,
                    lead=r.base_lead_s,margin=r.full_dmin_mm,hold=z.hold_breaks,passed=z.behavior,
                    redrive=r.first_redrive_s,first_packets=r.first_packets,intercepts=r.blocked,
                    confirm=z.confirm_s,first_break=z.hold_exit_s,entry=r.rear_center_s))
    pair=pd.DataFrame(paired)
    data(pair,"03_04_cases")
    fig,axs=plt.subplots(2,1,figsize=(10.5,7),layout="constrained")
    x=np.arange(6)
    for j,(key,color) in enumerate(((REFERENCE,A),(MODEL,B))):
        d=pair[(pair.model==key)&(pair["mode"]=="pure")]
        for ax,col in zip(axs,("margin","lead")):
            val=d[col]*(1000 if col=="lead" else 1)
            bars=ax.bar(x+(j-.5)*.39,val,width=.35,color=color,label=key)
            ax.bar_label(bars,labels=[f"{v:.1f}" for v in val],padding=3,fontsize=9)
    for ax in axs:
        ax.axhline(0,color="#233742",lw=.85)
        ax.axvline(4.5,color=D,ls="--",lw=1)
        ax.set_xticks(x,CASES)
    axs[0].set_ylabel("全程最小后轮轮心余距 (mm)")
    axs[0].set_ylim(min(-40,pair.margin.min()-60),100)
    axs[0].legend(ncol=1,loc="lower right")
    axs[1].set(ylim=(0,pair.lead.max()*1250),ylabel="相对同条件 B1 的首发提前量 (ms)")
    fig.suptitle("O070 纯学习  |  负值表示已越界，竖虚线右侧为首次留出组合",fontsize=14)
    draw(fig,"03_clearance")

    # Keep zero-network decisions separate from the old mission being withdrawn.
    sub=pair[pair["mode"]!="Z"]
    fig,axes=plt.subplots(2,1,figsize=(10.4,7),layout="constrained")
    for j,(net,mode,col) in enumerate(((REFERENCE,"pure",A),(REFERENCE,"task","#629AD2"),
                                          (MODEL,"pure",B),(MODEL,"task","#70BCAE"))):
        g=sub[(sub.model==net)&(sub["mode"]==mode)]
        at=x+(j-1.5)*.21
        for axis,field in zip(axes,("first_packets","hold")):
            y=g[field].to_numpy(float)
            bars=axis.bar(at,np.nan_to_num(y),width=.19,color=col,label=net+" "+mode)
            axis.bar_label(bars,labels=[str(int(v)) if np.isfinite(v) else "NA" for v in y],fontsize=8,padding=3)
    for ax in axes:
        ax.set_xticks(x,CASES)
        ax.axvline(4.5,color=D,lw=1,ls="--")
    axes[0].set_ylim(0,755)
    axes[0].set_ylabel("首段连续实发零包数")
    axes[0].legend(loc="upper center",ncol=4)
    axes[1].set_ylim(0,max(9,sub.hold.max()*1.25))
    axes[1].set_ylabel("首次确认后保持中断（段）")
    fig.suptitle("O070 长窗  |  Task 包含撤权补包，未确认停稳记 NA",fontsize=14)
    draw(fig,"04_chains")

    fig,axes=plt.subplots(3,1,figsize=(10.5,8),layout="constrained")
    traces=[]
    for name,mode,color,style in [(REFERENCE,"pure",A,"-"),(MODEL,"pure",C,"--"),(MODEL,"task",B,"-.")]:
        k=Route("C1","O070",name,mode).key
        r=danger.loc[k]
        d=table(Path(r.path),r.trace)
        q=d[(d.t>=6.65)&(d.t<=9.1)].copy()
        q["vehicle"]=k
        traces.append(q["vehicle t nav velocity prob request queued applied M1 M2 M3 M4".split()])
        line=dict(color=color,ls=style,lw=1.8,label=name+" "+mode)
        axes[0].plot(q.t,q.prob,marker=".",**line)
        axes[1].step(q.t,q.velocity,where="post",**line)
    axes[0].set(ylabel="请求概率",ylim=(-.05,1.35))
    axes[0].axhline(.5,lw=.9,color="#606468",ls=":")
    axes[0].legend(loc="upper center",ncol=3)
    axes[1].set(ylabel="实际发令 (m/s)",ylim=(-.014,.34))
    for ax in axes[:2]:
        ax.set_xlim(6.65,8.65)
        ax.axvline(7.0,lw=.8,color=C)
        ax.axvline(7.05,lw=.8,color=D)
    axes[1].annotate("两条纯策略同拍复驱",xy=(7.07,.108),xytext=(7.20,.22),arrowprops=dict(arrowstyle="->"))
    data(pd.concat(traces),"05_commands")
    dec=table(audit,"decisions")
    margin=[]
    for name,mode,color,style in [(REFERENCE,"pure",A,"-"),(MODEL,"pure",C,"--"),(MODEL,"task",B,"-.")]:
        k=Route("C1","O070",name,mode).key
        q=dec[(dec.id==k)&dec.endpoint.between(6.65,8.65)]
        axes[2].plot(q.endpoint,q.margin_mm,color=color,ls=style,lw=1.8)
        margin.append(q[["id","endpoint","margin_mm"]])
    axes[2].axhline(0,lw=1,color="gray",ls=":")
    axes[2].set(xlim=(6.65,8.65),ylabel="控制拍末后轮余距 (mm)",xlabel="任务时间 (s)")
    data(pd.concat(margin),"05_margin")
    fig.suptitle("C1 联合扰动  |  7.00 s 决定，7.05 s 实发，后果在其后观测",fontsize=14)
    draw(fig,"05_holdout")

    q=table(wh,"close")
    k=Route("R3+","O070",REFERENCE).key
    g=q[(q.id==k)&(q.event=="first")]
    data(g,"06_wheels")
    fig,ax=plt.subplots(4,1,figsize=(10.5,8.5),layout="constrained",sharex=True)
    for w,col in zip(("FL","FR","RL","RR"),(C,B,A,D)):
        ax[0].plot(g.ms,g[w+"_w"],lw=1.4,label=w,color=col)
    for limit in (-.20,.20):
        ax[0].axhline(limit,ls=":",color="gray")
    ax[1].plot(g.ms,g.FL_world_Z,color=A)
    for name,label,col,style in [("request","请求",C,"-"),("submitted","提交",B,"--"),("integral","积分项",A,":")]:
        ax[2].plot(g.ms,g["FL_"+name]*1000,color=col,lw=1.6,label=label,ls=style)
    ax[3].plot(g.ms,g.root_mm,color=B)
    for axis,label in zip(ax,("实测轮速 (rad/s)","左前世界 Z 合力 (N)","左前力矩 (mN·m)","质心相对位移 (mm)")):
        axis.axvline(0,color="#454958",lw=.9,ls="--")
        axis.set_ylabel(label)
        axis.margins(x=.01,y=.28)
    ax[0].legend(ncol=4,loc="upper left")
    ax[2].legend(ncol=3,loc="upper left")
    ax[-1].set_xlabel("相对首次越限 (ms)")
    fig.suptitle("R3+ 持续零包  |  左前轮首次超限（11.668 s），逐 0.5 ms 端点",fontsize=14)
    draw(fig,"06_wheels")
    write(out/"done.json",dict(ok=True,plots=6,hashes={p.name:digest(p) for p in out.glob("*") if p.suffix in (".png",".pdf",".csv")}))
