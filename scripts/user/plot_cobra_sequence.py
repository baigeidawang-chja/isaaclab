"""4F-1R4 thesis figures. Use receiver frames and raw extrema, not fitted interpolation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run_cobra_sequence import stage, finished, write
from cobra_flex.sequence_brake import OLD, MAIN, WEIGHT, LONG, FITS

COLORS=["#555c70","#007a73","#b64924","#174785","#a43c71"]


def render(root,out):
    plt.rcParams.update({"font.family":"WenQuanYi Micro Hei","axes.unicode_minus":False,"pdf.fonttype":42,
        "font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
        "axes.axisbelow":True,"grid.alpha":.21,"axes.titlelocation":"left","legend.frameon":False,
        "lines.linewidth":1.6,"axes.prop_cycle":plt.cycler(color=COLORS)})
    names=[]
    def save(fig,key,title):
        fig.suptitle(title,fontsize=15,fontweight="bold")
        fig.savefig(out/(key+".png"),dpi=300)
        fig.savefig(out/(key+".pdf"))
        plt.close(fig)
        names.append(key)
    def data(s,f):
        return pd.read_csv(stage(root,s)/(f+".csv"))
    groups=finished(root,"audit")["models"]
    fork=data("audit","fork_series")
    labels={"A":"A 旧策略","B":"B 持续干预","C":"C 仅一拍","DSeq":"D 整段接管","DCorr":"D 纠偏接管"}
    styles=["-","-","--",":","-."]
    fig,ax=plt.subplots(3,1,figsize=(10,8.5),layout="constrained",sharex=True)
    for i,(key,q) in enumerate(fork.groupby("branch",sort=False)):
        q=q[q.time.between(7,12.45)]
        kw=dict(label=labels[key],ls=styles[i],color=COLORS[i],lw=2.4 if key=="A" else 1.6)
        for j,metric in enumerate(["margin","upstream","strip"]):
            ax[j].plot(q.time,q[metric],**kw)
    for pane in ax:
        pane.axvline(7.35,color="#444",ls=":",lw=1)
        pane.set_xlim(7,12.45)
    ax[0].set(title="实际分化始于 7.35 s 的报文；负余距表示已有后轮越界",ylabel="最小轮心余距 / mm")
    ax[0].axhline(0,color="black",lw=.8)
    ax[0].legend(loc="lower left",bbox_to_anchor=(0,1.13),ncol=5,fontsize=10)
    ax[1].set(ylabel="后轮上游支撑 / N",title="左右后轮上游地块的世界 Z 载荷之和")
    ax[2].set(ylabel="后轮带上支撑 / N",xlabel="任务时间 / s",title="低附着地块载荷；图采样 50 ms，事件按原始 0.5 ms 端点评分")
    save(fig,"01_fork","真实偏离历史下的挽回对照  |  8% 上坡 O070")

    q=data("audit","decisions")
    ref=data("audit","reference_decisions")
    fig,ax=plt.subplots(len(groups),1,figsize=(11,2.15*len(groups)+.8),layout="constrained",sharex=True,squeeze=False)
    for index,name in enumerate(groups):
        u=q[(q.id=="O070-"+name)&q.t.between(6.4,12.4)]
        z=ref[(ref.model==name)&(ref.send==6.45)&ref.decision.between(6.4,12.4)]
        pane=ax[index,0]
        pane.step(z.decision,z.prob,where="post",color=COLORS[3],lw=2.6,label="6.45 s 持续零包参考")
        pane.step(u.t,u.prob,where="post",color=COLORS[2],ls="--",label="自主反馈")
        pane.scatter(u.t[u.applied==1],np.full(u.applied.sum(),-.11),marker="|",s=16,c=COLORS[1],label="实际发零拍")
        pane.axhline(.5,ls=":",color="black",lw=.9)
        pane.set(ylim=(-.2,1.1),ylabel="请求概率",title=name,yticks=[0,.5,1],xlim=(6.35,12.45))
        if index==0:
            pane.legend(ncol=3,loc="lower right",bbox_to_anchor=(1,1.0),fontsize=9)
    ax[-1,0].set_xlabel("任务时间 / s（决定影响下一拍；各行下方竖线为当拍已发零包）")
    save(fig,"02_decisions","相同权重，不同接收历史  |  O070，50 ms 一拍")

    shares=[]
    for model in groups:
        if model not in (OLD,WEIGHT):
            shares.append(data(FITS[model],"shares"))
    shares=pd.concat(shares)
    shares.to_csv(out/"plot_shares.csv",index=False)
    tasks=list(shares.groupby(["model","H"],sort=False))
    fig,ax=plt.subplots(len(tasks),2,figsize=(11,2.45*len(tasks)+.8),squeeze=False,layout="constrained")
    for i,((model,H),g) in enumerate(tasks):
        for j,(s,y) in enumerate(g.groupby("send")):
            kw=dict(label=f"{s:.2f} s",color=COLORS[j],ls=styles[j])
            ax[i,0].plot(y.epoch,-y.logp/H,**kw)
            ax[i,1].plot(y.epoch,y.share,**kw)
        ax[i,0].set(title=f"{model}  |  {H} 包，{g.send.nunique()} 条参考",yscale="log",ylabel="路径负对数 / 包数")
        ax[i,1].set(title="互斥路径相对贡献（非成功率）",ylim=(-.08,1.08),ylabel="相对贡献")
        ax[i,0].legend(ncol=2,fontsize=9)
    for pane in ax[-1]:
        pane.set_xlabel("全批参数更新次数")
    save(fig,"03_paths","合格参考路径的训练贡献  |  第 0 次为 FirstR2 初值")

    conditions=data("audit","conditions")
    wins=data("audit","windows")
    cols=["D 通行","O080 通行","及时发令","短窗自主","长窗自主","短窗 Z","长窗 Z","三轨配对"]
    verdict=[]
    def outcome(model,label,shadow=False):
        w=wins[(wins.id=="O070-"+model+("-Z" if shadow else ""))&(wins.window==label)]
        if not len(w) or not w.complete.iloc[0]:
            return -1
        return int(w.physical_pass.iloc[0] if shadow else w.eligible_behavior.iloc[0])
    for model in groups:
        c=conditions[conditions.method==model].set_index("medium")
        verdict.append([int(c.loc[m,"normal_pass"]) for m in ("D","O080")]+[int(c.loc["O070","timely"])]+
            [outcome(model,label,z) for z in (False,True) for label in ("short","long")]+[int(c.paired.all())])
    score=pd.DataFrame(verdict,index=groups,columns=cols)
    score.to_csv(out/"verdict.csv")
    fig,pane=plt.subplots(figsize=(11,4.1),layout="constrained")
    pane.grid(False)
    pane.imshow(score,aspect="auto",cmap=matplotlib.colors.ListedColormap(["#dedede","#f3ccc0","#aadccc"]),vmin=-1,vmax=1)
    pane.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(len(groups)),yticklabels=groups)
    for i,j in np.ndindex(score.shape):
        pane.text(j,i,{-1:"NA",0:"未通过",1:"通过"}[score.iat[i,j]],ha="center",va="center")
    pane.set_xlabel("短窗 / 长窗：首发后 6 / 30 s。Z 是外层续发；截断不补齐。三轨配对另含全程接触门槛。")
    save(fig,"04_verdict","同条件开发验证  |  每模型各路况 1 车，独立盲测 0")
    # Each bin preserves the raw absolute maximum; the time of the first violation is kept separately.
    series=data("audit","hold_detail")
    fig,ax=plt.subplots(3,1,figsize=(10,7.5),layout="constrained",sharex=True)
    for i,(name,block) in enumerate(series.groupby("id",sort=False)):
        style=dict(label=name,color=COLORS[i],ls=styles[i],lw=2.2 if i==0 else 1.4)
        ax[0].step(block.time,block.applied,where="post",**style)
        ax[1].step(block.time,block.wheel_peak,where="post",**style)
        ax[2].plot(block.time,block.min_mm,**style)
    for pane in ax:
        pane.axvline(12.45,color="#444",ls=":",lw=1)
        pane.set_xlim(12,14)
    ax[0].legend(ncol=2,loc="lower left",bbox_to_anchor=(0,1),fontsize=10)
    ax[0].set(ylabel="实际零包",yticks=[0,1],ylim=(-.1,1.15))
    ax[1].axhline(.2,color="black",ls=":",lw=1)
    ax[1].set(ylabel="轮速峰值 / (rad/s)",title="每拍 100 个端点四轮绝对最大值，点线为 0.20 rad/s 及短窗末端",yscale="log")
    ax[2].set(ylabel="最小后轮余距 / mm",xlabel="任务时间 / s（每拍起点）")
    save(fig,"05_hold","主模型与同首发 Z  |  区分轮端保持中断与主动解除")
    write(out/"done.json",dict(ok=True,figures=names))
