"""R6 paper-ready output from sealed tables; source keys remain in the companion CSVs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

from run_cobra_settled import stage, finished, write, digest

BLUE="#205583"
RED="#c34726"
GREEN="#007d72"
PALE="#686778"


def plot(root,out):
    plt.rcParams.update({"font.family":"WenQuanYi Micro Hei","axes.unicode_minus":False,"pdf.fonttype":42,
        "font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
        "grid.alpha":.19,"lines.linewidth":1.6})
    read=lambda name,s="audit":pd.read_csv(stage(root,s)/(name+".csv"))
    def save(fig,name,title,*tables):
        fig.suptitle(title,fontsize=15,fontweight="bold")
        for label,df in tables:
            df.to_csv(out/(name+"_"+label+".csv"),index=False,na_rep="NA")
        fig.savefig(out/(name+".png"),dpi=300)
        fig.savefig(out/(name+".pdf"))
        plt.close(fig)
    df=read("conditions")
    tick=read("decisions")
    wins=read("windows")
    loss=read("loss","fit")
    mistakes=read("segments","fit").groupby(["epoch","model"],as_index=False).errors.sum()
    history=loss.merge(mistakes,on=["model","epoch"])
    nominal=df[(df.medium=="O070")&(df["mode"]=="pure")&(df.network!="B1")&(df.case=="R0")]
    fig,ax=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for net,c in (("H-300",BLUE),("HU-300",RED)):
        q=history[history.model==net]
        ax[0].plot(q.epoch,q.loss,label=net,color=c)
        ax[1].plot(q.epoch,q.errors,label=net,color=c)
    for j,y in enumerate(("原分段总损失","错误决定数 / 1756")):
        ax[j].set(xlabel="已完成更新次数",ylabel=y)
        ax[j].legend()
    ax[1].set_yscale("symlog",linthresh=1)
    v=nominal.sort_values("network")
    for j,row in enumerate(v.itertuples()):
        n=min(600,row.first_packets)
        ax[2].barh(j,n,color=RED if row.network.startswith("HU") else BLUE)
        ax[2].text(n+6,j,f"{int(n)}",va="center")
    ax[2].set(yticks=range(4),yticklabels=v.network,xlim=(0,714),xlabel="首段连续自主零包 / 600")
    ax[2].axvline(600,color=PALE,ls=":")
    save(fig,"01_budget","固定训练集续训与 O070 标称闭环：优化误差不等于制动保持",
         ("training",history),("nominal",nominal))

    fig,ax=plt.subplots(3,1,figsize=(10,7.4),sharex=True,layout="constrained")
    groups=[]
    for name,label,c in (("O070-R5-HU","纯学习",RED),("O070-R5-HU-Z","任务撤权（同报文物理记录）",BLUE)):
        q=tick[(tick.id==name)&tick.t.between(26.9,29.6)].copy()
        groups.append(q)
        ax[0].plot(q.t,q.p,".-",color=c,label=label)
        ax[1].step(q.t,q.v,where="post",color=c)
        ax[2].plot(q.endpoint,q.margin_mm,color=c)
    authority=read("authority","primary")
    authority=authority[authority.vehicle.str.startswith("O070")]
    denied=authority[authority.blocked]
    ax[1].scatter(denied.time,denied.proposal,color=GREEN,marker="x",zorder=6,s=64)
    ax[1].set_ylim(-.018,.36)
    for x,label in zip(denied.time,("首次否决提议","再次否决提议")):
        for a in ax:
            a.axvline(x,color=PALE,ls=":",lw=1)
        ax[1].text(x+(.15 if x==denied.time.min() else .035),.245,label,fontsize=9,color=GREEN)
    ax[0].axhline(.5,ls="--",lw=1,color=PALE)
    ax[2].axhline(0,ls="--",lw=1,color=PALE)
    ax[0].legend(loc="lower center",bbox_to_anchor=(.5,1.),ncol=2)
    for a,label in zip(ax,("当拍请求概率","发送速度 (m/s)","后轮余距 (mm)")):
        a.set_ylabel(label)
    ax[2].set_xlabel("任务时间 (s)；概率影响下一拍，余距取控制区间末端")
    save(fig,"02_permission","HU-200 标称 O070：任务层拒绝未经授权的旧路线正驱",
         ("packets",pd.concat(groups)),("authority",authority))

    grid=df[(df.network.str.startswith("HU")) & df["mode"].isin(["pure","task"])]
    fig,axes=plt.subplots(2,2,figsize=(11,6.2),layout="constrained")
    cells=[]
    for ax,(model,mode) in zip(axes.flat, [("HU-200","pure"),("HU-200","task"),("HU-300","pure"),("HU-300","task")]):
        sub=grid[(grid.network==model)&(grid["mode"]==mode)]
        vals=np.zeros((4,5))
        for i,condition in enumerate(("R0","R1","R2","R3+","R3-")):
            u=sub[sub.case==condition].set_index("medium")
            for j,road in enumerate(("D","O080","O070","O070")):
                row=u.loc[road]
                if j<2:
                    label="通行" if row.normal_pass else "误请求" if row.requests else "未通过"
                else:
                    key="short" if j==2 else "long"
                    label="保持" if row[key]=="pass" else {"redrive":"复驱","lost_hold":"越限",
                        "rear_crossed":"越界","stop_or_duration":"未证实","untimely":"不及时"}.get(row[key+"_cause"],"失败")
                vals[j,i]=label in ("保持","通行")
                cells.append(dict(id=row.id,column=i,row=j,category=label))
                ax.text(i,j,label,ha="center",va="center")
        ax.grid(False)
        ax.imshow(vals,cmap=ListedColormap(["#ffd7c4","#b5e1d9"]),vmin=0,vmax=1,aspect="auto")
        ax.set(xticks=range(5),xticklabels=["标称","相位","延迟","+20 mm","−20 mm"],
               yticks=range(4),yticklabels=["D","O080","O070 短窗","O070 长窗"],
               title=model+("  纯学习" if mode=="pure" else "  任务协调"))
    save(fig,"03_stress","三路闭环行为及首次失败类型（不含接触资格，不是独立盲测）",
         ("cases",grid),("cells",pd.DataFrame(cells)))

    near=read("neighbors","evidence")
    focus=read("focus","evidence")
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for j,(case,wheel,time) in enumerate((("O070","RR",8.9505),("O080","FR",20.476))):
        table=focus[(focus.id.str.startswith(case))&(focus.wheel==wheel)&(abs(focus.anchor*.0005-time)<1e-6)]
        x=table[abs(table.relative_ms)<=6]
        ax[0,j].plot(x.relative_ms,x.net_world_z_N,"o-",ms=3,color=BLUE)
        ax[0,j].set(title=f"{case} B1 {wheel}，相对 {time:.4f} s",ylabel="世界 Z 载荷 (N)",xlabel="相对时间 (ms)")
        ax[0,j].axhline(.01,color=RED,lw=1,ls=":")
        twin=ax[0,j].twinx()
        twin.grid(False)
        twin.plot(x.relative_ms,x.gap_mm,"s--",color=RED,ms=3)
        twin.set_ylabel("几何间隙 (mm)",color=RED)
        ax[0,j].yaxis.label.set_color(BLUE)
    ax[1,0].bar(near.send,near.hold_breaks,width=.027,color=[RED,BLUE,RED])
    ax[1,0].set(ylabel="确认后越限次数",xticks=near.send,xlabel="标称 O070 持续零包起点 (s)")
    ax[1,1].plot(near.send,near.dmin_mm,"o",ms=9,color=GREEN)
    ax[1,1].set(xticks=near.send,ylabel="最小后轮余距 (mm)",xlabel="标称 O070 持续零包起点 (s)")
    save(fig,"04_physics","接触记录与确认后保持：相邻一拍并非越早越好",
         ("wheels",focus),("neighbors",near))

    fig,ax=plt.subplots(3,1,figsize=(10,7),sharex=True,layout="constrained")
    groups=[]
    for case,c in (("R0",BLUE),("R1",RED),("R2",GREEN)):
        q=tick[(tick.id=="O070-"+case+"_HU-300_pure") & tick.t.between(6.3,9.5)]
        groups.append(q)
        ax[0].plot(q.t,q.p,label=case,color=c)
        ax[1].step(q.t,q.v,color=c,where="post")
        ax[2].plot(q.endpoint,q.margin_mm,color=c)
    ax[0].axhline(.5,color=PALE,ls="--",lw=1)
    ax[0].legend(loc="lower center",bbox_to_anchor=(.5,1.),ncol=3)
    ax[2].axhline(0,color=PALE,ls="--",lw=1)
    for a,label in zip(ax,("请求概率","发送速度 (m/s)","后轮余距 (mm)")):
        a.set_ylabel(label)
    ax[2].set_xlabel("任务时间 (s)，R1 初相 +11.375 ms，R2 接收延迟 +10 ms")
    save(fig,"05_timing","O070 纯 HU-300：首发与后续决策对收包时序的敏感性",
         ("decision",pd.concat(groups)))
    write(out/"done.json",dict(ok=True,figures=5,dpi=300))
