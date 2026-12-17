"""4F-1 reporting from audited records. Both output formats use the same artists."""
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run_cobra_night import stage, read, write, finished
from analyze_cobra_risk import TANGENT, DT

mpl.rcParams.update({"font.family":"WenQuanYi Micro Hei","axes.unicode_minus":False,"font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,
                     "axes.prop_cycle":mpl.cycler(color=["#165792","#c04b27","#008c74","#9e5488","#615e3e"])})
PALETTE=["#165792","#c04b27","#008c74"]


def finish(fig,out,key,title,source):
    fig.suptitle(title,fontsize=14,y=.978)
    fig.text(.08,.022,source,fontsize=8,color="0.3")
    fig.tight_layout(rect=(.015,.055,.99,.933))
    for ax in fig.axes:
        ax.grid(axis="y",alpha=.18)
    for ext in ["png","pdf"]:
        fig.savefig(out/(key+"."+ext),dpi=300)
    plt.close(fig)


def early(root,out):
    old=stage(root,"history")/"analysis"
    start=stage(root,"check")/"analysis"
    w=pd.read_csv(start/"windows.csv")
    g=pd.read_csv(old/"brakes.csv")
    prior=Path(read(root/"state.json").get("revision",{}).get("prior",root))
    stats=pd.read_csv(prior/"mechanics/new_mechanics.csv")
    fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
    ids=["upstream","mixed","all_inside","braking","holding"]
    names=["上游","混合支撑","四轮在带","制动","保持"]
    for j,key in enumerate(["O070-B1","O070-L129"]):
        p=stats[stats.id==key].set_index("phase").reindex(ids)
        x=np.arange(len(ids))-.18+.36*j
        for axis in ax:
            axis.set_xticks(range(5),names)
        ax[0].bar(x,p.estimated_front_Ns+p.estimated_rear_Ns,.34,label=key)
        ax[1].bar(x,1000*p.estimated_residual_Ns,.34,label=key)
    ax[0].axhline(.092898,ls="--",c=".35",label="重力冲量幅值")
    ax[0].set_ylim(0,.145)
    ax[0].legend(ncol=3,loc="upper left")
    ax[0].set_ylabel("轮端估计冲量 (N·s)")
    ax[1].set_ylabel("平均残差 (mN·s)")
    finish(fig,out,"01_force","牵引冲量与车体动量平衡的量级核对","4F-1 A | 8% 坡，50 ms 完整同阶段区间，缺柱为不适用；非独立测力。")
    fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
    ax[0].plot(g.send_s,g.dmin_mm,".-",label="4F-0 定时发零 29 点")
    ax[0].axhline(0,c=".4",ls=":")
    ax[0].scatter(g.send_s[g.strict_hold],g.dmin_mm[g.strict_hold],c=PALETTE[2],label="6 s 通过")
    ax[0].set_ylabel("最小后轮余距 (mm)")
    ax[0].legend(loc="upper right")
    ax[1].bar(g.send_s-.009,g.hold_breaks,width=.018,label="4F-0 短窗")
    long=w[w.window=="long"]
    x=long.id.str.slice(-3).astype(float)/20+.009
    ax[1].bar(x,long.hold_breaks,width=.018,label="4F-1 长窗")
    ax[1].scatter(x,long.hold_breaks,s=16,c=PALETTE[1])
    ax[1].legend(loc="upper left")
    ax[1].set_ylabel("首次确认后中断次数")
    ax[1].set_xlabel("任务时钟：定时发令 (s)")
    finish(fig,out,"02_grid","后轮轮心余距与保持中断不是同一指标","4F-0 / 4F-1 A2 | O070，严格首确认，长窗只核对 6 点，点间不插值推断。")
    fig,ax=plt.subplots(3,1,figsize=(10,7),sharex=True)
    for k in (128,129,130):
        x=np.load(start/"start"/f"O070-L{k}.npy")
        t=(1+np.arange(len(x)))*DT-k*.05
        m=(t>1.9)&(t<7.1)
        s=x[:,:3].astype(float)@TANGENT
        ax[0].plot(t[m],np.abs(x[m,11:13]).max(1),lw=.75,label=f"{k*.05:.2f} s")
        ax[1].plot(t[m],(x[m,7:10].astype(float)@TANGENT)*1000,lw=.7)
        ax[2].plot(t[m],(s[m]-s[100*k-1])*1000)
    ax[0].legend(ncol=3,loc="upper right")
    ax[0].axhline(.2,c=".3",ls="--")
    ax[0].set_ylim(0,.39)
    for a,s in zip(ax,["前轮最大绝对角速 (rad/s)","坡向速度 (mm/s)","相对发令位移 (mm)"]):
        a.set_ylabel(s)
    ax[2].set_xlabel("发令后时间 (s)")
    finish(fig,out,"03_hold","相邻停车点：前轮尖峰与整车慢漂","4F-1 A2 | O070 三条定时制动，0.5 ms 原始采样，不作滤波。")
    risk=stage(root,"risk")
    ids=["D","O080","O070"]
    fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for k in ids:
        s=pd.read_csv(risk/(k+"-B1.csv"))
        m=s.t.between(3,8.2)
        ax[0].plot(s.t[m],s.axle[m],label=k)
        ax[1].plot(s.t[m],s.m10[m])
    ax[0].legend(ncol=3,loc="upper left")
    ax[0].set_ylabel("轴均速差绝对值 (rad/s)")
    ax[1].set_ylabel("10 帧中位数 (rad/s)")
    ax[1].axhline(finished(root,"history")["threshold"],c=".35",ls="--",label="冻结门槛")
    ax[1].axvspan(5.6615,7.2195,alpha=.08,color=PALETTE[2],label="O070 几何窗")
    ax[1].legend(loc="upper left")
    ax[1].set_xlabel("任务时间 (s)")
    finish(fig,out,"04_median","异步轮速接收：原始轴差与因果中位数","4F-1 B | B1 开发轨迹，阴影只供离线对齐；门槛含同数据校准偏差。")
    fig,ax=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for j,k in enumerate(ids):
        s=pd.read_csv(risk/(k+"-B1.csv"))
        m=s.t.between(3,9)
        for col in ["H","S","H-quality"]:
            ax[j].plot(s.t[m],s[col][m],label=col,lw=1.3)
        ax[j].axhline(.5,ls="--",c=".4")
        ax[j].set_ylabel(k+" 评分")
        ax[j].set_ylim(-.05,1.08)
    ax[0].legend(ncol=3,loc="upper right")
    ax[2].axvspan(5.6615,7.2195,alpha=.08,color=PALETTE[2])
    ax[2].set_xlabel("任务时间 (s)")
    finish(fig,out,"05_score","独立风险评分：正常起步亦出现误报","4F-1 B | B1 三轨，100 轮末权重，虚线 0.5；不是校准失效概率或 PPO 动作。")


def late(root,out):
    archive=stage(root,"audit")
    df=pd.read_csv(archive/"analysis/conditions.csv").set_index("id")
    idx=pd.read_csv(archive/"training.csv")
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    trained=[s for s in ("train_HP","train_H","train_S","train_HPP") if s in idx.model.values]
    for j,name in enumerate(trained):
        path=stage(root,name)
        desc=finished(root,name)["updates"]
        label=["H+","H","S","H+P"][j]
        edges=[k for k in (12,24,48,72) if k<=desc]
        h=[]
        for u in edges:
            e=pd.read_csv(path/f"coverage_{u:02}.csv")
            o=e[e.material=="O070"]
            h.append((o.longest.max(),o.clear40.sum()))
        for k,ax in enumerate(axes):
            width=.8/len(trained)
            ax.bar(np.arange(len(edges))+(j-(len(trained)-1)/2)*width,
                   [v[k] for v in h],width*.92,label=label)
            ax.set_xticks(np.arange(len(edges)),edges)
    axes[0].margins(y=.27)
    axes[0].legend(ncol=4,loc="upper left")
    axes[0].axhline(40,c=".45",ls=":")
    axes[0].set_ylabel("最长连续发零 (拍)")
    axes[1].set_ylabel("及时首次发零且连续 40 拍\n正余距片段数")
    axes[1].set_xlabel("累计更新数")
    finish(fig,out,"06_exploration","O070 训练覆盖：连续发零不等于策略掌握了停车",
           "4F-1 C | 累计至各固定检查点；同轨重复不是独立试验，虚线 40 拍为探索覆盖检查。")
    fig,ax=plt.subplots(1,2,figsize=(10,5))
    for a,field,title in zip(ax,["reward_confirm","reward_hold"],["首次确认回报","未中断维持回报"]):
        xx=np.arange(len(idx))
        a.bar(xx,idx[field],color=PALETTE[0 if field=="reward_confirm" else 2])
        a.set_xticks(xx,[s[6:] for s in idx.model],rotation=26)
        a.set_ylabel(title+"总和")
        a.set_ylim(0,max(1.,idx[field].max()*1.25))
        for i,value in enumerate(idx[field]):
            a.annotate(f"{value:.1f}",(i,value),xytext=(0,4),textcoords="offset points",ha="center",fontsize=8)
    finish(fig,out,"07_rewards","实际停稳与保持奖励：训练内的全部有效执行",
           "4F-1 C | HP 为 H+；只计 O070 获奖片段，不含正常场景误停。训练回报不能替代回载。")
    fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True)
    for i,m in enumerate(["D","O080"]):
        for b in ["H+","H","S"]:
            if m+"-"+b not in df.index:
                continue
            r=df.loc[m+"-"+b]
            d=pd.read_csv(archive/r.stage/(m+"-"+b+".csv"))
            a=ax[i]
            a.plot(d.t,d.prob,label=f"{b}，请求 {int(r.requests)} 拍")
        ax[i].axhline(.5,c=".3",ls="--")
        ax[i].set_ylabel(m+" 停车概率（对数）")
        ax[i].set_yscale("log")
        ax[i].set_ylim(top=8.)
        ax[i].legend(ncol=3,loc="upper right")
    ax[-1].set_xlabel("任务时间 (s)")
    finish(fig,out,"08_normal","可通行工况全程：冻结概率与实际误请求数",
           "4F-1 D | 纵轴为原始概率（对数坐标），虚线为 0.5 门槛。计数只看正需求，不用训练扰动。")
    fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for key,style in [("O070-B1","-"),("O070-M10","-."),("O070-H+","--")]:
        if key not in df.index:
            continue
        r=df.loc[key]
        d=pd.read_csv(archive/r.stage/(key+".csv"))
        x=np.load(archive/"analysis"/r.stage/(key+".npy"),mmap_mode="r")
        t=(1+np.arange(len(x)))*DT
        ax[0].plot(d.t,d.velocity,style,label=key)
        ax[1].plot(t[::10],x[::10,7:10].astype(float)@TANGENT,style)
        ax[2].plot(t[::10],1000*(.30-x[::10,5:7].max(1)),style)
    ax[0].legend(ncol=3,loc="upper left")
    ax[0].set_ylim(-.02,.32)
    for a,lab in zip(ax,["执行目标 (m/s)","坡向速度 (m/s)","后轮余距 (mm)"]):
        a.set_ylabel(lab)
        a.axvline(7.2195,c=".4",ls=":",lw=1)
    ax[2].axhline(0,c=".4",ls=":")
    ax[-1].set_xlabel("任务时间 (s)")
    ax[-1].set_xlim(3,13)
    finish(fig,out,"09_policy","危险工况：发令、车辆响应与后轮余距",
           "4F-1 D | O070；竖线为未保护首后轮。显示每 5 ms 取点，验收用全部物理步；重合时虚线在上。")
    fig,ax=plt.subplots(1,2,figsize=(10,5.6))
    base=df.loc[[k for k in df.index if k.startswith(("D-","O080-","O070-")) and
                 df.loc[k,"method"] in ("B1","R1","RH","M10","H+","H","S","B0","M10d","H+d")]]
    for a,mask,title in zip(ax,[base.contact_ok,base.pair_ok],["单轨全窗接触通过数","严格配对通过数"]):
        count=mask.groupby(base.method).sum()
        a.barh(count.index,count.values,color=PALETTE[0])
        for name,value in count.items():
            a.text(value+.04,name,str(int(value)),va="center")
        a.set_xlim(0,3.5)
        a.set_xticks([0,1,2,3])
        a.set_xlabel(title+" (条)")
    finish(fig,out,"10_contact","物理行为与证据资格分开计数",
           "4F-1 D | 每方法 D、O080、O070 各一条；d 为去纠偏。零资格不是零运动。")


if __name__=="__main__":
    root,s,out=sys.argv[1:]
    root,out=Path(root),Path(out)
    if s=="early":
        out.mkdir(exist_ok=False)
    early(root,out)
    if s=="figures":
        late(root,out)
        assert len(list(out.glob("*.pdf")))==len(list(out.glob("*.png")))==10
        write(out/"done.json",dict(ok=True,pairs=10))
