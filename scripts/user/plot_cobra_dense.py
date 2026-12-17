"""4F-1R3 thesis figures. Use receiver frames and raw extrema, not fitted interpolation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run_cobra_dense import stage, write, read, MAIN, BASE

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
    trace=data("learn","pulse_series")
    fig,ax=plt.subplots(3,1,figsize=(10,8),layout="constrained")
    for n,(method,label) in enumerate([("Z","持续发零"),("TwoPacket","仅两拍 B1"),("M11","旧 M11 自主"),("Open","从 6.75 s 持续 B1")]):
        y=trace[trace.method==method]
        style=dict(label=label,ls=["-","-","--",":"][n],color=COLORS[n])
        ax[0].step(y.packet,y.wire,where="post",**style)
        ax[1].plot(y.end_s,y.omega,**style)
        ax[2].plot(y.end_s,y.min_mm,**style)
    ax[0].set(xlim=(6.45,7.4),ylabel="实际指令 / (m/s)",ylim=(-.01,.19),title="同一首发；阴影内仅两拍分支实际恢复正驱动")
    ax[0].axvspan(6.75,6.85,color=COLORS[1],alpha=.13)
    ax[0].legend(ncol=4,fontsize=9,loc="upper center")
    ax[1].set(xlim=(6.45,8.8),ylabel="四轮绝对峰值 / (rad/s)",title="每个 50 ms 区间取全部 0.5 ms 端点的最大值，标在区间末")
    ax[1].axhline(.2,color="black",lw=.9,ls=":")
    ax[2].set(xlim=(6.45,12.45),ylabel="后轮最小余距 / mm",title="共同观察窗；虚线为入口，轮心越过后即使退回也判失败")
    ax[2].axhline(0,c="black",ls="--",lw=.9)
    for h in ax:
        h.set_xlabel("任务时刻 / s")
    save(fig,"02_pulse","第二章  |  O070：短时正驱动与持续恢复 B1 的后果")

    v=data("history","conflicts")
    fig,ax=plt.subplots(3,1,figsize=(10,7.8),layout="constrained")
    for i,r in v.iterrows():
        seg=[r.decision_s,r.response,r.feedback_s]
        x=1000*(np.array(seg)-r.decision_s)
        ax[0].plot(x,[i]*3,color="#b4bbc2",zorder=1)
        ax[0].scatter(x[0],i,color=COLORS[0],s=90,facecolors="none",label="相同已收输入" if not i else None)
        ax[0].scatter(x[1],i,color=COLORS[2],marker="|",s=160,label="物理分化" if not i else None)
        ax[0].scatter(x[2],i,color=COLORS[1],marker="s",label="首次可见新反馈" if not i else None)
    ax[0].set(yticks=range(4),yticklabels=["%.2f s"%x for x in v.decision_s],xlabel="距当前发令 / ms",xlim=(-2,53),
              ylim=(-.6,4.3),title="B1 与已排入首个零包的历史：40×23 逐值相同，队列不同")
    ax[0].legend(ncol=3,loc="upper center",fontsize=10)
    for i,(col,label) in enumerate([("delta_g","首发辅助 G-V"),("delta_u","续发效用差")]):
        ax[1].bar(np.arange(4)+.32*(i-.5),v[col],.31,label=label,color=COLORS[2-i])
    ax[1].set(ylabel="效用差",ylim=(-.85,2.55),title="三处偏好相反，6.85 s 两项同向；正值偏好发零")
    ax[1].legend(ncol=2,loc="upper left",fontsize=10)
    for i,(col,label) in enumerate([("dJ_loss","负 J"),("dAux","首发辅助"),("dCont","继续项")]):
        ax[2].bar(np.arange(4)+.21*(i-1),1000*v[col],.2,label=label)
    ax[2].set(ylabel="梯度 × 1000",xlabel="实际首发所在决策拍 / s",title="M11 末次：含原分母与系数，对限幅后 logit 求导；负梯度推高发零概率")
    ax[2].legend(ncol=3,loc="upper right")
    for h in ax[1:]:
        h.axhline(0,c="#343434",lw=.8)
        h.set(xticks=range(4),xticklabels=[f"{t:.2f}" for t in v.decision_s])
    save(fig,"03_conflict","第三章  |  O070：异步反馈与首包队列的可辨识性")

    models=[BASE,MAIN]
    if "refit" in read(root/"state.json")["stages"]:
        models+=read(stage(root,"refit")/"done.json")["models"]
    ab=data("audit","reference_decisions")
    f=ab[ab.send==6.45]
    early=data("learn","early_pairs")
    fig,ax=plt.subplots(3,1,figsize=(10,8),layout="constrained")
    ax[0].plot(early.offset,early.keep_U,"o-",label="持续发零")
    ax[0].plot(early.offset,early.open_U,"s--",label="次拍持续 B1")
    ax[0].legend(ncol=2,loc="center right")
    ax[0].set(xlabel="相对 6.45 s 决策偏移 / s",ylabel="同长后缀效用",title="11 个实测决定点（原 2 个端点与新增 9 点）")
    for i,name in enumerate(models):
        y=f[(f.model==name)&(f.offset<=.5)]
        ax[1].plot(y.offset,y.p,marker=["o","s","x"][i],ms=5,ls=["--","-",":"][i],label=name)
        loss=data("refit" if i==2 else "learn",name+"_loss")
        ax[2].plot(loss.epoch,loss.pair_cost,label=name,ls=["--","-",":"][i])
    ax[1].axhline(.5,ls=":",lw=1,c="black")
    ax[1].set(xlabel="相对 6.45 s 决策偏移 / s",ylabel="继续概率",ylim=(-.07,1.11),
              title="在同一外层续发参考上复算；并非分化后的自主概率")
    for h in ax[:2]:
        h.set_xticks(np.arange(11)/20)
    ax[1].legend(ncol=3,loc="lower right",fontsize=10)
    ax[2].set(xlabel="联合更新次数",ylabel="分组损失（对数轴）",yscale="log",
              title="各首发组权重 1/4；样本集合不同，损失数值不作为跨组排名")
    ax[2].legend(ncol=3,loc="upper right",fontsize=10)
    save(fig,"04_dense","第四章  |  稀疏与连续覆盖：局部错误是否消失")

    series=data("audit","vehicle_series")
    fig,ax=plt.subplots(4,1,figsize=(10,9),layout="constrained")
    for i,name in enumerate([*models,MAIN+"-Z"]):
        y=series[series.model==name]
        if y.empty:
            continue
        kw=dict(label=name,ls=["--","-",":","-."][i],color=COLORS[i])
        ax[0].plot(y.t,y.p,marker=".",**kw)
        ax[1].step(y.t,y.wire,where="post",**kw)
        ax[2].plot(y.t+.05,y.min_mm,**kw)
        ax[3].plot(y.t+.05,y.speed,**kw)
    ax[0].axhline(.5,ls=":",lw=.8,c="black")
    ax[0].set(ylabel="原始请求概率",ylim=(-.06,1.38),title="本车已收帧独立推断；Z 的原始概率仅为影子输出")
    ax[0].legend(ncol=4,fontsize=9,loc="upper center")
    ax[1].set(ylabel="执行指令 / (m/s)",title="Dense 与 Mask 实发和物理曲线重合；零速目标不表示车体已静止")
    for h in ax[:2]:
        h.set(xlim=(6.3,7.65),xlabel="任务时刻 / s")
    ax[2].axhline(0,ls="--",lw=1,c="#8e2626")
    ax[2].set(ylabel="后轮最小余距 / mm",title="每 50 ms 区间内后轮最小余距及区间平均质心进展")
    ax[3].set(ylabel="进展速度 / (m/s)")
    for h in ax[2:]:
        h.set(xlim=(6.3,12.45),xlabel="任务时刻 / s")
    save(fig,"05_loop","第五章  |  O070 自主车与同首发 Z 的真实闭环")

    q=trace[trace.method.isin(["Z","TwoPacket"])]
    fig,ax=plt.subplots(3,1,figsize=(10,7.6),layout="constrained")
    for method,label in [("Z","持续发零 Z"),("TwoPacket","只漏两拍")]:
        y=q[q.method==method]
        ax[0].plot(y.end_s,y.s_mm,label=label)
        ax[1].plot(y.end_s,y.omega,label=label)
    ax[0].legend(ncol=2,loc="upper right")
    ax[0].set(xlim=(6.45,36.45),ylabel="沿坡净位移 / mm",xlabel="任务时刻 / s",title="以上坡为正，位置以发零时为零点")
    ax[1].axhline(.2,color="#8d2424",ls="--")
    ax[1].set(xlim=(9.05,36.45),ylim=(0,.32),xlabel="任务时刻 / s",
              ylabel="绝对峰值 / (rad/s)",title="各 50 ms 的四轮绝对峰值，展示两车确认后的共同时间段")
    for i,name in enumerate(models):
        y=f[(f.model==name)&(f.segment=="tail")]
        ax[2].step(y.offset,(y.p<=.5).cumsum(),label=name,where="post",ls=["--","-",":"][i])
    ax[2].set(ylabel="累计漏请求 / 拍",xlabel="距 6.45 s 首包 / s",title="同一 Z 参考后 480 拍回放，仅为决策诊断")
    ax[2].legend()
    save(fig,"05_hold","第五章  |  物理越限与自主续发错误分别判定")
    write(out/"done.json",dict(ok=True,names=names))
