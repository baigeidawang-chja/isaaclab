"""Chapter exhibits. Plot decimation is not used by any decision or verdict."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run_cobra_timing import stage, read, write
from analyze_cobra_first import Trace

COLORS=["#475769","#007e76","#c45f28","#194a98","#9b3770","#76519b"]
METHODS=["M00","M01","M10-R2","M11"]


def render(root,out):
    plt.rcParams.update({"font.family":"WenQuanYi Micro Hei","axes.unicode_minus":False,
        "pdf.fonttype":42,"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
        "axes.grid":True,"axes.axisbelow":True,"grid.alpha":.22,"axes.titlelocation":"left",
        "legend.frameon":False,"lines.linewidth":1.55,"axes.prop_cycle":plt.cycler(color=COLORS)})
    def get(stage_name,filename):
        return pd.read_csv(stage(root,stage_name)/(filename+".csv"))

    figures=[]
    def save(fig,name,title):
        fig.suptitle(title,fontsize=15,fontweight="bold")
        fig.savefig(out/(name+".png"),dpi=300)
        fig.savefig(out/(name+".pdf"))
        plt.close(fig)
        figures.append(name)

    r=get("signals","mechanics")
    f=r[r.window=="short"]
    fig,ax=plt.subplots(3,1,figsize=(10,8),layout="constrained")
    for j,(column,label,threshold) in enumerate([("dmin_mm","后轮最小余距 / mm",0),
                                                   ("post_peak","确认后轮速绝对峰值 / (rad/s)",.2)]):
        h=ax[j]
        h.axhline(threshold,c="#ac352e",ls="--",lw=1)
        h.plot(f.send_s,f[column],lw=.8,color="#849098")
        for passed,color,symbol in [(True,COLORS[1],"o"),(False,COLORS[2],"x")]:
            t=f[f.strict_hold==passed]
            h.scatter(t.send_s,t[column],s=43,color=color,marker=symbol,label="短窗通过" if passed else "短窗未通过")
        h.set(ylabel=label,xlabel="实际发零时刻 / s")
        h.set_xticks(np.arange(5.75,7.21,.10))
    ax[0].legend(ncol=2)
    ax[0].set_title("30 个相邻首发点；虚线分别为入口与 0.20 rad/s 轮速容差")
    h=ax[2]
    detail=[]
    first=Trace(stage(root,"long"),"O070-Long115")
    z=Trace(stage(root,"main"),"O070-M11-Z")
    for i,(tr,label) in enumerate([(first,"5.75 s 参考"),(z,"6.45 s 同首发 Z")]):
        j=tr.k*100
        margin=1000*(.30-tr.x[j:,5:7].astype(float).max(axis=1))
        om=abs(tr.x[j:,11:15]).max(axis=1)
        a=pd.DataFrame(dict(case=label,t=np.arange(1,601)/20,margin=margin.reshape(-1,100).min(1),
                     speed=om.reshape(-1,100).max(1),s=(tr.pos[j+100::100]-tr.pos[j])*1000))
        detail.append(a)
        h.plot(a.t,a.margin,label=label)
    pd.concat(detail).to_csv(out/"diagnostic_series.csv",index=False)
    h.set(xlabel="距发零 / s",ylabel="逐 50 ms 最小余距 / mm",ylim=(0,180))
    h.legend(ncol=2,loc="lower right")
    h.set_title("外层续发 30 s：5.75 s 最小余距 136.53 mm，8.8535 s 确认后无中断")
    save(fig,"02_boundary","第二章  |  O070 持续发零的物理边界：余距为正不等于保持通过")

    sig=get("signals","available")
    fig,ax=plt.subplots(3,1,figsize=(10,8),layout="constrained",height_ratios=[1,1,1.2])
    for m in ("D","O080","O070"):
        u=sig[(sig.medium==m)&(sig.wheel=="front_left")&(sig.t<=6.6)]
        ax[0].plot(u.t,u.imu_ax,marker=".",label=m)
    ax[0].axvline(5.6615,c="#343434",ls=":")
    ax[0].axvline(5.70,c=COLORS[3],ls="--")
    ax[0].set(ylabel="纵向比力 / (m/s²)",xlabel="决策时刻 / s")
    ax[0].legend(ncol=3)
    ax[0].set_title("前轮 5.6615 s 入带（点线），首个合规决策 5.70 s（虚线）")
    for i,w in enumerate(["front_left","front_right","rear_left","rear_right"]):
        u=sig[(sig.medium=="O070")&(sig.wheel==w)&(sig.t==5.70)].iloc[0]
        ax[1].plot([u["sample"],u.received,5.70],[i]*3,c=COLORS[i])
        ax[1].scatter([u["sample"]],[i],marker="o",c=COLORS[i])
        ax[1].scatter([u.received],[i],marker="s",c=COLORS[i])
    ax[1].set(yticks=range(4),yticklabels=["FL","FR","RL","RR"],xlabel="任务时间 / s",ylim=(-.6,3.6))
    ax[1].axvline(5.6615,c="#343434",ls=":")
    ax[1].axvline(5.70,c=COLORS[3],ls="--")
    ax[1].set_title("5.70 s 所用编码器：圆点采样、方点接收；仅 FL 在入带后采样，三轨量化轮速相同")
    rank=get("signals","rank_summary")
    for n,kind in enumerate(["fit","blocked"]):
        v=rank[rank.scope==kind]
        bars=ax[2].bar(np.arange(4)+(-.18 if n==0 else .18),v.correct/v.n,.34,label="已见" if n==0 else "分段留出")
        ax[2].bar_label(bars,labels=[f"{i}/{j}" for i,j in zip(v.correct,v.n)],fontsize=10)
    ax[2].set(xticks=range(4),xticklabels=["单帧","历史","质量仅筛选","仅质量"],ylabel="非平局相邻排序正确占比",ylim=(0,1.28))
    ax[2].set_title("六段留出仍有历史重叠；排除 1.95 s 重叠后每折可训练数均为 0")
    ax[2].legend(ncol=2,loc="upper center")
    save(fig,"03_sensing","第三章  |  入带反馈与轮询相位混淆")

    g=get("learn","gradients")
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for i,m in enumerate(METHODS):
        y=get("learn",m+"_distribution")
        q=y[(y.epoch==200)&(y.medium=="O070")&(y.tick>=114)]
        ax[0,0].plot(q.send,q.mass,marker=["o","+","x","s"][i],ms=4,label=m,ls=["-",":","--","-."][i])
        e=g[(g.method==m)&(g.epoch==200)]
        v=e.groupby("offset").p.apply(lambda u:(u>.5).sum())
        ax[0,1].bar(np.arange(4)+.19*(i-1.5),v,.18,label=m)
        v=e[e.offset==4]
        ax[1,0].scatter(np.arange(4)+.09*(i-1.5),v.p,label=m)
        ax[1,1].scatter(np.arange(4)+.09*(i-1.5),v.d_raw.abs(),label=m)
    ax[0,0].set(title="O070 首次发令概率质量（非成功率）",xlabel="发令时刻 / s",ylabel="概率质量")
    ax[0,0].legend(fontsize=9)
    ax[0,1].set(title="16 对偏好均为继续，恒继续也能全对",xticks=range(4),xticklabels=["0","0.5","2","4"],
                xlabel="发零后决策偏移 / s",ylabel="继续正确数 / 4",yticks=range(5))
    for h in ax[1]:
        h.set(xticks=range(4),xticklabels=["6.10","6.45","6.65","6.85"],xlabel="首发时刻 / s")
    ax[1,0].axhline(.5,c="#922",ls="--")
    ax[1,0].set(title="4 s 点：对数损失纠正四处误解除",ylabel="继续概率")
    ax[1,0].legend(ncol=2,loc="center left",bbox_to_anchor=(0,.28),fontsize=9)
    ax[1,1].set(title="4 s 点：输出限幅前的逐对梯度",ylabel="损失对原始输出的绝对导数",yscale="log")
    save(fig,"04_learning","第四章  |  两项改进的独立对照：联合训练第 200 次更新")

    fig,ax=plt.subplots(4,1,figsize=(11,9),layout="constrained",sharex=True)
    old=stage(root,"history")
    oldroot=type(root)(read(root/"preregistration.json")["old"])
    night=type(root)(read(oldroot/"preregistration.json")["old"])
    curves=[]
    tracks=[("B1",Trace(stage(night,"start"),"O070-B1")),
            ("M00",Trace(stage(oldroot,"playC"),"O070-CF-HC")),
            ("M11",Trace(stage(root,"main"),"O070-M11")),("M11-Z",z)]
    for i,(name,tr) in enumerate(tracks):
        y=tr.d.copy()
        n=min(250,len(tr.x)//100)
        y=y.iloc[:n].copy()
        y["method"]=name
        y["min_margin_mm"]=1000*(.30-tr.x[:n*100,5:7].astype(float).reshape(n,100,2).max(axis=(1,2)))
        y["peak_abs_rad_s"]=abs(tr.x[:n*100,11:15]).reshape(n,100,4).max(axis=(1,2))
        y["end_s"]=y.t+.05
        if not i:
            y["prob"]=np.nan
        curves.append(y[["method","t","end_s","velocity","min_margin_mm","peak_abs_rad_s","prob"]])
        props=dict(label=name,color=COLORS[i],ls=["--",":","-","-."][i],lw=[1.35,2.,1.55,1.3][i])
        if i:
            ax[0].plot(y.t,y.prob,**props)
        ax[1].step(y.t,y.velocity,where="post",**props)
        ax[2].plot(y.end_s,y.min_margin_mm,**props)
        ax[3].plot(y.end_s,y.peak_abs_rad_s,**props)
    pd.concat(curves).to_csv(out/"closed_loop.csv",index=False,na_rep="NA")
    ax[0].set(ylabel="原始请求概率",title="M11：6.40 s 请求，6.45 s 发零，6.70 s 撤销，6.75 s 恢复正指令")
    ax[0].axhline(.5,c="#555",ls=":",lw=1)
    ax[1].set(ylabel="执行指令 / (m/s)")
    ax[1].legend(ncol=4,loc="upper left",fontsize=10)
    ax[2].set(ylabel="后轮余距 / mm",ylim=(-260,190),title="余距为负即曾越界；B1 超出纵轴下界的后段仅见源表")
    ax[2].axhline(0,c="#922",ls=":")
    ax[3].axhline(.2,c="#922",ls=":")
    ax[3].set(ylabel="轮速绝对峰值 / (rad/s)",xlabel="任务时间 / s（50 ms 区间最小余距及轮速峰值标于区间末）",
              xlim=(5.4,12.45))
    for h in ax:
        h.axvspan(6.45,6.75,alpha=.09,color=COLORS[2])
        h.axvline(7.6035,c="#888",ls=":",lw=1)
    save(fig,"05_closed","第五章  |  O070 自主与同首发外层续发 Z：竖线为 M11 后轮首次越界")

    fig,ax=plt.subplots(3,1,figsize=(10,8),layout="constrained")
    q=get("learn","reference_prob")
    target=q[q.ref_send==6.45]
    h=ax[0]
    h.plot(target.offset,target.M11,label="M11 在 Z 上回放")
    h.axvline(1.95,c="#777",ls=":",label="首决策帧移出")
    h.axhline(.5,c="#922",ls="--",lw=1)
    h.scatter([0,.5,2,4],g[(g.method=="M11")&(g.epoch==200)&(g.send==6.45)].p,c=COLORS[2],s=35,label="已训练决定点",zorder=5)
    h.set(ylabel="请求概率",xlim=(-.08,5),ylim=(-.05,1.32),title="6.45 s 发零：首次撤销在 +0.25 s，早于历史窗口移出")
    h.legend(ncol=3,loc="upper right",fontsize=10)
    for i,d in enumerate(detail):
        ax[1].plot(d.t,d.speed,label=d.case.iat[0])
        ax[2].plot(d.t,d.s,label=d.case.iat[0])
    ax[1].axhline(.2,c="#922",lw=1,ls="--")
    ax[1].set(ylabel="轮速峰值 / (rad/s)",xlim=(3,30),ylim=(0,max(.29,max(u.speed[u.t>=3].max() for u in detail)*1.15)),
              title="外层持续发零：仅看第 3 至 30 s，逐 50 ms 取四轮原始绝对峰值")
    ax[1].legend(ncol=2,loc="upper right",fontsize=10)
    ax[2].set(xlim=(0,30),ylabel="质心相对位移 / mm",xlabel="相对实际首发时间 / s",title="沿坡向上为正；速度容差不等于位置保持")
    save(fig,"05_hold","第五章  |  点上偏好、持续请求和物理保持是不同问题")
    write(out/"done.json",dict(ok=True,figures=figures))
