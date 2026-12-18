"""Paper figures; only display subsampling, never score subsampling."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_cobra_renew import Trace, digest, stage, finished, csv, read, K, N
from verify_cobra_renew import AX

COL=["#185889","#bf4227","#087e67","#7c4596","#A57306"]


def analyze(root,s,out):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,
        "pdf.fonttype":42,"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
        "axes.axisbelow":True,"legend.frameon":False,"axes.labelcolor":"#193641","text.color":"#193641"})
    outputs=[]
    def draw(fig,name,title,table):
        for ax in fig.axes:
            ax.grid(True,alpha=.17)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="upper left",bbox_to_anchor=(1.005,1),fontsize=9)
        fig.suptitle(title,fontsize=13,fontweight="bold")
        fig.tight_layout(rect=(.01,.01,.98,.98))
        fig.savefig(out/(name+".png"),dpi=300,bbox_inches="tight")
        fig.savefig(out/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
        csv(out,name,table)
        outputs.append(name)

    audit=stage(root,"audit")
    all_rows=pd.read_csv(audit/"all_trials.csv")
    data=all_rows.query("batch in ['coarse','refine','vary']")
    fig,a=plt.subplots(1,2,figsize=(10,4.2))
    def failures(r):
        if r.motion:
            return "运动通过"
        if r.reentry:
            return "几何再入"
        if not r.exclusive:
            return "未排他退净"
        return "确认后超限" if np.isfinite(r.motion_break) else "未完成确认"
    df=data.apply(failures,axis=1).value_counts()
    counts=dict(旧示范=data.usable.sum(),运动恢复=data.motion.sum(),整窗接触=data.contact.sum(),完整候选=data.teacher.sum())
    for ax,values,title in zip(a,[counts,df.to_dict()],["各层独立统计（可重叠）","运动结果（互斥）"]):
        bars=ax.barh(list(values),list(values.values()),color=COL[:len(values)],height=.62)
        ax.bar_label(bars,padding=4)
        ax.set(xlabel="实测分支数",xlim=(0,55),title=title)
    draw(fig,"01_layers","历史 P01 非零分支  |  同一入口，51 条轨迹，15 s 全窗",data.assign(classification=data.apply(failures,axis=1)))

    w=pd.read_csv(stage(root,"evidence")/"windows.csv")
    fig,a=plt.subplots(2,2,figsize=(11,6.5))
    picks=[]
    for ax,(name,i) in zip(a.flat,[("N076",2),("restartB_stop",0),("N048",None),("N096",3)]):
        v=w[w.key=="O070-P01_"+name]
        if i is None:
            i=int(v.wheel.iloc[0])
        v=v[v.wheel==i]
        v=v[v.event==v.event.min()]
        picks.append(v)
        col="omega" if name=="N096" else "up_N"
        ax.plot(v.offset_ms,v[col],color=COL[0],marker=".",lw=1.2)
        ax.axhline(.20 if col=="omega" else .01,ls="--",color=COL[1],lw=1)
        ax.axvline(0,ls=":",color="gray")
        label=["FL","FR","RL","RR"][i]
        ev=v[v.offset_ms==0].rel_s.iloc[0]
        ax.set(title=f"{name} · {label} · {ev:.4f} s",xlabel="相对事件 / ms",
               ylabel="轮速 / (rad/s)" if col=="omega" else "上游 Z 承载 / N")
    draw(fig,"02_contact","同轨迹重放  |  三例承载缺口与一例真实轮速越限（0.5 ms 端点）",pd.concat(picks))

    pool=all_rows.query("batch in ['coarse','refine','vary','supplement']")
    n=finished(root,"labels")["nstar"]
    fig,a=plt.subplots(2,1,figsize=(9,6.5))
    for ax,col,lab in zip(a,["clearance_mm","over_mm"],["末端最小净空 / mm","退净后最大过退 / mm"]):
        for i,(name,v) in enumerate([("未达运动条件",pool[~pool.motion]),("运动通过",pool[pool.motion])]):
            ax.scatter(v.R,v[col],s=24,color=COL[1-i],label=name,alpha=.78,marker="x" if not i else "o")
        ax.axvline(n,color=COL[2],ls="--",label=f"定时 {n} 包")
        ax.axhline(0,lw=.7,color="#999999")
        ax.set(xlabel="反向实发 / 包",ylabel=lab)
    draw(fig,"03_selection",f"P01  |  {len(pool)} 条开发动作（缺失过退值不绘制，同包数可能重合）",pool)

    if "fit" in read(root/"state.json")["stages"]:
        fig,a=plt.subplots(3,1,figsize=(10,7.6))
        logs=[]
        for i,phase in enumerate(["fit","tune"]):
            if phase not in read(root/"state.json")["stages"]:
                continue
            loss=pd.read_csv(stage(root,phase)/"loss.csv")
            logs.append(loss.assign(phase=phase))
            a[0].semilogy(loss.step,loss.loss,color=COL[i],label=phase+" 目标值")
            a[1].plot(loss.step,loss.gradient,color=COL[i],label=phase+" 裁剪前")
        a[0].set(ylabel="分组 BCE 与尾部损失",xlabel="累计更新步")
        a[1].set(ylabel="梯度范数",xlabel="累计更新步")
        p=pd.read_csv(stage(root,"fit")/"probabilities.csv")
        v=p[p.key==p.key.iloc[0]].iloc[:60]
        csv(out,"04_examples",v)
        a[2].step(v.j,v.p,where="post",label="预测 P(R)",color=COL[0])
        b=v[v.weight>0]
        a[2].scatter(b.j,b.target,marker="x",label="有权重的实发标签",color=COL[1])
        a[2].set(xlabel="提议拍 j（兑现于 j+1）",ylabel="反向概率",ylim=(-.12,1.12))
        draw(fig,"04_fit","实测序列监督  |  全批次训练及首版无中断教师前 60 拍（非独立测试）",pd.concat(logs))
    main=all_rows.query("batch=='main'")
    if main.empty:
        return dict(outputs=outputs,missing="no main")
    network=pd.read_csv(audit/"network.csv")
    traces={}
    table=[]
    for r in main.query("entry=='P01'").itertuples():
        t=Trace(Path(r.path),r.key)
        traces[r.role]=t
        x=t.x[99::100]
        table.append(pd.DataFrame(dict(role=r.role,end_s=(np.arange(len(x))+1)/20,
            M1=t.d.M1,net_mm=(t.pos[N]-x[:,:3]@AX)*1000,v_mm_s=x[:,7:10]@AX*1000,
            front_mm=1000*(.30-x[:,3:5].max(1)),rear_mm=1000*(.30-x[:,5:7].max(1)),
            **{k:x[:,11+i] for i,k in enumerate(["FL","FR","RL","RR"])})))
    table=pd.concat(table)
    if "L" in traces:
        fig,a=plt.subplots(3,1,figsize=(10,7),sharex=True)
        t=traces["L"]
        v=table.query("role=='L'")
        a[0].step(t.d.t,t.d.M1,where="post",color=COL[0],label="实发 M1")
        a[0].set_ylabel("报文 / (0.1 rpm)")
        a[1].plot(v.end_s,v.v_mm_s,color=COL[1],label="沿坡速度")
        a[1].set_ylabel("速度 / (mm/s)")
        a[2].plot(v.end_s,v.front_mm,color=COL[2],label="前轮")
        a[2].plot(v.end_s,v.rear_mm,color=COL[3],label="后轮")
        a[2].axhline(0,color="gray",ls="--")
        a[2].set(ylabel="上游余距 / mm",xlabel="任务时间 / s")
        for ax in a:
            ax.axvline(6.85,color="gray",ls=":")
            ax.axvline(36.85,color="gray",ls="--")
            ax.set_xlim(0,51.85)
        draw(fig,"05_handoff","P01-L  |  首次制动 6.85 s，交接 36.85 s（指令拍首、响应拍末）",v)
        fig,a=plt.subplots(3,1,figsize=(10,7))
        for i,role in enumerate(["Z","T","L"]):
            v=table[(table.role==role)&(table.end_s>36.85)]
            dt=v.end_s-36.85
            a[0].step(dt-.05,v.M1,where="post",color=COL[i],label=role,ls=["-","--",":"][i])
            a[1].plot(dt,v.net_mm,color=COL[i],label=role)
            a[2].plot(dt,v.RR,color=COL[i],label=role)
        for ax,title,end in zip(a,["报文 / (0.1 rpm)","后撤 / mm","右后轮速 / (rad/s)"],[3.2,15,4]):
            ax.set(xlabel="交接后 / s",ylabel=title,xlim=(0,end))
        draw(fig,"06_motion","P01  |  全零 Z、强定时 T、冻结 GRU L（响应每 50 ms 取末点）",table)

    panel=all_rows.query("(batch=='main' and role in ['T','L']) or batch=='interrupt'").copy()
    if len(panel):
        panels=panel.assign(label=panel.entry+" · "+panel.role)
        fig,a=plt.subplots(2,1,figsize=(11,6.6),sharex=True)
        colors=[COL[2] if ok else COL[1] for ok in panels.motion]
        bars=a[0].bar(panels.label,panels.R,color=colors,width=.6)
        a[0].bar_label(bars,padding=3)
        a[0].set(ylabel="真实反向报文 / 包",ylim=(0,max(2,panels.R.max()*1.18)))
        bars=a[1].bar(panels.label,panels.clearance_mm,color=colors,width=.6)
        a[1].bar_label(bars,fmt="%.2f",padding=4)
        a[1].axhline(0,color="black",lw=.8)
        a[1].margins(y=.26)
        a[1].set_ylabel("末端净空 / mm")
        a[1].tick_params(axis="x",rotation=28)
        draw(fig,"07_transfer","冻结后各入口与 5 拍覆盖  |  绿色：运动条件通过，红色：未通过",panels)

    if "interrupt" in set(all_rows.batch):
        cover=pd.read_csv(stage(root,"interrupt")/"dispatch.csv")
        normal=pd.read_csv(stage(root,"main")/"dispatch.csv")
        v=pd.concat([normal.query("key=='O070-P01_L'"),cover])
        fig,a=plt.subplots(3,1,figsize=(10,7),sharex=True)
        for i,role in enumerate(["L","T5","count5","L5"]):
            d=v[v.role==role]
            if role in ("L","L5"):
                a[0].step(d.j,d.p,where="post",color=COL[i],label=role,ls="-" if role=="L5" else "--")
            a[1].step(d.j,d.M1/(-128)+i*1.35,where="post",color=COL[i],label=role)
            a[2].step(d.j,(d.M1<0).cumsum(),where="post",color=COL[i],label=role,
                      ls=["-",":","--","-."][i])
        a[0].axhline(.5,lw=.8,color="grey",ls=":")
        a[0].set_ylabel("提议 P(R)")
        a[1].set_yticks([.5+i*1.35 for i in range(4)],["L","T5","count5","L5"])
        a[1].set_ylabel("实发（各行低 H / 高 R）")
        a[2].set(ylabel="累计实发反向包",xlabel="恢复拍 j（50 ms/拍，提议于下一拍兑现）",xlim=(0,66))
        for ax in a:
            ax.axvspan(n//2,n//2+5,color="#e8af20",alpha=.18)
        draw(fig,"08_cover","P01  |  同一指定覆盖区间（阴影），提议与执行分离",v)
    return dict(outputs=outputs,source=digest(audit/"all_trials.csv"))
