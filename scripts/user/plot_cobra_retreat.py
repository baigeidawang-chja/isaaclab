"""4F-2A paper panels. All acceptance statistics use unthinned raw endpoints."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_cobra_retreat import stage,read,finished,Trace,K,N,packet_trace,csv,write,a

C=["#185689","#AC3419","#088378","#714880"]
W=["FL","FR","RL","RR"]


def plot(root,out):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,
        "pdf.fonttype":42,"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
        "axes.axisbelow":True,"legend.frameon":False,"axes.labelcolor":"#193641","text.color":"#193641"})
    folder=stage(root,"audit")
    frame=pd.read_csv(folder/"all_trials.csv")
    diag=pd.read_csv(folder/"causes.csv")
    m=finished(root,"rank")["nstar"]
    has="main" in read(root/"state.json")["stages"]
    head=frame[(frame.batch=="main")&(frame.entry=="P01")] if has else frame[frame.role.isin(["Z","N%03d"%m])]
    cases={}
    for r in head.itertuples():
        label=r.role if has or r.role=="Z" else "T"
        if label in ("Z","T","L"):
            cases[label]=Trace(stage(root,r.batch),r.key)
    label="L" if has else "T"
    t=cases[label]
    identified="冻结网络 L" if has else f"失败定时对照 T（{m} 包，无学习模型）"
    u=packet_trace(t)
    dt=.0005
    rec=(np.arange(30000)+1)*dt
    clk=(np.arange(len(t.x))+1)*dt
    steps=np.arange(1037)*.05
    release=float(head[head.key==t.key].iloc[0].first_H)
    outputs=[]
    def line(ax,x,y,color=C[0],label=None,**kw):
        ax.plot(x,y,label=label,color=color,lw=1.2,**kw)
    def draw(fig,name,title):
        for ax in fig.axes:
            ax.grid(True,alpha=.18)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="upper left",bbox_to_anchor=(1.01,1),fontsize=8)
        fig.suptitle(title,fontsize=13,fontweight="bold")
        fig.tight_layout(rect=(.01,.01,.98,.98))
        fig.savefig(out/(name+".png"),dpi=300,bbox_inches="tight")
        fig.savefig(out/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
        outputs.append(name)

    fig,axes=plt.subplots(4,1,figsize=(10,8))
    flow=dict(time_s=steps,wire=t.d.M1,velocity=(t.x[99::100,7:10]@a.TANGENT),
              front=1000*(.30-t.x[99::100,3:5].max(1)),rear=1000*(.30-t.x[99::100,5:7].max(1)))
    csv(out,"01_flow",flow)
    line(axes[0],steps,u[:,0],drawstyle="steps-post")
    axes[0].set_ylabel("实发目标 (rad/s)")
    line(axes[1],clk,t.x[:,7:10]@a.TANGENT)
    axes[1].set_ylabel("沿坡速度 (m/s)")
    for i,ax in enumerate(axes[2:]):
        for k,w in enumerate(["front","rear"]):
            line(ax,steps+.05,flow[w],C[k],["最前轮","较前后轮"][k])
        ax.axhline(0,color=".4",lw=.8)
        ax.set_ylabel("上游净空 (mm)")
        ax.set_xlabel("全局任务时间 (s)" if not i else "交接局部 · 全局任务时间 (s)")
    for ax in axes:
        for tm in (t.front,6.85,36.85):
            ax.axvline(tm,lw=1,ls="--",color=".4")
        ax.set_xlim(0,51.85)
    axes[-1].set_xlim(36.55,37.6)
    axes[-1].set_ylim(-120,95)
    draw(fig,"01_flow","P01 · "+identified+"｜虚线：前轮入带、撤权生效和连续交接")

    fig,arr=plt.subplots(6,2,figsize=(11,10),sharex="col")
    blocks=[]
    for k,tm in enumerate([.05,release]):
        loc=(rec>=tm-.05)&(rec<=tm+.25)
        time=(rec[loc]-tm)*1000
        xx=t.x[N:][loc]
        target=u[K:,0].repeat(100)[loc]
        line(arr[0,k],time,target,C[0],"实发")
        line(arr[0,k],time,xx[:,23],C[1],"斜坡")
        arr[0,k].set_title(("首次 R" if not k else "首次转 H")+f"：恢复 {tm:.2f} s")
        block=dict(window=k,dt_ms=time,target=target,ramp=xx[:,23])
        for i,col in enumerate([11,39,27,35]):
            for l in range(4):
                val=xx[:,col+l]*(1 if i==0 else 1000)
                line(arr[1+i,k],time,val,C[l],W[l] if i==0 else None)
                block[f"col{col}_{W[l]}"]=val
        block["mm_s"]=1000*(xx[:,7:10]@a.TANGENT)
        line(arr[5,k],time,block["mm_s"],C[1])
        blocks.append(pd.DataFrame(block))
        arr[-1,k].set_xlabel("相对实发切换时间 (ms)")
        for ax in arr[:,k]:
            ax.axvline(0,ls=":",color=".35")
    csv(out,"02_wheels",pd.concat(blocks))
    for ax,name in zip(arr[:,0],["目标 (rad/s)","轮速 (rad/s)","积分 (mN·m)","请求 (mN·m)","提交 (mN·m)","质心 (mm/s)"]):
        ax.set_ylabel(name)
    draw(fig,"02_wheels","P01 · "+identified+"｜四轮同令，逐 0.5 ms 端点")

    fig,axes=plt.subplots(5,1,figsize=(10,9),sharex=True)
    dd=lambda q:(q.pos[N]-q.pos[N+1:])*1000
    data=dict(relative_s=rec[99::100])
    for i,id_ in enumerate(cases):
        v=cases[id_]
        vals=[dd(v),dd(v)-dd(cases["Z"]),1000*(.30-v.x[N:,3:5].max(1)),
              1000*(.30-v.x[N:,5:7].max(1)),(v.z[N:,:,0]>.01).sum(1).reshape(-1,100).min(1)]
        for j,arr in enumerate(vals):
            data[id_+str(j)]=arr[99::100] if j!=4 else arr
            line(axes[j],rec if j!=4 else data["relative_s"],arr,C[i],id_ if j==0 else None,
                 ls=["-","--",":"][i])
    csv(out,"03_pair",data)
    for ax,name in zip(axes,["退行 (mm)","相对 Z (mm)","前轮净空 (mm)","后轮余距 (mm)","上游支撑轮数"]):
        ax.set_ylabel(name)
    axes[-1].set_xlabel("交接后 (s)；支撑轮数为每个 50 ms 区间内的最小值")
    axes[2].axhline(0,color=".35",ls=":")
    draw(fig,"03_pair","P01｜全零 Z 与定时 T"+("、网络 L" if has else "；无合格示范，L 未运行"))

    diag=diag.rename(columns={"simultaneous_ms":"joint_hold_span_ms"})
    sub=frame[frame.batch.isin(["coarse","refine","vary"])].merge(diag,on="id",validate="1:1",suffixes=("","_audit"))
    assert (sub.joint_hold_span_ms<=sub.hold_ms).all()
    assert (sub.loc[sub.confirm_s.notna(),"joint_hold_span_ms"]>=500).all()
    csv(out,"04_candidates",sub)
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    for i,(batch,part) in enumerate(sub.groupby("batch")):
        for j,col in enumerate(["clearance_mm","joint_hold_span_ms","over_mm"]):
            axes[j].scatter(part.R,part[col],s=26,marker=["o","s","^"][i],color=C[i],alpha=.8,
                            label=batch if not j else None)
    for j,ax in enumerate(axes):
        ax.set_ylabel(["末净空 (mm)","最长同时达标 (ms)","退净后多退 (mm)"][j])
        ax.axvline(m,lw=1,color=".3",ls="--")
    axes[0].axhline(0,color=".3",ls=":")
    axes[1].axhline(500,color=".3",ls=":")
    axes[-1].set_xlabel("实际反向包数；未退净的过退量为 NA")
    draw(fig,"04_candidates",f"P01｜{len(sub)} 条动作分支（同前缀）｜虚线 N*={m}，500 ms 仅为确认门槛")

    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    gap=pd.read_csv(folder/"gaps.csv")
    gap=gap[gap.id==head[head.key==t.key].iloc[0].id]
    csv(out,"05_gaps",gap)
    csv(out,"05_endpoints",dict(s=rec,omega_max=abs(t.x[N:,11:15]).max(1),
        speed_mm_s=1000*np.hypot(t.x[N:,7:10].astype(float)@a.TANGENT,t.x[N:,8]),
        **{w:t.z[N:,i,0] for i,w in enumerate(W)}))
    z=t.z[N:,:,0]
    for i,w in enumerate(W):
        bad=(z[:,i]<=.01)&(rec>release)
        axes[0].scatter(rec[bad],np.full(bad.sum(),i),s=10,color=C[i])
    axes[0].set_yticks(range(4),W)
    axes[0].set_ylim(-.5,3.5)
    axes[0].set_ylabel("上游载荷缺口")
    line(axes[1],rec,abs(t.x[N:,11:15]).max(1))
    axes[1].axhline(.2,color=C[1],ls="--")
    axes[1].set_ylim(0,.32)
    axes[1].set_ylabel("最大轮速模 (rad/s)")
    speed=t.x[N:,7:10].astype(float)
    line(axes[2],rec,1000*np.hypot(speed@a.TANGENT,speed[:,1]))
    axes[2].set_ylim(0,12)
    axes[2].axhline(10,color=C[1],ls="--")
    axes[2].set_ylabel("坡面速率 (mm/s)")
    axes[2].set_xlim(release,15)
    axes[2].set_xlabel("交接后 (s)；转零后放大，超过纵轴的过渡段仍参与审核")
    draw(fig,"05_gaps","P01 · "+identified+"｜支撑缺口与速度分项（红虚线为速度门槛）")

    if not has:
        fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
        seq=sub[sub.batch=="vary"].reset_index(drop=True)
        csv(out,"06_segments",seq)
        for j,col in enumerate(["post_speed_only_ms","joint_hold_span_ms"]):
            axes[0].bar(seq.index+(j-.5)*.36,seq[col]/1000,.36,color=C[j],
                        label=["仅速度","全部同时"][j])
        axes[0].set_ylabel("最长达标 (s)")
        axes[1].bar(seq.index,seq.bad5_support*.5,color=C[2])
        axes[1].set_yscale("log")
        axes[1].set_ylabel("末 5 s 缺上游支撑 (ms，对数)")
        axes[1].set_xticks(seq.index,seq.role,rotation=46,ha="right")
        draw(fig,"06_segments","P01｜非理想历史：末次转零后的连续达标，与末段上游载荷缺口")
    else:
        fig,axes=plt.subplots(3,1,figsize=(10,7))
        losses=pd.concat([pd.read_csv(stage(root,k)/"loss.csv") for k in ("fit","tune")
                          if k in read(root/"state.json")["stages"]])
        csv(out,"07_loss",losses)
        line(axes[0],losses.step,losses.loss)
        axes[0].set_yscale("log")
        axes[0].set_xlabel("更新步")
        axes[0].set_ylabel("加权损失")
        p=pd.read_csv(folder/"policy.csv")
        for j,case in enumerate(("dev","dev2","main")):
            b=p[p.id==case+"/O070-P01_L"]
            if len(b):
                line(axes[1],b.j*.05,b.online,C[j],case)
                line(axes[2],b.j*.05,b.sent.astype(int),C[j],ls=["-","--",":"][j])
        axes[1].set_ylabel("反向概率")
        axes[2].set_ylabel("实发 R")
        axes[2].set_xlabel("交接后 (s)")
        draw(fig,"07_learning","训练与 P01 真实闭环｜决策后一拍发令")
        fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
        b=frame[(frame.batch=="main")&(frame.role!="Z2")].reset_index(drop=True)
        csv(out,"06_transfer",b)
        axes[0].bar(b.index,b.clearance_mm,color=C[0])
        axes[0].set_ylabel("净空 (mm)")
        axes[1].bar(b.index,b.R,color=[C[2] if v else C[1] for v in b.hold])
        axes[1].set_ylabel("实发 R 包")
        axes[1].set_xticks(b.index,b.key.str.slice(5),rotation=30)
        draw(fig,"06_transfer","冻结后｜绿色为保持通过，含覆盖的诊断不计自主成绩")
    return dict(names=outputs,n=len(outputs),selection=identified)
