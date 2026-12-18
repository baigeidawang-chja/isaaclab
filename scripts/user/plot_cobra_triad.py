"""Rebuild bilingual-keyed thesis figures using only sealed per-vehicle records."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap

from qualify_cobra_triad import batch, log, raw
from run_cobra_triad import ID, ROOT, read, path, stages
from score_cobra_grid import a
from cobra_flex.triad import ACTIONS

plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,
                     "font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
COL=["#117066","#be4528","#264788","#945c0f","#774470"]
LABEL={"D":"干地","S05":"77 mm","S09":"138.6 mm","L":"2 m","P":"2 m O080","S07":"107.8 mm"}


def save(fig,rows,out,name):
    fig.savefig(out/(name+".png"),dpi=300,bbox_inches="tight")
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)
    rows.to_csv(out/(name+".csv"),index=False,na_rep="NA")


def series(r):
    d=log(r.batch,r.slot)
    x=raw(r.batch,r.slot,len(d)*100)
    pre=np.vstack([batch(r.batch).settle[-1,r.slot],x[99::100][:-1]])
    return pd.DataFrame(dict(id=r.id,t=d.t,ax=d.imu_ax,yaw=d.imu_yaw,
        FL=d.front_left_encoder_rad_s,FR=d.front_right_encoder_rad_s,
        freshL=d.front_left_fresh,freshR=d.front_right_fresh,
        choice=np.where(d.active,d.decision,np.nan),wire=d.front_left_sent,
        v=d.front_left_sent*batch(r.batch).radius,nav=d.nav,
        rear=1000*(.3-pre[:,5:7].max(1)),progress=pre[:,:3]@a.TANGENT,
        body=pre[:,7:10]@a.TANGENT,HU=d.hu,G=d.logit_G,P=d.logit_P,S=d.logit_S))


def trace(rows,out,name,continuous=None):
    fig,axes=plt.subplots(5,2,figsize=(12,9),sharex="col",layout="constrained",
                           gridspec_kw={"width_ratios":[1.3,1]})
    tabs=[]
    for i,r in enumerate(rows):
        t=series(r)
        tabs.append(t)
        for j in (0,1):
            for k,key in enumerate(["ax","choice","wire","rear","progress"]):
                ax=axes[k,j]
                style=dict(c=COL[i],label=r.id,linewidth=1.7,ls="-" if i==0 else "--")
                if k in (1,2):
                    ax.step(t.t,t[key],where="post",**style)
                else:
                    ax.plot(t.t,t[key],**style)
    for j in (0,1):
        for k,label in enumerate(["纵向比力 (m/s²)","网络提案","实发 FL (rad/s)","后轮余距 (mm)","质心坡程 (m)"]):
            ax=axes[k,j]
            ax.grid(alpha=.2)
            bounds=(6.1,8.8) if j==0 else (5.8,19.5)
            ax.set_xlim(bounds)
            if j==0:
                ax.set_ylabel(label)
            if k==1:
                ax.set_yticks([0,1,2],ACTIONS)
                ax.set_ylim(-.4,2.4)
                if all(z.choice.isna().all() for z in tabs):
                    ax.text(.5,.5,"两车 HU 均未触发",ha="center",transform=ax.transAxes)
            else:
                field=["ax",None,"wire","rear","progress"][k]
                v=pd.concat([z[z.t.between(*bounds)][field] for z in tabs])
                gap=max(.1*(v.max()-v.min()),.002)
                ax.set_ylim(v.min()-gap,v.max()+gap)
            if k==3:
                ax.axhline(0,color=".3",lw=.8)
        axes[-1,j].set_xlabel("任务时间 (s)，提案在下一拍生效")
    axes[0,0].set_title("分流细节 · 50 ms 决策边界")
    if continuous is not None:
        when=continuous.imu_post*.05
        sent=rows[1].request*.05
        if np.isfinite(when):
            axes[0,0].axvline(when,color="#353657",ls=":",lw=1.4)
            axes[0,0].set_title(f"点线：另车持续探测首个恢复后 IMU 差异 {when:.2f} s")
        if np.isfinite(sent):
            axes[1,0].axvline(sent,color="#313447",ls=":",lw=1.4)
        for tab in tabs:
            tab["matched_continuous_id"]=continuous.method
            tab["matched_imu_post_s"]=when
            tab["long_stop_vote_s"]=sent
    axes[0,1].set_title("执行与进展 · 前进方向为正")
    fig.suptitle("同一策略的因果闭环    "+rows[0].id+"（青实线）    "+rows[1].id+"（红虚线）",fontsize=14)
    save(fig,pd.concat(tabs,ignore_index=True),out,name)


def correction(df,models,out):
    groups=["A","Am","Ap"]
    fig,axes=plt.subplots(3,2,figsize=(12,8),sharex=True,layout="constrained")
    data=[]
    for i,g in enumerate(groups):
        for j,road in enumerate(["S09","L"]):
            ax=axes[i,j]
            for k,m in enumerate(models):
                r=df[(df.group==g)&(df.method==m)&(df.road==road)].iloc[0]
                t=series(r)
                z=t[t.t.between(6.45,8.35)].copy()
                z["own"]=r.own
                z["behavior"]=r.behavior
                data.append(z)
                ax.step(z.t,z.v,where="post",color=COL[k],lw=1.8,ls=["-","--",":","-.",(0,(5,2))][k])
            ax.set_title(f"{g} · {road}  |  "+"  ".join(m+(" ✓" if data[-len(models)+k].own.iloc[0] else " ×")
                         for k,m in enumerate(models)).replace("✓","过").replace("×","否"),size=10)
            ax.set_xlim(6.55,8.3)
            ax.grid(alpha=.2)
            ax.set_ylim(-.011,.32)
            if j==0:
                ax.set_ylabel("量化实发轮周速度 (m/s)")
            if i==2:
                ax.set_xlabel("任务时间 (s)")
    fig.legend(models,loc="outside upper center",ncol=len(models))
    fig.suptitle("首训与纠偏后实发对照   |   过：通行或独立短停且本车承载合格",y=1.04)
    save(fig,pd.concat(data),out,"02_corrections")


def matrix(df,winner,out):
    groups={"A":["D","S05","S09","L","P"],"V":["D","S05","S09","L","P"],
            "H1":["D","S05","S07","S09","L","P"],"H2":["D","S09","L"]}
    methods=["B1","Direct","DirectTask","Continuous","Feedback",winner,winner+"Task"]
    labels=["导航 B1","直接制动","直接制动+撤权","持续限速","传统反馈","网络 Pure","网络 Task"]
    rows=[]
    for g,roads in groups.items():
        for road in roads:
            row={"route":g+"-"+road}
            for m in methods:
                x=df[(df.group==g)&(df.road==road)&(df.method==m)]
                if x.empty:
                    row[m]=0
                else:
                    r=x.iloc[-1]
                    row[m]=3 if r.own else 2 if r.behavior else 1
            rows.append(row)
    tab=pd.DataFrame(rows).set_index("route")
    fig,ax=plt.subplots(figsize=(10,8),layout="constrained")
    ax.imshow(tab.values,cmap=ListedColormap(["#ebebeb","#ecc3af","#f4dc98","#93cdbf"]),vmin=0,vmax=3,aspect="auto")
    ax.set_xticks(range(7),labels)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(tab)),tab.index)
    for i in (4.5,9.5,15.5):
        ax.axhline(i,lw=2,color="white")
    for (i,j),v in np.ndenumerate(tab.values):
        ax.text(j,i,["NA","未过","仅行为","过+C"][v],va="center",ha="center")
    ax.set_title("逐车行为及本车承载 · "+winner+" 主种子 42（L 看短停，其余看完整通行）",pad=16)
    ax.set_xlabel("P 单列几何驶出与速度恢复。C 不代表双方案配对，长窗另审。",labelpad=10)
    save(fig,tab.reset_index(),out,"03_gate")


def learning(out,models):
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    data=[]
    for k,(m,stage,network) in enumerate(models):
        d=pd.read_csv(path(stage)/(network+"_curve.csv"))
        d["label"]=m
        data.append(d)
        for ax,col in zip(axes,["loss","errors"]):
            ax.plot(d.step,d[col],color=COL[k],label=m,lw=1.4)
    axes[0].set_yscale("log")
    for ax,label in zip(axes,["平衡训练损失（对数轴）","动作不在允许集合内的前缀数"]):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.set_xlabel("AdamW 更新步")
        ax.legend(frameon=False)
    fig.suptitle("训练过程，仅用于检查拟合，不等于闭环通过率")
    save(fig,pd.concat(data),out,"04_learning")
