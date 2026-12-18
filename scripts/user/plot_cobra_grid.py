"""Recreate figures from sealed raw data and review tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
import numpy as np

from run_cobra_grid import read
from analyze_cobra_grid import result
from evidence_cobra_grid import get,batch
from score_cobra_grid import a,DT
from cobra_flex.grid_plan import LENGTHS, SPLIT, FAMILY

COL=["#135d80","#df6824","#008370","#853888","#b94950","#606570"]
plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False,"font.size":10,
                     "pdf.fonttype":42,"axes.prop_cycle":matplotlib.cycler(color=COL)})


def export(out,name,fig,rows):
    for ax in fig.axes:
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(out/(name+".png"),dpi=300,bbox_inches="tight",pad_inches=.13)
    fig.savefig(out/(name+".pdf"),bbox_inches="tight",pad_inches=.13)
    plt.close(fig)
    pd.concat(rows,ignore_index=True).to_csv(out/(name+".csv"),index=False,na_rep="NA")


def geometry(out,lookup):
    fig,(ax,bx)=plt.subplots(2,1,figsize=(10,6),layout="constrained")
    rows=[]
    for n,road in enumerate(["S05","S07","S09","L"]):
        ax.barh(n,LENGTHS[road],color=COL[n],height=.53)
        ax.text(LENGTHS[road]+17,n,f"{LENGTHS[road]:g} mm",va="center")
        rows.append(pd.DataFrame([dict(road=road,length_mm=LENGTHS[road])]))
    ax.set(yticks=range(4),yticklabels=["S05","S07 留出","S09","L"],xlim=(-10,2260),xlabel="距入口沿坡距离 (mm)")
    ax.axvline(154,ls="--",color="k",lw=.9,label="轴距 154 mm")
    ax.legend(loc="center right")
    for n,road in enumerate(["S05","S09","L"]):
        key="A-"+road+"-B1"
        x=get(lookup[key],"raw")
        t=np.arange(10600,16000,10)
        for j,lab in [(3,"前"),(5,"后")]:
            bx.plot((t+1)*DT,(x[t,j]-.30)*1e3,color=COL[n],ls="-" if j==3 else "--",label=road+" "+lab)
            rows.append(pd.DataFrame(dict(id=key,wheel=lab,t=(t+1)*DT,s_mm=(x[t,j]-.3)*1000)))
    for v in [0,77,138.6]:
        bx.axhline(v,lw=.8,ls=":",color=".4")
    bx.legend(ncol=3,loc="upper left")
    bx.set(xlabel="正式时间 (s)",ylabel="左轮心相对入口 (mm)")
    fig.suptitle("4G-0  |  全宽地块长度与开发组 B1 轮心轨迹（实线前、虚线后）")
    export(out,"01_geometry",fig,rows)


def contact(out,lookup):
    fig,axes=plt.subplots(4,2,figsize=(11,9),sharex=True,layout="constrained")
    rows=[]
    for col,road in enumerate(["S05","S09"]):
        for n,name in enumerate([road,"L"]):
            key=f"A-{name}-B1"
            r=lookup[key]
            z=get(r,"tiles")
            mask=np.array([v[-1]!="D" for v in batch(r.batch).maps[r.slot]])
            load=z[:,:,mask].sum(2)
            idx=np.arange(11000,15200)
            h=(idx+1)*DT
            for w,lab in enumerate(["FL","FR","RL","RR"]):
                axes[n,col].plot(h,w+.72*(load[idx,w]>.01),color=COL[w],lw=1.1)
            axes[n,col].set(yticks=[.35,1.35,2.35,3.35],yticklabels=["FL","FR","RL","RR"],
                            ylabel=name+" 低附着承载",ylim=(-.2,4.2))
            d=get(r).query("5.5<=t<=7.6")
            gap=(a.vec(d,"encoder_rad_s")@np.array([.5,.5,-.5,-.5]))
            axes[2,col].plot(d.t,gap,"o-",ms=3,lw=1.2,label=name)
            axes[3,col].plot(d.t,d.imu_ax,"o-",ms=3,lw=1.2,label=name)
            rows.append(pd.DataFrame(dict(id=key,t=h,**dict(zip(["FL_N","FR_N","RL_N","RR_N"],load[idx].T)))))
            rows.append(pd.DataFrame(dict(id=key,t=d.t,axle_rad_s=gap,ax=d.imu_ax)))
        axes[0,col].set_title(road+" 与长带对照")
        axes[2,col].set_ylabel("接收前后轴差 (rad/s)")
        axes[2,col].legend(loc="upper left")
        axes[3,col].set(xlabel="正式时间 (s)",ylabel="纵向比力 (m/s²)")
        for ax in axes[:,col]:
            ax.axvline(lookup["A-"+road+"-B1"].one_high,ls=":",color=".25")
    fig.suptitle("4G-0  |  同几何 B1：抬高段为低附着载荷 > 0.01 N，竖线为首次下游独占支撑")
    export(out,"02_support",fig,rows)


def windows(out,t,folder):
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout="constrained")
    data=[]
    info=pd.read_csv(folder/"information.csv")
    for ax,m,tag in zip(axes,["B","Q"],["B1","Q"]):
        q=t[(t.group=="A")&(t.road=="L")&t.method.str.fullmatch(m+r"\d{3}")].sort_values("send")
        data.append(q)
        for y,(lab,cond) in enumerate([("全窗承载＋长保持",q.long_C),("长保持",q.long),("短保持",q.short),
                   ("确认且余距正",q.confirmed),("余距正",q.positive_margin)]):
            ok=cond.eq(True)
            ax.scatter(q.send[~ok],np.full((~ok).sum(),y),color="#bd6559",marker="x",s=36)
            ax.scatter(q.send[ok],np.full(ok.sum(),y),color="#007560",s=37)
        for r,color in [("S05",COL[0]),("S09",COL[3])]:
            part=info[info.id=="A-"+r+"-"+tag]
            if len(part):
                data.append(part)
                k=part.iloc[0].first_change_send
                if np.isfinite(k):
                    ax.axvline(k,color=color,ls="--",lw=1.4,label=f"{r} 信息最早实发 {k:g}")
        ax.set(ylim=(-.55,5.35),yticks=range(5),yticklabels=["承载＋长保持","长保持","短保持","确认且余距正","余距正"],
               xlabel="零速实发拍（起点为 0，每拍 50 ms）",title=tag+" 同前缀诊断，非自主停车")
        ax.legend(loc="upper left",ncol=2,fontsize=9)
    fig.suptitle("4G-0  |  A-L 实测离散窗口：圆点满足、叉号不满足、空白未测")
    export(out,"03_window",fig,data)


def wheels(out,lookup):
    fig,axes=plt.subplots(4,2,figsize=(11,9),sharex=True,layout="constrained")
    rows=[]
    for col,road in enumerate(["SL","SR"]):
        r=lookup[f"A-{road}-A4"]
        d=get(r)
        x=get(r,"raw")
        u=a.vec(d,"sent")
        idx=np.arange(10000,40000,5)
        h=(idx+1)*DT
        for j,w in enumerate(["FL","FR","RL","RR"]):
            axes[0,col].plot(d.t,u[:,j]-u.mean(1),lw=1.1,label=w)
            axes[1,col].plot(h,x[idx,11+j],lw=.7)
            rows.append(pd.DataFrame(dict(id=r.id,t=h,wheel=w,target=u[idx//100,j],actual=x[idx,11+j])))
        axes[0,col].set(title=road+"  A4",xlim=(5,20),ylabel="目标减四轮均值 (rad/s)")
        axes[0,col].legend(ncol=4,fontsize=8)
        axes[1,col].set_ylabel("实际轮速 (rad/s)")
        for method in ["B1","A1","AF","AS","A4"]:
            z=lookup[f"A-{road}-{method}"]
            raw=get(z,"raw")
            heading=(raw[idx,10]-batch(z.batch).init["heading"][z.slot])*1000
            lateral=raw[idx,1]*1000
            axes[2,col].plot(h,heading,lw=1,label=method)
            axes[3,col].plot(h,lateral,lw=1)
            rows.append(pd.DataFrame(dict(id=z.id,t=h,y_mm=lateral,heading_mrad=heading)))
        axes[2,col].set_ylabel("航向变化 (mrad)")
        axes[2,col].legend(ncol=3,fontsize=8)
        axes[3,col].set(xlabel="正式时间 (s)",ylabel="横移 (mm)")
    fig.suptitle("4G-0  |  左低 SL、右低 SR：轮端与路线响应（显示间隔 2.5 ms，评分 0.5 ms）")
    export(out,"04_mirror",fig,rows)


def pairs(out,df):
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    groups=["A","V","H","HD"]
    subset=df[df.group.isin(groups)&df.method.isin(["B1",*FAMILY])&df.road.isin(SPLIT)]
    for col,road in enumerate(SPLIT):
        for row,(metric,unit) in enumerate([("peak_y","峰值横移 (mm)"),("peak_heading","峰值航向变化 (mrad)")]):
            ax=axes[row,col]
            for i,g in enumerate(groups):
                q=subset[(subset.group==g)&(subset.road==road)].set_index("method")
                if len(q):
                    q=q.reindex(["B1",*FAMILY]).dropna(subset=[metric])
                    ax.plot(q.index,q[metric]*1000,"o-",color=COL[i],label=g,lw=1.1)
                    bad=q[~q.strict_pair]
                    ax.scatter(bad.index,bad[metric]*1000,marker="x",s=95,color="black")
            ax.set(ylabel=unit,title=road)
            ax.legend(ncol=2,fontsize=8)
    fig.suptitle("4G-0  |  全观察窗成对结果：黑叉为完整配对资格不足；AF 分轴，AS 分侧")
    export(out,"05_paired",fig,[subset])


def learning(out):
    fig,(l,r)=plt.subplots(1,2,figsize=(12,4.8),layout="constrained",sharey=True)
    rows=[]
    for stage,ax in [("shadowA",l),("shadowH",r)]:
        df=pd.read_csv(result(stage)/"shadow_trace.csv")
        for name,g in df.groupby("id"):
            if "-S" not in name and "-L-" not in name:
                continue
            if "SL" in name or "SR" in name:
                continue
            q=g[g.t.between(5.5,9)]
            ax.plot(q.t,q.history42,"o-",label=name,ms=2.6)
            rows.append(q)
        ax.axhline(.5,color="k",ls=":",lw=1)
        ax.set(ylim=(-.06,1.08),xlabel="决策时间 (s)",title="开发 A" if stage=="shadowA" else "冻结 H 与 H7")
        ax.legend(fontsize=8)
    l.set_ylabel("继续 B1 未驶出分数")
    fig.suptitle("4G-0  |  历史本体与实发，种子 42，逐拍影子判别（非停车控制）")
    export(out,"06_history",fig,rows)
    fig,(l,r)=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    loss=pd.read_csv(result("fit_probe")/"loss.csv")
    rows=[loss]
    for name,d in loss.groupby("model"):
        l.semilogy(d.step,d.loss,label=name)
    l.legend(fontsize=8)
    l.set(xlabel="更新次数",ylabel="训练目标",title="A 训练，固定第 300 步")
    for stage in ["shadowA","shadowV","shadowH"]:
        rows.append(pd.read_csv(result(stage)/"shadow.csv"))
    scores=pd.concat(rows[1:])
    for i,group in enumerate(["A","V","H","H7","HD"]):
        df=scores[scores.group==group]
        for j,m in enumerate(loss.model.unique()):
            q=df[(df.model==m)&(df.truth==0)]
            r.bar(j+.17*(i-2),q.false_alarm.eq(True).mean(),.16,label=f"{group} n={len(q)}" if j==0 else "")
    r.set(xticks=range(6),xticklabels=loss.model.unique(),ylim=(0,1.34),ylabel="驶出车中有过报警的比例",title="按整车计，留出分组独立展示")
    r.tick_params(axis="x",rotation=30)
    r.legend(ncol=3,fontsize=8)
    export(out,"07_ablation",fig,rows)


def forks(out):
    t=pd.read_csv(result("fork_test")/"fork_probe.csv")
    scores=t[t.model=="history42"]
    fig,axes=plt.subplots(2,2,figsize=(11,6),sharex="col",layout="constrained")
    for j,(m,k) in enumerate([("B1",143),("Q",146)]):
        d=scores[scores.prefix==m]
        x=d.k.to_numpy()
        axes[0,j].plot(x,d.score_L,"o-",label="长带",ms=4)
        axes[0,j].plot(x,d.score_S09,"s--",label="短带 S09",ms=4)
        axes[0,j].axhline(.5,color=".5",lw=.8)
        axes[0,j].set(ylim=(-.08,1.28),title=m+" 前缀 | 影子诊断",ylabel="未驶出分数")
        axes[0,j].legend(ncol=2,loc="upper left")
        axes[1,j].bar(x,d.margin_mm,color=np.where(d.margin_mm>0,COL[2],COL[4]),alpha=.84)
        axes[1,j].axhline(0,color="black",lw=.7)
        axes[1,j].set(ylabel="长带制动余距 (mm)",xlabel="可能实发拍 k（读取 k−1，50 ms/拍）",
                      xticks=x[::2 if j==0 else 1])
        for ax in axes[:,j]:
            ax.axvline(k,color=".2",ls=":")
            ax.axvline(d.loc[d.votes_separate,"k"].min(),color=COL[3],ls="--")
    fig.suptitle("4G-0  |  A 组：首个恢复信息可用（点线）和历史模型首次正确分开（虚线）")
    export(out,"08_forks",fig,[scores])


def retreat(out):
    d=pd.read_csv(result("margin_compare")/"regression.csv")
    d["condition"]=d.entry+"-"+d.s.astype(str)
    methods=["M3","M343","M344","M3margin","M343margin","M344margin","C50","T53","Odo75"]
    order=["P01-0","P06-0","R2-0","P01-21","P06-35","P01-32","P06-32","R2-32"]
    vals=d.pivot(index="method",columns="condition",values="clearance_mm").loc[methods,order]
    ok=d.pivot(index="method",columns="condition",values="MC").loc[methods,order]
    fig,ax=plt.subplots(figsize=(11,6),layout="constrained")
    from matplotlib.colors import ListedColormap
    ax.imshow(ok.values.astype(float),cmap=ListedColormap(["#f7bca6","#d8ebe2"]),aspect="auto")
    for i in range(len(methods)):
        for j in range(len(order)):
            ax.text(j,i,("%.2f"%vals.iloc[i,j])+("" if ok.iloc[i,j] else " ×"),ha="center",va="center")
    ax.set(xticks=range(8),xticklabels=order,yticks=range(9),
           yticklabels=["原 M3 "+str(v) for v in (42,43,44)]+["Margin "+str(v) for v in (42,43,44)]+methods[-3:],
           xlabel="入口与覆盖首拍，0 为无扰、21 为五拍，其余为三拍")
    for x in (2.5,5.5):
        ax.axhline(x,color="white",lw=3)
    ax.axvline(4.5,color="white",lw=3)
    fig.suptitle("4G-0  |  末净空 (mm)，叉号为 M+C 失败，最右三列为新覆盖；原严格 S 未通过")
    export(out,"09_recovery",fig,[d])


def plot(out):
    folder=result("evidence")
    t=pd.read_csv(folder/"all.csv")
    lookup={r.id:r for r in t.itertuples()}
    geometry(out,lookup)
    contact(out,lookup)
    windows(out,t,folder)
    wheels(out,lookup)
    pairs(out,t)
    learning(out)
    forks(out)
    retreat(out)
    return dict(names=sorted(p.name for p in out.glob("*.pdf")))
