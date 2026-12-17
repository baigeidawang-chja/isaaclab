"""Figures from verified actions, physical blocks and independent prefix replays."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from run_cobra_first import stage,read,write
import analyze_cobra_risk as a
from cobra_flex.first_brake import MEDIA

mpl.rcParams.update({"font.family":"WenQuanYi Micro Hei","axes.unicode_minus":False,"font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,
                     "axes.prop_cycle":mpl.cycler(color=["#126991","#b84624","#188054","#835496","#ba8021"])})
W=("左前","右前","左后","右后")


def plot(root,out,Trace,audit_dir=None):
    old=Path(read(root/"preregistration.json")["old"])
    get=lambda k:stage(root,k)
    audit_dir=audit_dir or get("audit")
    df=pd.read_csv(audit_dir/"conditions.csv").set_index("id")
    windows=pd.read_csv(audit_dir/"windows.csv")
    def save(fig,k,title,foot):
        fig.suptitle(title,y=.987,fontsize=14)
        fig.subplots_adjust(left=.10,right=.975,bottom=.11,top=.90,hspace=.52,wspace=.30)
        fig.text(.07,.022,"Cobra Flex 4F-1R  |  20261217_142739  |  "+foot,fontsize=8,color="#323c42")
        for ax in fig.axes:
            ax.grid(alpha=.20)
            ax.margins(x=.015)
        for ext in ("pdf","png"):
            fig.savefig(out/f"{k}.{ext}",dpi=300)
        plt.close(fig)

    def source(frame,name):
        frame.to_csv(out/(name+".csv"),index=False,na_rep="NA")

    b=pd.read_csv(get("fitB")/"replay.csv")
    c=pd.read_csv(get("fitC")/"replay.csv")
    assert b[["time_s","medium"]].equals(c[["time_s","medium"]])
    b["CF-HC"]=c["CF-HC"]
    b["CF-SC"]=c["CF-SC"]
    dist=pd.read_csv(get("fitB")/"CF-H_distribution.csv")
    x=dist[(dist.medium=="O070")&(dist.epoch==300)].merge(
        pd.read_csv(get("fitB")/"consequences.csv"),on="tick",suffixes=("","_real"))
    source(x,"01_decisions")
    fig,ax=plt.subplots(3,1,figsize=(10,7.3),sharex=True)
    for j in range(3):
        ax[j].set_xlim(5.62,7.30)
    ax[0].plot(x.decision_s,x.p,"o-",ms=3,label="决定拍原始 p")
    ax[0].bar(x.send_s,x.mass,.026,color="#b84624",label="下一拍首发概率质量")
    ax[0].set_ylabel("概率")
    ax[0].legend(ncol=2,loc="center right")
    ax[1].plot(x.send_s,x.dmin_mm,".-")
    ax[1].axhline(0,color=".35",lw=.7)
    win=x[x.strict_hold]
    ax[1].scatter(win.send_s,win.dmin_mm,marker="D",label="参考短窗保持通过",color="#188054")
    ax[1].set_ylabel("最小余距 / mm")
    ax[1].legend()
    ax[2].scatter(x.send_s,x.direct,label="参考制动 G")
    ax[2].plot(x.send_s,x.wait,".-",label="再等一拍的条件期望")
    ax[2].legend(loc="lower left")
    ax[2].set_ylabel("效用")
    ax[2].set_xlabel("任务时间 / s")
    for j,ax0 in enumerate(ax):
        ax0.axvline(6.10,color="#126991",ls=":",lw=1)
        ax0.axvline(6.15,color="#b84624",ls="--",lw=1)
    save(fig,"01_decisions","O070 首次决策与延迟发令：CF-H 末次权重",
         "30 个参考分支；蓝虚线为 6.10 s 决定，红虚线为 6.15 s 发令。后两行按发令时间绘制。")

    for m in MEDIA:
        r=b[b.medium==m].copy()
        q=Trace(stage(old,"start"),m+"-B1")
        r["ax"]=q.d.imu_ax.values
        r["wz"]=q.d.imu_yaw.values
        r["gap"]=r.current_FR*.2
        r["medgap"]=r.w10_median_FR*.2
        source(r[["time_s","gap","medgap","ax","wz","m10","Risk-H","Risk-S","Risk-raw","Risk-quality",
                  "CF-S","CF-H","CF-HC","CF-Flat","CF-SC"]],"02_"+m)
        fig,axes=plt.subplots(4,2,figsize=(12,9))
        for j,limits in enumerate(((0,len(r)/20),(2.9,7.7))):
            for i,(ylabel,cols) in enumerate([("前后差 / (rad/s)",["gap","medgap"]),
                        ("比力 / (m/s²)，横摆 / (rad/s)",["ax","wz"]),
                        ("风险分类分数",["Risk-S","Risk-raw","Risk-quality","Risk-H"]),
                        ("原始请求概率",["CF-S","CF-H","CF-HC"])]):
                ax=axes[i,j]
                ax.axvspan(q.front,q.rear,color="#f1dfad",alpha=.5)
                for name in cols:
                    ax.plot(r.time_s,r[name],lw=1.1,label=name)
                ax.set_xlim(*limits)
                if i>=2:
                    ax.axhline(.5,ls=":",color="k",lw=.85)
                    ax.set_ylim(-.05,1.06)
                if not j:
                    ax.set_ylabel(ylabel)
                    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),frameon=False,ncol=len(cols),fontsize=8)
                if i==3:
                    ax.set_xlabel("任务时间 / s")
        save(fig,"02_"+m,m+" 未干预本车回放：完整任务（左）与起步、入带（右）",
             "浅黄为轮心前后入带间隔，D 用同几何参考；gap 为前减后，medgap 为独立新样本中位数差。动作后不再代表闭环。")
    prefs=pd.read_csv(get("fitC")/"pair_response.csv")
    source(prefs,"03_pairs")
    fig,axes=plt.subplots(1,3,figsize=(11,4.7))
    for ax,col,title in zip(axes,["delta","CF-HC","CF-SC"],["继续减释放效用","CF-HC 请求概率","CF-SC 请求概率"]):
        mat=prefs.pivot(index="send",columns="offset",values=col)
        im=ax.imshow(mat.values,cmap="Blues",vmin=0,vmax=2 if col=="delta" else 1)
        for i,j in np.ndindex(mat.shape):
            val=mat.values[i,j]
            ax.text(j,i,f"{val:.4f}",ha="center",va="center",color="white" if im.norm(val)>.55 else "black")
        ax.set_xticks(range(4),mat.columns)
        ax.set_yticks(range(4),mat.index)
        ax.set_title(title)
        ax.set_xlabel("首发后决定偏移 / s")
    axes[0].set_ylabel("首发 / s")
    save(fig,"03_pairs","O070 继续制动与下一拍释放：16 对真实后果",
         "左图为统一短窗；中、右为继续制动前缀的网络输出，不代表实际闭环完成。")
    closed(root,out,Trace,df,windows,save,source)
    write(out/"done.json",dict(ok=True,plots=len(list(out.glob("*.pdf")))))

def closed(root,out,Trace,df,windows,save,source):
    def load(key):
        return Trace(stage(root,df.loc[key,"stage"]),key)
    names=["O070-CF-H","O070-CF-H-Z","O070-CF-HC","O070-CF-HC-Z"]
    traces={key:load(key) for key in names}
    fig,axes=plt.subplots(3,2,figsize=(12,8),sharex=True)
    for i,key in enumerate(names):
        j=i//2
        q=traces[key]
        name=key[5:]
        label="首报后外层续发" if i%2 else "自主"
        n=int(df.loc[key,"n"])
        idx=np.arange(99,n,100)
        t=np.arange(1,len(idx)+1)/20
        d=q.d.iloc[:len(idx)]
        data=pd.DataFrame(dict(t=t,decision_s=d.t,p=d.prob,zero=d.applied,
            v=q.x[idx,7:10]@a.TANGENT,margin=(.3-q.x[idx,5:7].astype(float).max(1))*1000,
            position=q.pos[idx+1]))
        source(data,"04_"+name)
        axes[0,j].step(d.t,d.prob if not i%2 else d.applied,where="post",lw=1.3,
                       label="自主原始 p" if not i%2 else "Z 实发零标记")
        axes[1,j].plot(t,data.v,label=label)
        axes[2,j].plot(t,data.margin,label=label)
        if i%2:
            axes[0,j].set_title(name[:-2]+" 与 Z")
            axes[0,j].axhline(.5,ls=":",lw=.7,color="k")
            axes[0,j].legend(ncol=2,fontsize=8)
            for k in (1,2):
                axes[k,j].axhline(0,ls=":",color=".3")
                axes[k,j].legend(fontsize=8)
            axes[2,j].set_xlim(5.4,12.3)
            axes[2,j].set_xlabel("任务时间 / s")
    for ax,y in zip(axes[:,0],["概率或零包标志","沿坡车速 / (m/s)","最危险后轮余距 / mm"]):
        ax.set_ylabel(y)
    save(fig,"04_closed","首次制动后闭环分化：自主松刹与参考连续发零",
         "O070，报文位于拍首，车体与余距取拍末；轮心余距负值表示越界。Z 为外层续发，不算自主。")
    fig,axes=plt.subplots(2,1,figsize=(10,6.5),sharex=True)
    for key in names[1::2]:
        q=traces[key]
        win=windows[(windows.id==key)&(windows.window=="long")].iloc[0]
        j=q.k*100
        t=np.arange(len(q.x)-j+1)*a.DT
        disp=1000*(q.pos[j:]-q.pos[j])
        source(pd.DataFrame(dict(after_send_s=t,net_mm=disp)),"05_"+key)
        axes[0].plot(t,disp,label=key[5:])
        axes[1].plot(t[1:],1000*(q.x[j:,7:10]@a.TANGENT),lw=.6,label=key[5:])
    for ax,y in zip(axes,("相对首发位置 / mm","沿坡速度 / (mm/s)")):
        ax.axvline(6,ls="--",color=".3",lw=.9)
        ax.set_ylabel(y)
        ax.legend()
    axes[1].set_ylim(-5,5)
    axes[1].set_xlabel("首个零包后 / s")
    save(fig,"05_drift","参考持续发零的 30 s 位移与低速漂移",
         "原始物理步，虚线为短窗终点。下图只放大 ±5 mm/s，初始制动段速度超出图幅；全量见源表。")
    for key in names[1::2]:
        q=traces[key]
        win=windows[(windows.id==key)&(windows.window=="long")].iloc[0]
        tm=win.hold_exit_s
        j=round(tm/a.DT)-1
        sl=slice(j-200,j+201)
        x=q.x[sl]
        ms=np.arange(-200,201)*.5
        data=dict(relative_ms=ms,v=x[:,7:10]@a.TANGENT,yaw=q.y[sl])
        fig,ax=plt.subplots(3,2,figsize=(12,8),sharex=True)
        for loc,col,y,scale in [((0,0),11,"轮速 / (rad/s)",1),((0,1),19,"世界 Z 载荷 / N",1),
                                 ((1,0),39,"积分状态",1),((1,1),35,"提交力矩 / mN·m",1000)]:
            for i,label in enumerate(W):
                data[f"c{col}_{i}"]=x[:,col+i]
                ax[loc].plot(ms,x[:,col+i]*scale,label=label,lw=.88)
            ax[loc].set_ylabel(y)
        for i in range(4):
            data[f"request_{i}"]=x[:,27+i]
            data[f"limited_{i}"]=x[:,31+i]
        ax[0,0].legend(loc="lower center",bbox_to_anchor=(.5,1.),ncol=4,fontsize=8)
        for val in (-.2,.2):
            ax[0,0].axhline(val,color="k",ls=":",lw=.75)
        for j,c,y in ((0,"v","沿坡速度 / (m/s)"),(1,"yaw","横摆 / (rad/s)")):
            ax[2,j].plot(ms,data[c],color="#126991")
            ax[2,j].set_ylabel(y)
            ax[2,j].set_xlabel("相对首次退出 / ms")
        for axis in ax.flat:
            axis.axvline(0,ls="--",color=".3",lw=.8)
        source(pd.DataFrame(data),"06_"+key)
        save(fig,"06_"+key,key+" 首次保持中断：任务时间 "+f"{tm:.4f} s",
             "401 个 0.5 ms 原始端点，轮速虚线为 ±0.20 rad/s。四轮颜色一致；限幅前后另存源表。")
    if "O070-CF-P" in df.index:
        u=pd.read_csv(stage(root,"trainP")/"updates.csv")
        fig,ax=plt.subplots(2,2,figsize=(11,7))
        for z,c,y in zip(ax.flat,["reward","delta","first_stop","protection"],
                          ["单步平均奖励","相对初始参数 L2","训练首次发零次数","训练首次确认次数"]):
            z.plot(u["update"],u[c],"o-",ms=3)
            z.set_ylabel(y)
            z.set_xlabel("更新编号")
        save(fig,"07_online","原生采样 PPO：只验证在线微调的影响",
             "训练内 32 槽，24 次更新；非独立成功率。冻结评价仅使用第 24 次权重。")
        p=load("O070-CF-P")
        fig,ax=plt.subplots(2,1,figsize=(10,6.5))
        dfp=pd.concat([pd.read_csv(v) for v in sorted(stage(root,"trainP").glob("steps_*.csv"))])
        ex=dfp[(dfp.slot==20)&(dfp.episode==0)]
        ax[0].plot(ex.tick/20,ex.p,label="采样前原始 p")
        ax[0].scatter(ex.tick/20,ex.decision,marker=".",s=9,color="#b84624",label="原生采样动作")
        ax[1].plot(p.d.t,p.d.prob,label="冻结原始 p")
        ax[1].step(p.d.t,p.d.applied,where="post",label="下一拍实发零",color="#b84624",alpha=.8)
        for z in ax:
            z.set_ylabel("概率 / 动作")
            z.set_xlabel("任务时间 / s")
            z.legend(fontsize=8)
        source(ex,"08_train")
        source(p.d[["t","prob","applied","decision"]],"08_play")
        save(fig,"08_policy","O070：训练抽样与末次权重独立回载",
             "上：槽 20 首回合，无探索偏置；下：确定性自主闭环，p 严格大于 0.5。两条轨迹不拼接。")
