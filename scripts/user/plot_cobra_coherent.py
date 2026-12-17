"""4F-1R5 thesis figures. Use receiver frames and raw extrema, not fitted interpolation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run_cobra_coherent import stage, finished, write
from analyze_cobra_first import Trace
from pathlib import Path
import analyze_cobra_risk as a


def extracts(root,out):
    def data(s,f):
        return pd.read_csv(stage(root,s)/(f+".csv"))
    def save(rows,name):
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False,na_rep="NA")
    info=data("physics","consequences").set_index("id")
    contacts=data("physics","contacts")
    paired=data('audit','conditions').set_index('id').paired
    events=data("audit","reports")
    windows=data("audit","windows")
    for role in ("actor","shadow"):
        save(events[events.source==role],role+"_reports")
    details=[];force=[];release=[];causal=[];traces=[]
    for key,path in contacts.groupby("id").source.first().items():
        if key.endswith("-B1"):
            t=Trace(Path(path),key)
            view=contacts[contacts.id==key]
            for w,row in enumerate(view.itertuples()):
                for code,when in [("gap",row.longest_start),("fraction",row.fraction_fail),("axle",row.first_axis_fail)]:
                    if pd.isna(when):
                        continue
                    i=round(when/.0005)-1
                    for j in range(max(i-25,0),min(len(t.x),i+26)):
                        force.append(dict(id=key,wheel=row.wheel,kind=code,time=(j+1)*.0005,
                            z=t.x[j,19+w],tiles=t.z[j,w].sum(),up=t.z[j,w,0],band=t.z[j,w,1],down=t.z[j,w,2]))
            continue
        if key not in info.index:
            continue
        t=Trace(Path(path),key)
        v=info.loc[key]
        conf=v.confirm_s
        n=round(v.end/.0005)
        if v.role=="actor":
            for event,when in [("cancel",v.first_release),("drive",v.first_positive)]:
                if pd.isna(when):
                    continue
                j=round(when*20)
                for k in range(j-10,j+11):
                    d=t.d.iloc[k]
                    # Pre-dispatch physical endpoint k*50 ms, never used by the policy.
                    i=k*100-1
                    r=dict(id=key,event=event,dt=(k-j)/20,t=k/20,p=d.prob,request=d.request,
                        queued=d.queued,nav=d.nav,wire=d.velocity,along=t.x[i,7:10]@a.TANGENT,
                        lateral=t.x[i,8],rl_mm=1000*(.3-float(t.x[i,5])),rr_mm=1000*(.3-float(t.x[i,6])))
                    for j2,w in enumerate(a.WHEELS):
                        r[w+"_sent"]=d[w+"_sent"]
                        r[w+"_omega"]=t.x[i,j2+11]
                        r[w+"_z"]=t.x[i,j2+19]
                    release.append(r)
        if key=="O070-R5-HU":
            for k in range(130,144):
                for w in a.WHEELS:
                    d=t.d.iloc[k]
                    causal.append(dict(k=k,t=k/20,wheel=w,sample=d[w+"_sample_time_s"],rx=d[w+"_receive_time_s"],
                        fresh=d[w+"_fresh"],feedback=d[w+"_encoder_rad_s"],previous=t.d[w+"_sent"][k-1],
                        sent=d[w+"_sent"],p=d.prob,request=d.request,applied=d.applied))
        if key in ("O070-Long115","O070-L133","O070-L138","O070-L137","O070-L129"):
            c=round(conf/.0005)
            for i in range(c,n+1,100):
                traces.append(dict(id=key,t=i*.0005,post_s=(i-c)*.0005,dx_mm=1000*(t.pos[i]-t.pos[c])))
        if not key.startswith("O070-R"):
            continue
        z=t.z[t.k*100:n,2:]
        both=(z[:,:,0]>.01).all(1)
        row=dict(id=key,send=v.send,lead=v.lead,post_peak=v.post_peak_mm,rollback=v.post_rollback_mm,
                 drift=v.drift_mm,rate1=v.drift1_mm_s,rate5=v.drift5_mm_s,min_mm=v.dmin_mm,
                 confirmed=conf,first_break=v.hold_exit_s,first_positive=v.first_positive,
                 both_up_always=both.all(),both_up_fraction=both.mean(),no_strip=v.no_strip,
                 authority_violations=None,contact=v.contact,paired=paired.loc[key])
        details.append(row)
        if key=="O070-R4-Seq-Z":
            denied=data("task","coordination").set_index("vehicle").loc["O070-Seq-Task"]
            assert denied.equivalent and denied.source==key
            details.append({**row,"id":"O070-Seq-Task","authority_violations":denied.unauthorized})
    save(force,"forces")
    save(details,"outcomes")
    save(traces,"drift")
    save(release,"release")
    save(causal,"timing")
    # A missing long window is censored, not a zero or a success.
    rows=[]
    d=data("audit","conditions")
    assert not d.paired.any()
    for method in ("R4-Seq","R4-Long","R5-H","R5-HU","R4-Seq-Z","R5-H-Z","R5-HU-Z","Seq-Task"):
        g=d[d.method==method].set_index("medium")
        if method=="Seq-Task":
            g=d[d.id.isin(["D-R4-Seq","O080-R4-Seq","O070-R4-Seq-Z"])].set_index("medium")
        v=g.loc["O070"]
        summary=dict(method=method,normal_D=None,normal_O080=None,short=None,long=None,
                     contact_count=int(g.contact_ok.sum()),tested=len(g),paired=int(g.paired.sum()),blind=0)
        for route in ("D","O080"):
            if route in g.index:
                summary["normal_"+route]=bool(g.loc[route].normal_pass)
        for w in windows[windows.id==v.id].itertuples():
            if w.window in ("short","long") and w.complete:
                summary[w.window]=bool(w.physical_pass and w.continuous_zero and v.timely and v.report_before_entry)
        rows.append(summary)
    save(rows,"qualification")




COLORS=["#555c70","#007a73","#b64924","#174785","#a43c71"]


def render(root,out):
    plt.rcParams.update({"font.family":"WenQuanYi Micro Hei","axes.unicode_minus":False,"pdf.fonttype":42,
        "font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
        "axes.axisbelow":True,"grid.alpha":.21,"axes.titlelocation":"left","legend.frameon":False,
        "lines.linewidth":1.6,"axes.prop_cycle":plt.cycler(color=COLORS)})
    extracts(root,out)
    names=[]
    def save(fig,key,title):
        fig.suptitle(title,fontsize=15,fontweight="bold")
        fig.savefig(out/(key+".png"),dpi=300)
        fig.savefig(out/(key+".pdf"))
        plt.close(fig)
        names.append(key)
    def data(s,f):
        return pd.read_csv(stage(root,s)/(f+".csv"))

    def table(name):
        return pd.read_csv(out/(name+".csv"))
    def layout(rows=3,same=False):
        return plt.subplots(rows,1,sharex=same,figsize=(10.6,2.75*rows+.7),layout="constrained")

    fig,ax=layout()
    q=data("physics","micro")
    q=q[(q.id=="O070-L129")&(q.event=="first_exit")]
    assert len(q)==201
    for w,col in zip(("FL","FR","RL","RR"),COLORS[1:]):
        ax[0].plot(q.offset_ms,q[w+"_omega"],label=w,color=col,lw=1.2)
    for v in [-.2,.2]:
        ax[0].axhline(v,c="black",ls="--",lw=1)
    ax[0].set(title="O070 持续发零，首次轮速越限 12.5895 s；原始间隔 0.5 ms",
              xlabel="相对首次越限 / ms",ylabel="角速度 / (rad/s)",ylim=(-.35,.35))
    ax[0].legend(ncol=4,loc="upper right",fontsize=9)
    for key,group in table("drift").groupby("id",sort=False):
        k=115 if key.endswith("115") else int(key[-3:])
        ax[1].plot(group.post_s,group.dx_mm,label=f"{k*.05:.2f} s")
    ax[1].legend(ncol=5,loc="lower left",fontsize=9)
    ax[1].set(title="五个离散首发时刻：停稳确认以后仍有回退",ylim=(-19,1),
              xlabel="相对首次确认 / s",ylabel="沿坡质心位移 / mm")
    g=table("forces")
    g=g[(g.id=="O080-B1")&(g.wheel=="FL")&(g.kind=="gap")]
    x=(g.time-27.7975)*1000
    ax[2].plot(x,g.z,lw=1.4,label="世界 Z 载荷")
    ax[2].scatter(x,g.tiles,marker="o",facecolor="none",edgecolor=COLORS[2],label="三区载荷之和")
    ax[2].axvspan(0,6,color=COLORS[2],alpha=.10)
    ax[2].set(title="O080-B1 左前轮最长缺口 6 ms；两路一致不代表接触合格",
              xlabel="相对 27.7975 s / ms",ylabel="载荷 / N")
    ax[2].legend(ncol=2,loc="upper center",fontsize=9)
    save(fig,"02_physics","轮端瞬态、车体回退和接触证据  |  8% 坡道仿真")

    fig,ax=layout(same=True)
    q=table("timing")
    for j,(w,g) in enumerate(q.groupby("wheel",sort=False)):
        ax[0].plot(g.t,1000*(g.t-g.rx),".-",label=["左前","右前","左后","右后"][j])
    ax[0].set(title="推理时已收到的反馈；各轮异步刷新",ylabel="接收龄期 / ms",ylim=(-2,118))
    ax[0].legend(ncol=4,loc="upper right")
    g=q[q.wheel=="front_left"]
    ax[1].plot(g.t,g.p,"o-",color=COLORS[1],label="请求概率")
    ax[1].axhline(.5,color="black",ls="--",lw=1)
    ax[1].set(title="6.80 s 首次决定；6.85 s 决定时尚不可见该零包",ylabel="概率",ylim=(-.03,1))
    ax[2].step(g.t,g.sent,where="post",label="本拍实发",lw=2)
    ax[2].plot(g.t,g.previous,"o--",label="推理可用的最新目标",color=COLORS[2])
    ax[2].set(title="6.85 s 实发零包，6.90 s 才进入历史；四轮同值，图示左前",
              ylabel="目标 / (rad/s)",xlabel="任务时间 / s",xticks=g.t,ylim=(-.3,3.9))
    ax[2].legend(ncol=2,loc="upper right")
    for panel in ax:
        for t,c in zip([6.80,6.85,6.90],COLORS[1:]):
            panel.axvline(t,color=c,lw=.9,ls=":")
    save(fig,"03_causal","R5-HU  |  O070 接收、推理与实发时间关系")

    fig,ax=layout()
    pulse=data("audit","counter_ticks")
    ref=data("audit","reference_ticks")
    for name,g in data("fit","loss").groupby("model"):
        ax[0].plot(g.epoch,g.loss,label=name)
        z=ref[(ref.model==name)&(ref.history=="O070-L137")&ref.tick.between(136,735)]
        ax[1].plot(z.t,z.prob,label=name,lw=1)
        g=pulse[(pulse.id=="O080-"+name+"-Pulse")&pulse.t.between(3,7.5)]
        ax[2].plot(g.t,g.prob,label=name)
    ax[0].legend()
    ax[0].set(title="同一物理路径、初值及更新预算；不挑选中间检查点",
              xlabel="全批更新次数",ylabel="分段目标损失")
    for pane in ax[1:]:
        pane.axhline(.5,color="black",ls="--",lw=1)
        pane.set(ylim=(-.03,1),xlabel="任务时间 / s",ylabel="请求概率")
    ax[1].set_title("6.85 s 参考历史回放，600 个决定：H 漏 529 拍，HU 漏 2 拍")
    ax[1].scatter(z.t[z.prob<=.5],z.prob[z.prob<=.5],s=65,facecolors="none",edgecolor=COLORS[2],zorder=4)
    ax[2].axvline(3.05,c=COLORS[2],ls=":")
    ax[2].set_title("O080 人工仅覆盖 3.05 s 一包；两者 3.10 s 即正驱，之后 H 误报 4 拍")
    ax[2].legend(ncol=2)
    save(fig,"04_training","配对消融  |  历史实发报文对续发和正常起步的影响")

    fig,ax=layout()
    q=data("audit","sensitivity_ticks")
    for pane,(lo,hi),title in zip(ax,[(6.5,7.5),(9.1,27.2),(27.2,27.7)],
            ["首次决定需要动态信号","保持期间遮蔽实发历史，大部分请求消失","解除后反馈已变化，遮蔽不是新闭环"]):
        u=q[(q.id=="O070-R5-HU")&q.t.between(lo,hi)]
        for name,label,style in zip(["p","no_u","no_dynamic"],["原输入","实发特征置零","轮速与惯性动态置零"],["-","--","-."]):
            pane.plot(u.t,u[name],style,label=label)
        pane.axhline(.5,color="black",ls=":",lw=1)
        pane.set(title=title,xlabel="任务时间 / s",ylabel="概率",ylim=(-.03,1.13))
    ax[0].legend(ncol=3,loc="upper left",fontsize=9)
    save(fig,"04_mask","R5-HU  |  O070 同历史输入敏感性（分布外诊断）")

    fig,ax=layout()
    decisions=data("audit","decisions")
    auth=data("task","authority")
    auth=auth[auth.vehicle=="O070-Seq-Task"]
    seq=decisions[decisions.id=="O070-R4-Seq"]
    z=decisions[decisions.id=="O070-R4-Seq-Z"]
    np.testing.assert_allclose(auth.final,z.wire)
    for pane,k in zip([ax[0],ax[2]],["R4-Seq","R5-HU"]):
        for suffix,name in [("","纯策略"),("-Z","外层持续发零 Z")]:
            d=decisions[(decisions.id=="O070-"+k+suffix)&(decisions.t>=6)]
            pane.plot(d.endpoint,d.margin,label=name,lw=2)
        pane.axhline(0,c="black",ls=":",lw=1)
        pane.set(ylabel="后轮余距 / mm",xlabel="任务时间 / s")
    ax[0].plot(z.endpoint[z.t>=6],z.margin[z.t>=6],ls="none",marker="o",mfc="none",
               markevery=20,label="任务撤权（复用 Z）",color=COLORS[2],ms=5)
    ax[0].set_title("R4-Seq：纯策略 13.805 s 越界，撤权与 Z 报文完全相同")
    ax[0].set_ylim(-405,245)
    ax[0].legend(ncol=3,loc="upper center",fontsize=9)
    ax[1].step(seq.t,seq.wire,where="post",label="原 Seq 实发")
    ax[1].step(auth.time,auth.proposal,where="post",label="撤权前拟发",color=COLORS[2],ls="--")
    ax[1].step(auth.time,auth.final,where="post",label="任务最终实发",color=COLORS[1])
    ax[1].set(xlim=(13,14.2),ylim=(-.03,.4),title="13.30 s 首次拦截；其后两车反馈及网络输出分化",
              xlabel="任务时间 / s",ylabel="报文前速度 / (m/s)")
    ax[1].legend(ncol=3,loc="upper right",fontsize=9)
    ax[2].set_title("R5-HU：27.35 s 复驱，27.7585 s 越界；HU-Z 保持正余距")
    ax[2].legend(ncol=2,loc="lower left",fontsize=9)
    save(fig,"05_outcomes","O070  |  纯策略、持续发零和旧路线撤权（余距图采样 50 ms）")

    from matplotlib.colors import ListedColormap
    q=table("qualification").set_index("method")
    fig,pane=plt.subplots(figsize=(10.2,5.4),layout="constrained")
    grid=q[["normal_D","normal_O080","short","long"]].astype(float)
    grid["contact"]=q.contact_count.eq(q.tested).astype(float)
    grid["paired"]=q.paired.eq(q.tested).astype(float)
    values=grid.fillna(-1).values
    pane.grid(False)
    pane.imshow(values,cmap=ListedColormap(["#e7e9ed","#f5dbcc","#bee5d9"]),vmin=-1,vmax=1,aspect="auto")
    pane.set(xticks=range(6),xticklabels=["D 通行","O080 通行","O070 短窗","O070 长窗","本车接触","配对资格"],
             yticks=range(len(q)),yticklabels=q.index)
    for i,row in enumerate(values):
        for j,v in enumerate(row):
            text={-1:"未测",0:"失败",1:"通过"}[int(v)]
            if j==3 and i==1:
                text="截断"
            if j>=4:
                text=f"{q.iloc[i][grid.columns[j] if j==5 else 'contact_count']}/{q.tested.iloc[i]}"
            pane.text(j,i,text,ha="center",va="center",color="#153241")
    pane.set_xlabel("Z 与 Task 仅评系统后果；接触与配对为通过条数 / 已测条数。独立盲测 0。",labelpad=12)
    save(fig,"05_gates","三工况与双窗口  |  不能用外层续发替代自主成绩")
    write(out/"done.json",dict(ok=True,figures=names))
