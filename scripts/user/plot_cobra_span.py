"""Display downsampling only; all pass counts and metrics come from raw endpoints."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.font_manager import findfont
import numpy as np
import pandas as pd

from run_cobra_span import stage,finished,read,digest,write
from analyze_cobra_retreat import Trace,csv,K,N
from archive_cobra_span import transitions

C=["#1a577b","#bb4534","#037960","#8760a9","#c77c00","#5b6567"]
FONT="Noto Sans CJK JP"


def draw(root,out):
    pairs=transitions(root,out)
    plt.rcParams.update({"font.family":FONT,"axes.unicode_minus":False,"pdf.fonttype":42,
        "font.size":10,"legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False,
        "axes.axisbelow":True,"axes.labelcolor":"#193641","text.color":"#193641"})
    files=[]
    def save(fig,name,title,table,leg=True):
        for ax in fig.axes:
            if leg:
                ax.grid(True,alpha=.18)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(loc="upper left",bbox_to_anchor=(1.005,1),fontsize=9)
        fig.suptitle(title,fontsize=13,fontweight="bold")
        fig.tight_layout(rect=(.01,.01,.98,.98))
        fig.savefig(out/(name+".png"),dpi=300,bbox_inches="tight")
        fig.savefig(out/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
        table.to_csv(out/(name+".csv"),index=False,na_rep="NA")
        files.append(name)

    a=stage(root,"audit")
    df=pd.read_csv(a/"all_trials.csv")
    lock=finished(root,"lock")
    main=lock["winners"]["learn"]
    g=df[df.group=="G"]
    h=df[df.group=="H"]
    table=pd.read_csv(a/"holdout.csv").sort_values("method")
    new=g[(g.method==main)&(g.entry=="P06")&(g.s==0)].iloc[0]
    t=Trace(Path(new.path),new.key)
    n=np.arange(99,len(t.x),100)
    data=pd.DataFrame(dict(t=t.d.t+.05,prob=t.d.prob,omega=t.x[n,11:15].mean(1),
            signed_target=t.d.front_left_sent,front=1000*(.30-t.x[n,3:5].max(1)),
            rear=1000*(.30-t.x[n,5:7].max(1)),travel=1000*(t.pos[n+1]-t.origin)))
    fig,ax=plt.subplots(4,1,figsize=(10,7.6),sharex=True)
    for field,label,c,i in [("prob","当前网络",0,0),("signed_target","实发目标",1,1),
        ("omega","四轮平均",0,1),("travel","沿坡前进",2,2),("front","前轮",0,3),("rear","后轮",1,3)]:
        ax[i].plot(data.t-(.05 if i==0 else 0.),data[field],color=C[c],label=label,lw=1.35)
    for i,(x,y) in enumerate(zip(ax,["动作概率","轮速 (rad/s)","位移 (mm)","入口净空 (mm)"])):
        x.set_ylabel(y)
        x.axvline(6.85,color="#555",ls=":",lw=.9)
        x.axvline(36.85,color="#555",ls="--",lw=.9)
        x.axhline(0,color="k",lw=.55)
    ax[-1].set_xlabel("任务时刻 (s)；点线为撤权，虚线为恢复交接；动作概率在交接前后分别代表停车和后撤")
    save(fig,"01_handoff",f"低附着深入口 P06｜{main} 同车保护、后撤与再次停车（无覆盖）",data)

    from pipeline_cobra_span import old_rows
    from select_cobra_span import controls
    measured=[r for r in old_rows(root) if r["role"].startswith("N")]
    measured.extend(r for r in controls(root) if r["kind"]=="C" and r["s"] in (0,21))
    measured.extend(r for r in df[df.batch.isin(["first","adjacent","anchors"])&(df.kind=="C")].to_dict("records")
                    if r["s"] in (0,21) and r["trajectory"] not in {x["trajectory"] for x in measured})
    pool=pd.DataFrame(measured)[["id","trajectory","entry","s","d","R","MC","clearance_mm"]]
    pool=pool.drop_duplicates(["entry","s","d","trajectory"])
    fig,aa=plt.subplots(1,2,figsize=(10.4,4.1),sharey=True)
    for j,axis in enumerate(aa):
        for i,e in enumerate(["P01","P06"]):
            sub=pool[(pool.entry==e)&(pool.s==21*j)].sort_values("R")
            axis.plot(sub.R,sub.clearance_mm,color=C[i],alpha=.55,label=e,lw=1.)
            for yes,marker in [(True,"o"),(False,"x")]:
                v=sub[sub.MC==yes]
                axis.scatter(v.R,v.clearance_mm,marker=marker,color=C[i],s=38)
        axis.axhline(0,lw=.75,color="#333")
        axis.set_title(["无覆盖","第 21 至 25 拍覆盖"][j])
        axis.set_xlabel("实际后撤包数")
    aa[0].set_ylabel("末端最小轮心净空 (mm)")
    save(fig,"02_range","实测动作范围｜圆点通过 M+C，叉号未通过；连线仅辅助阅读",pool)

    all_dec=pd.read_csv(a/"decisions.csv")
    fig,ax=plt.subplots(3,1,figsize=(10,6.4),sharex=True)
    subset=[]
    for c,m in enumerate([main,"L_old",lock["winners"]["C"]]):
        r=g[(g.method==m)&(g.s==21)].iloc[0]
        v=all_dec[all_dec.id==r.id]
        subset.append(v)
        if m!="L_old" and c==2:
            continue
        ax[0].plot(v.j,v.p,color=C[c],label=m,lw=1.4)
        ax[c+1].step(v.j,v.M1,where="post",color=C[c],label=m)
    for i,x in enumerate(ax):
        x.axvspan(21,26,color="#e7ba52",alpha=.26)
        x.set_ylabel("提议 R 概率" if not i else "实发 (0.1 rpm)")
        x.set_xlim(12,61)
    ax[0].axhline(.5,color="k",ls=":",lw=.7)
    ax[2].set_xlabel("交接后控制拍 j（50 ms）；阴影表示实发覆盖，提议下一拍生效")
    save(fig,"03_override","标称入口 P01｜五拍覆盖解除后的自主决策与实发",pd.concat(subset))

    consequences=pd.read_csv(stage(root,"labels_0")/"consequences.csv")
    fig,ax=plt.subplots(1,2,figsize=(10.6,4),sharey=True)
    levels=["only_R","only_H","both","no_evidence"]
    for j,e in enumerate(["P01","P06"]):
        subset=consequences[consequences.entry==e]
        for i,k in enumerate(levels):
            x=subset[subset.level==k]
            counts=x.groupby("i").size()
            ax[j].scatter(counts.index,np.full(len(counts),i),s=counts*25,color=C[i],alpha=.85)
        ax[j].set_yticks(range(4),["仅续退","仅转零","两者可行","均无实证"])
        ax[j].set_xlabel("首次不同的可执行实发拍 i")
        ax[j].set_title(e+"，n="+str(len(subset)))
    save(fig,"04_choices","开发分叉｜点面积表示该拍的配对数，仅对实测后续成立",consequences)

    fig,ax=plt.subplots(figsize=(9.8,4.5))
    sub=table[table.method.isin(["M0","M1","M2","M3","Mask","L_old"])]
    for j,e in enumerate(["P01","P06","R2"]):
        bars=ax.bar(np.arange(len(sub))+(j-1)*.23,sub[e],.22,color=C[j],label=e)
        ax.bar_label(bars,padding=2)
    ax.set_xticks(range(len(sub)),sub.method)
    ax.set_ylim(0,4.7)
    ax.set_ylabel("通过 M+C 的组合数（各入口 4 组）")
    save(fig,"05_inputs","冻结未见组合｜指令历史、短窗及跨阶段本体输入对照",sub)

    pairs_data=pd.read_csv(a/"paired.csv")
    keys=["T43","T46","C43","C46",*[lock["winners"][k] for k in ("T","C","Odo")]]
    sub=pairs_data[(pairs_data.method==main)&pairs_data.baseline.isin(keys)]
    fig,axes=plt.subplots(2,1,figsize=(10.3,6.5),sharex=True)
    x=np.arange(len(sub))
    axes[0].bar(x-.17,sub.improved,.34,color=C[2],label="学习独有通过")
    axes[0].bar(x+.17,sub.regressed,.34,color=C[1],label="传统独有通过")
    axes[0].set_ylabel("配对数")
    axes[1].bar(x,sub.over_delta_mm,color=C[0],width=.55)
    axes[1].axhline(0,color="k",lw=.75)
    axes[1].set_ylabel("平均过退差 (mm)")
    axes[1].set_xticks(x,[f"{k}\nn={n}" for k,n in zip(sub.baseline,sub.paired)])
    axes[1].set_xlabel("基线；n 为双方都通过且各方法均完整命中的样本数，n=0 时差值不可用")
    save(fig,"06_paired",f"共同完整命中子集（{int(sub.common.iloc[0])}/12）｜过退差为 {main} 减传统方法",sub)

    fig,ax=plt.subplots(figsize=(11,6.5))
    labels=[f"{e}\n{s}×{d}" for e in DEVICES for s,d in WINDOWS]
    rows=list(table.method)
    mat=np.zeros((len(rows),12))
    for i,m in enumerate(rows):
        for j,(e,s,d) in enumerate((e,s,d) for e in DEVICES for s,d in WINDOWS):
            t=h[(h.method==m)&(h.entry==e)&(h.s==s)].iloc[0]
            mat[i,j]=0 if not t.full_hit else 1 if t.MC else 2 if t.reentry else 3 if pd.isna(t.geom_s) else 4
    colors=["#9ea4ad","#2b897b","#b63c38","#cc733c","#9b6d9f"]
    ax.imshow(mat,cmap=ListedColormap(colors),vmin=-.5,vmax=4.5,aspect="auto")
    ax.set_xticks(range(12),labels)
    ax.set_yticks(range(len(rows)),rows)
    ax.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,["未完整命中","通过","再入","未退净","其余未通过"])],
              ncol=5,loc="upper center",bbox_to_anchor=(.5,-.11))
    save(fig,"07_challenges","冻结组合逐车结果｜入口及覆盖首拍 × 持续拍数",h,False)

    fig,ax=plt.subplots(figsize=(10.6,5))
    x=np.arange(len(table))
    for j,(label,col) in enumerate([("运动 M","M"),("承载 C","C"),("M+C","MC"),("严格 S","S")]):
        ax.bar(x+(j-1.5)*.19,table[col],.18,label=label,color=C[j])
    ax.set_xticks(x,table.method,rotation=40,ha="right")
    ax.set_ylabel("通过组合数（每方法 12 组）")
    ax.set_ylim(0,13)
    save(fig,"08_evidence","冻结组合分层验收｜严格 S 按旧 usable，非连续承载不追认为通过",table)
    return dict(files=files,pairs=pairs,font=findfont(FONT,fallback_to_default=False))

DEVICES=["P01","P06","R2"]
from cobra_flex.span_plan import H as WINDOWS
