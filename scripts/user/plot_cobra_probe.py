"""Article figures for measured trials only; every panel exports its underlying rows."""
import argparse
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

from report_cobra_probe import save, ROOT, GROUPS, read, rolling
from evidence_cobra_probe import twins, find, values, log


BLUE="#1e5599"
GREEN="#007965"
RED="#b03536"
GOLD="#ad6500"
GREY="#6a7585"
INK="#202632"
mpl.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"],"font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#bac1c7",
                     "axes.labelcolor":INK,"text.color":INK,"xtick.color":INK,"ytick.color":INK,
                     "pdf.fonttype":42,"axes.unicode_minus":False,"legend.frameon":False})


def export(out,stem,fig,data):
    save(data,out,stem)
    for ext in ("pdf","png"):
        fig.savefig(out/f"{stem}.{ext}",dpi=300,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)


def dev_timing(n,out):
    from round_cobra_probe import read_stages
    notes=[]
    for k in range(1,n+1):
        x=pd.read_csv(ROOT/f"evidence_{k}.csv")
        actual=read_stages(f"challenge{k}").set_index("id")
        for g,s in x.groupby("group"):
            p=s[s.method=="Probe"].iloc[0]
            m=s[s.method!="Probe"].iloc[0]
            offset=1000*GROUPS[g]["offset"]
            request=actual.at[g+"-L-"+m.method,"request"]
            notes.append(dict(group=g,model=m.method,round=k,offset=offset,HU=p.hu_l,probe=p.wait,
                          feedback=m.feedback-m.hu_l,decision=request-m.hu_l,
                          vote=m.first_vote-m.hu_l,actual_go=m.first_short_go-m.hu,wire=m.first_wire-m.hu,
                          first_probe=m.first_long_probe-m.hu_l))
    df=pd.DataFrame(notes).sort_values(["probe","offset"]).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(10,.28*len(df)+2.1))
    y=np.arange(len(df))
    for i in y[::2]:
        ax.axhspan(i-.47,i+.47,color="#f3f6fa",zorder=0)
    # The Probe horizon and the actual history must not be conflated.
    for name,off,c,marker,label in [
        ("probe",-.2,GREY,"|","持续探测对照：有效分化"),
        ("feedback",0,GREEN,"o","自主共同前缀：有效分化"),
        ("decision",.2,RED,"x","自主长带：首次停车提案")]:
        ax.scatter(df[name]*50,y+off,s=34 if marker!="|" else 98,
                   linewidths=1.5,c=c,marker=marker,label=label,zorder=3)
    ax.set_yticks(y,[f"R{r.round}   {r.offset:+5.1f} mm    j₀={int(r.HU)}"
                     if pd.notna(r.HU) else f"R{r.round}   {r.offset:+5.1f} mm    未启动"
                     for r in df.itertuples()])
    ax.set_ylim(len(df)-.45,-.55)
    ax.grid(axis="x",color="#dfe5ea")
    ax.set_xlabel("距 HU 首次激活（ms）；未发生或共同历史已截断的点留空")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.002),ncol=3,fontsize=9)
    ax.set_title("各批首次挑战：信息抵达与实际制动决策",loc="left",weight="bold",pad=35)
    export(out,"01_timing",fig,df)


def development(n,out):
    changes=rolling(n,out)
    fig,ax=plt.subplots(figsize=(10,4.6))
    colors=[GREY,BLUE,GREEN]
    rows=[]
    for k,seg in changes.groupby("round"):
        count=seg.n.iloc[0]
        pos=np.arange(len(seg))*.16-.08*(len(seg)-1)+k
        for i,(p,r) in enumerate(zip(pos,seg.itertuples())):
            rows.append(dict(round=k,position=p,stage=r.stage,model=r.method,J=r.J,
                             over=r.L_over,active=r.J_active,n=r.n))
            color=colors[0 if i==0 else 1+(i-1)%2]
            ax.bar(p,r.J,.137,color=color,alpha=.57 if i>0 and i<3 and len(seg)>3 else 1)
            ax.scatter(p,r.L_over,c=RED,s=35,marker="x",linewidths=1.7,zorder=4)
            ax.text(p,max(r.J,r.L_over)+.26,str(r.J),ha="center",weight="bold",color=color)
    ax.set_xticks(np.arange(1,n+1),[f"R{i}（{changes.loc[changes['round']==i,'n'].iloc[0]} 对）" for i in range(1,n+1)])
    ax.set_yticks(np.arange(0,9,2))
    ax.set_ylim(-.28,9)
    ax.set_xlim(.47,n+.53)
    ax.set_ylabel("联合通过 / 后轮越界（对）")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e6ebf1")
    ax.set_title("开发集：加入该批数据前后，同起点 S09 / L 配对实测",weight="bold",loc="left",pad=32)
    h=[Line2D([],[],color=c,lw=7,label=t) for c,t in zip(colors,["首次挑战","M1","M2"])]
    h.append(Line2D([],[],color=RED,marker="x",ls="",label="长带越界数"))
    ax.legend(handles=h,loc="lower left",bbox_to_anchor=(0,1),ncol=4)
    ax.set_xlabel("数字为联合通过数（行为及本车载荷）；同批浅色为初训，深色为该批末次训练")
    export(out,"03_learning",fig,pd.DataFrame(rows))


def branches(out,arms):
    # Do not combine earlier GO-pulse histories with continuous probing.
    df=arms[arms.prefix & arms.forced_suffix & arms.common_probe & arms.cap.eq(.05)].copy()
    df=df[((df.road=="S09")&df.target.eq("GO"))|((df.road=="L")&df.target.eq("STOP"))]
    groups=[g for g in df.group.unique() if GROUPS[g]["split"].startswith("R")
            and not GROUPS[g]["phase"] and not GROUPS[g]["delay"]]
    df=df[df.group.isin(groups)]
    data=pd.concat([pd.read_csv(ROOT/f"evidence_{i}.csv") for i in range(1,6)])
    info=data[data.method=="Probe"].set_index("group")
    order=info.loc[groups].sort_values(["wait","hu"]).index.tolist()
    df["feedback"]=df.group.map(info.feedback)
    df["relative_ms"]=(df.switch_j-df.feedback)*50
    fig,ax=plt.subplots(figsize=(10,.27*len(order)+2.1))
    for i in range(0,len(order),2):
        ax.axhspan(i-.48,i+.48,color="#f3f6fa",zorder=0)
    ax.axvline(0,color=GREY,lw=1.2,ls="--")
    for road,offset,c,sym,tag in [("S09",-.19,BLUE,"o","短带放行"),("L",.19,GREEN,"s","长带制动")]:
        v=df[df.road.eq(road)]
        for ok in (True,False):
            p=v[v.own.eq(ok)]
            ax.scatter(p.relative_ms,p.group.map(order.index)+offset,marker=sym if ok else "x",
                       s=20 if ok else 12,c=c if ok else RED,label=tag+("合格" if ok else "未通过"),zorder=3)
    ax.set_yticks(range(len(order)),[f"{GROUPS[g]['split']}   {GROUPS[g]['offset']*1000:+.1f} mm" for g in order])
    ax.set_ylim(len(order)-.5,-.6)
    ax.set_title("持续探测后实际测过的放行与制动点",loc="left",weight="bold",pad=32)
    ax.set_xlabel("提案相对同前缀有效分化的时间（ms）；实发另加 50 ms，空白处不作推断")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=4,fontsize=9)
    ax.grid(axis="x",color="#e1e5e9")
    export(out,"02_discrete",fig,df)


def held(out,comparisons):
    cfg=read(ROOT/"freeze.json")
    winner=cfg["winner"]
    methods=["F0","Fixed","Rule","M1","M2","Recent",winner+"43",winner+"44",
             "Single","Sensors","OnlyCmd","NoProbe",winner+"Task"]
    data=comparisons[comparisons.cohort.isin(["Hnew","Hdelay"])&comparisons.method.isin(methods)].copy()
    data["offset"]=data.group.map(lambda g:GROUPS[g]["offset"]*1000)
    order=data.sort_values(["cohort","offset"],ascending=[False,True]).group.unique()
    assert len(order)==10
    matrix=np.full((len(methods),10),-1)
    for x in data.itertuples():
        i,j=methods.index(x.method),list(order).index(x.group)
        matrix[i,j]=4 if x.crossing else (3 if x.J else 2 if x.long else 1 if x.short else 0)
    labels=["未测","均未通过","仅短带","仅长带","联合","越界"]
    colors=["#e7eaf0","#434c5e","#e9bf7f","#88bce1",GREEN,RED]
    fig,ax=plt.subplots(figsize=(10,6.8))
    ax.imshow(matrix,aspect="auto",cmap=ListedColormap(colors),vmin=-1,vmax=4,interpolation="none")
    for i,row in enumerate(matrix):
        for j,v in enumerate(row):
            ax.text(j,i,labels[v+1],ha="center",va="center",
                    color="white" if v in (0,3,4) else INK,fontsize=9)
    ax.set_xticks(range(10),[f"{GROUPS[g]['offset']*1000:+.1f}" for g in order])
    ax.set_yticks(range(len(methods)),[(m+"  *" if m==winner else m) for m in methods])
    ax.set_xticks(np.arange(-.5,10,1),minor=True)
    ax.set_yticks(np.arange(-.5,len(methods),1),minor=True)
    ax.grid(which="minor",linewidth=1.5,color="white")
    ax.tick_params(which="both",length=0)
    ax.axvline(5.5,color=INK,lw=1.6)
    ax.set_title("冻结检验：S09 通行与 L 短停（均含本车载荷）",loc="left",weight="bold",pad=31)
    ax.text(.3,1.013,"六个独立起点",ha="center",transform=ax.transAxes)
    ax.text(.8,1.013,"同起点额外延迟 10 ms",ha="center",transform=ax.transAxes)
    ax.set_xlabel("沿坡偏移（mm）   * 预选主模型；长带越界优先标红。Task 含任务撤权，不计自主成绩。",labelpad=10)
    export(out,"04_held",fig,data)


def episodes(out,selection):
    # Both columns must be the same checkpoint. No pairing of a learned
    # S09 with the L outcome of a different model.
    assert len(selection)==2
    fig,axs=plt.subplots(5,2,figsize=(11.6,10.2),sharex="col")
    points=[]
    weights=set()
    for col,(stage,g,method) in enumerate(selection):
        pair=twins(stage,g,method)
        start=int(pair["hu"])
        feedback=pair["feedback"]
        assert start==pair["hu_l"]
        stop=pair["first_long_stop"]
        top=min(210,max(start+23,(stop or start)+9,(feedback or start)+9))
        for road,c,ls in (("S09",BLUE,"-"),("L",RED,"--")):
            key=f"{g}-{road}-{method}"
            index,r=find(stage,key)
            assert r.model and not r.task and r.replace_k<0
            weights.add(r.sha)
            f=log(stage,key,top+1)
            q=f.iloc[start-2:top+1].copy()
            t=(q.index-start)*50
            raw=values(stage,index,"raw",top+1)
            rear=1000*(.30-raw[:,5:7].max(1))
            q["margin_mm"]=rear[q.index*100-1]
            q["relative_ms"]=t
            q["spin"]=q.front_left_encoder_rad_s
            q["fresh"]=q.front_left_fresh
            q["group"]=g
            q["stage"]=stage
            q["id"]=key
            q["j"]=q.index
            q["feedback_tick"]=feedback
            q["HU"]=start
            points.append(q[["stage","id","group","j","relative_ms","HU","feedback_tick","imu_ax",
                             "spin","fresh","chosen","M1","margin_mm","front_left_sample_time_s","front_left_receive_time_s"]])
            for row,name in enumerate(["imu_ax","spin","chosen","M1","margin_mm"]):
                yy=q[name].astype(float)
                if row==3:
                    yy=yy*(np.pi/300)
                ax=axs[row,col]
                ax.plot(t,yy,ls=ls,lw=1.55,c=c,drawstyle="steps-post" if 1<=row<=3 else "default")
                if row==1:
                    ok=q.fresh==1
                    ax.scatter(t[ok],yy[ok],s=18,edgecolor=c,facecolor="white" if road=="L" else c,lw=.9)
        for row,label in enumerate(["IMU 纵向比力 (m/s²)","左前轮接收 (rad/s)","本拍提案","实发轮速 (rad/s)","后轮入口余距 (mm)"]):
            ax=axs[row,col]
            ax.grid(axis="y",color="#e2e6ec")
            ax.set_xlim(-100,(top-start)*50)
            if feedback is not None:
                ax.axvline((feedback-start)*50,ls=":",color=GREEN,lw=1.7)
            if stop is not None:
                ax.axvline((stop+1-start)*50,color=GOLD,alpha=.9,lw=1)
            if row==2:
                ax.set_yticks([0,1,2],["GO","PROBE","STOP"])
                ax.set_ylim(-.22,2.22)
            if row==4:
                ax.axhline(0,c=INK,lw=.8)
            if not col:
                ax.set_ylabel(label)
        axs[0,col].set_title(f"{g}   /   {1000*r.offset:+.1f} mm   /   HU 第 {start} 拍")
        axs[4,col].set_xlabel("相对激活时刻（ms）")
    assert len(weights)==1
    handles=[Line2D([],[],color=c,ls=ls,label=t) for c,ls,t in [
        (BLUE,"-","S09"),(RED,"--","L"),(GREEN,":","共同前缀有效反馈"),(GOLD,"-","L 首个零包")]]
    handles.append(Line2D([],[],color=GREY,ls="",marker="o",label="本拍新收轮速"))
    fig.legend(handles=handles,ncol=5,loc="upper center",bbox_to_anchor=(.5,.954))
    fig.suptitle("同一权重在两种接近历史上的响应与分流",weight="bold",fontsize=14,y=.981)
    fig.subplots_adjust(top=.879,wspace=.23,hspace=.22)
    export(out,"05_history",fig,pd.concat(points,ignore_index=True))
