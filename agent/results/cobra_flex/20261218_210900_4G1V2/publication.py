"""Publication layout. Read-only with respect to frozen ranking, plans, weights and raw data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from plot_cobra_triad import (ROOT, plt, path, read, log, save, learning, series,
                              matrix, trace, COL, ListedColormap)


def corrections(d, out):
    models = ["F0", "F1", "F2", "C5", "C4"]
    data = []
    fig, axes = plt.subplots(3, 2, figsize=(12, 7.8), sharex=True, layout="constrained")
    colors = ["#d7e6f5", "#daa145", "#ae4134"]
    for row, g in enumerate(["A","Am","Ap"]):
        for col, road in enumerate(["S09","L"]):
            ax = axes[row,col]
            mat, labels = [], []
            for model in models:
                r = d[(d.group == g)&(d.road == road)&(d.method == model)].iloc[0]
                t = log(r.batch, r.slot)
                t = t.loc[t.t.between(6.45,8.35),["t","pending","M1","M2","M4","M3","front_left_ratio"]].copy()
                t["id"], t["batch"], t["own"], t["behavior"] = r.id, r.batch, r.own, r.behavior
                t["wire_class"] = np.where(t.M1 == 0, 2, np.where(
                    (t.pending == 1)&(t.front_left_ratio < 1), 1, 0))
                mat.append(t.wire_class)
                data.append(t)
                labels.append(model + (" 过" if r.own else " 否"))
            ax.imshow(np.array(mat),aspect="auto",interpolation="nearest",cmap=ListedColormap(colors),
                      extent=(t.t.iloc[0],t.t.iloc[-1]+.05,len(models)-.5,-.5),vmin=0,vmax=2)
            ax.set_yticks(np.arange(5), labels)
            ax.set_yticks(np.arange(0.5,4),minor=True)
            ax.grid(axis="y", which="minor", color="white", lw=2)
            ax.set_xticks(np.arange(6.5,8.36,.2))
            ax.grid(axis="x",color="#555555",alpha=.3,lw=.6)
            ax.set_title(g+" · "+road)
            if row==2:
                ax.set_xlabel("实际发送时刻 k × 0.05 (s)")
    fig.suptitle("首训与纠偏：实发动作逐拍对照   |   过 = 通行或独立短停且本车承载合格", fontsize=13)
    fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(
        colors,["原导航", "探测限速","停车零包"])], loc="outside lower center", ncol=3,frameon=False)
    save(fig,pd.concat(data),out,"02_corrections")


def nominal(rows,out):
    fig, axes = plt.subplots(6,2,figsize=(12,11),sharex="col",layout="constrained",
                             gridspec_kw={"width_ratios":[1.28,1]})
    data = []
    for i,r in enumerate(rows):
        d = series(r)
        data.append(d)
        for j in range(2):
            style = dict(c=COL[i],lw=1.65,ls="--" if i else "-")
            for k,key in enumerate(["FL","ax","choice","wire","rear","progress"]):
                ax = axes[k,j]
                if k in (0,2,3):
                    ax.step(d.t,d[key],where="post",**style)
                else:
                    ax.plot(d.t,d[key],**style)
                if k==0:
                    f=d.freshL.eq(1)
                    ax.scatter(d.t[f], d.FL[f], s=10, marker="x" if i else "o", color=COL[i])
    for j,(lo,hi) in enumerate([(6.65,7.85),(5.4,19.5)]):
        for k,(key,label) in enumerate(zip(["FL","ax","choice","wire","rear","progress"],
                    ["左前反馈 (rad/s)","纵向比力 (m/s²)","网络提案","实发左前目标 (rad/s)","后轮余距 (mm)","质心坡程 (m)"])):
            ax = axes[k,j]
            ax.set_xlim(lo,hi)
            ax.grid(alpha=.25)
            if not j:
                ax.set_ylabel(label)
                ax.axvline(7.25,ls=":",color="#364766",lw=1.1)
            if k==2:
                ax.set_yticks(range(3),["GO","PROBE","STOP"])
                ax.set_ylim(-.4,2.4)
            else:
                v=pd.concat([t.loc[t.t.between(lo,hi),key] for t in data])
                pad=max(.12*(v.max()-v.min()),.002)
                ax.set_ylim(v.min()-pad,v.max()+pad)
            if k==4:
                ax.axhline(0,color=".3",lw=.8)
        axes[-1,j].set_xlabel("任务时间 (s)，提案下一拍生效")
    axes[0,0].set_title("点为新到轮速包，竖线为 j=145")
    axes[0,1].set_title("进展与制动，前进为正")
    fig.suptitle("同一权重 F0 · A-S09-F0（青实线）与 A-L-F0（红虚线）",fontsize=14)
    save(fig,pd.concat(data),out,"01_nominal")


def timing(out):
    fields = ["t","imu_ax","imu_yaw","logit_G","logit_P","logit_S","chosen","M1",
              "front_left_sample_time_s","front_left_receive_time_s","front_left_fresh","front_left_age_s"]
    fig, axes = plt.subplots(4,1,sharex=True,figsize=(10,8),layout="constrained")
    data = []
    for i, group in enumerate(("H1","H2")):
        car = group+"-S09-F0"
        x = pd.read_csv(path("external") / (car+".csv"),float_precision="round_trip")
        z = x.loc[135:150, fields].copy()
        z["car"] = car
        z["age_ms"] = 1000*z.front_left_age_s
        z["vote_gap"] = z.logit_G-z.logit_S
        data.append(z)
        for ax, key in zip(axes,["imu_ax","age_ms","vote_gap","M1"]):
            ax.step(z.t,z[key],where="post",label=group,color=COL[i],lw=1.8,ls="--" if i else "-")
            ax.scatter(z.t,z[key],s=20,c=COL[i],marker="x" if i else "o")
    for ax, label in zip(axes, ["纵向比力 (m/s²)","左前采样年龄 (ms)","GO 分数 − STOP 分数","M1 实发 (0.1 rpm)"]):
        ax.set_ylabel(label)
        ax.grid(alpha=.18)
        ax.axvline(7.15,ls=":",c="#394556")
        ax.set_xlim(6.74,7.52)
    axes[0].legend(loc="upper left",ncol=2,frameon=False)
    axes[2].axhline(0,c="#394556",lw=.7)
    axes[3].set_xlabel("任务时间 (s) · 竖线 7.15 s 决策，7.20 s 生效；全程仍按三项最大分数选择")
    fig.suptitle("S09 · F0 同一起点：H1 标称接收与 H2 增加 10 ms 接收延迟",fontsize=13)
    save(fig,pd.concat(data),out,"08_receipt")


def build(out,development):
    out.mkdir(exist_ok=False,parents=True)
    if development:
        d = pd.concat([pd.read_csv(path("audit_"+b)/"trials.csv") for b in ["first","correct","second","fourth"]])
        corrections(d,out)
        nominal([d[d.id==name].iloc[0] for name in ("A-S09-F0","A-L-F0")],out)
        learning(out,[(m,s,"history42") for m,s in [("F0","fit0"),("F1","fit1"),("F2","fit2"),("C5","fit5c"),("C4","fit4c")]])
        return
    d = pd.read_csv(path("summary")/"pairings.csv")
    d = d[~(d.batch.eq("reload_01") & d.group.eq("V"))]
    assert d.loc[d.method.eq("F0Task"),"task"].all()
    timing(out)
    matrix(d,"F0",out)
    probes = pd.read_csv(path("summary")/"probes.csv")
    for group, key in [("H1","05_H1"),("H2","06_H2"),("V","07_V")]:
        rows = [d[d.id.eq(group+"-"+road+"-F0")].iloc[-1] for road in ["S09","L"]]
        ref = probes[(probes.group=="V") & (probes.method=="Continuous5")].iloc[0] if group=="V" else None
        trace(rows,out,key,ref)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--development",action="store_true")
    a=parser.parse_args()
    build(a.output,a.development)
