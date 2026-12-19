"""Show the Sensors pair's real branching and later failure, without a new rollout."""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from run_cobra_probe_study import PACK, read, path, stages
from evidence_cobra_probe import twins, log, find, values
from plot_cobra_probe import plt, export, BLUE, RED, GREEN, INK, GOLD


def render():
    assert all("audit_"+s in stages() for s in read(path("fit5").parent/"freeze.json")["batches"])
    g,stage,m="Hnewp135","ablatea","Sensors"
    pair=twins(stage,g,m)
    scores=pd.read_csv(path("audit_"+stage)/"trials.csv").set_index("id")
    data=[]
    for road in ("S09","L"):
        name=f"{g}-{road}-{m}"
        idx,r=find(stage,name)
        assert r.replace_k<0 and not r.task and scores.at[name,"own"]
        d=log(stage,name)
        raw=values(stage,idx,"raw",len(d))
        d["id"]=name
        d["slot"]=idx
        d["j"]=d.index
        d["margin_mm"]=1000*(.3-raw.reshape(len(d),100,-1)[:,:,5:7].max((1,2)))
        d["sent_rad_s"]=d.M1*np.pi/300.
        d["peak_rad_s"]=abs(raw.reshape(len(d),100,-1)[:,:,11:15]).max((1,2))
        data.append(d[["id","slot","t","j","imu_ax","chosen","front_left_encoder_rad_s",
                       "front_left_fresh","sent_rad_s","margin_mm","peak_rad_s","logit_G","logit_P","logit_S"]])
    df=pd.concat(data,ignore_index=True)
    a,b=data
    brake=int(scores.at[pair["key_L"],"send"])
    report=scores.loc[pair["key_L"]]
    late=b[(b.j>brake)&b.sent_rad_s.gt(0)].t.min()
    marks=[(pair["feedback"]*.05,brake*.05),(report.hold_hold_exit_s,late)]
    assert tuple(round(x,4) for x in marks[0]+marks[1])==(7.20,7.35,23.055,23.40)
    ranges=[(6.5,7.85),(22.75,23.95)]
    fig,axes=plt.subplots(4,2,figsize=(11.2,8.1),sharex="col")
    for col,(t0,t1) in enumerate(ranges):
        for d,c,style in ((a,BLUE,"-"),(b,RED,"--")):
            p=d[d.t.between(t0-.05,t1+.05)]
            for i,k in enumerate(("imu_ax","chosen","sent_rad_s","margin_mm")):
                if i==3 and d is a:
                    continue
                ax=axes[i,col]
                ax.plot(p.t,p[k],color=c,ls=style,drawstyle="steps-post" if i in (1,2) else "default",lw=1.6)
        for row in range(4):
            ax=axes[row,col]
            ax.set_xlim(t0,t1)
            ax.grid(axis="y",color="#e2e6ec")
            ax.axvline(marks[col][0],ls=":",color=GREEN,lw=1.4)
            ax.axvline(marks[col][1],color=GOLD,lw=1.2)
        axes[1,col].set_yticks([0,1,2],["GO","PROBE","STOP"])
        axes[1,col].set_ylim(-.2,2.2)
        axes[3,col].axhline(0,color=INK,lw=.9)
        axes[3,col].set_xlabel("任务时间（s）")
    axes[0,0].set_title("有效差异 7.200 s     /     长带首零 7.350 s")
    axes[0,1].set_title("首次保持中断 23.055 s     /     再次驱动 23.400 s")
    for ax,name in zip(axes[:,0],("纵向比力 (m/s²)","提案","实发轮速 (rad/s)","长带后轮余距 (mm)")):
        ax.set_ylabel(name)
    fig.legend(handles=[Line2D([],[],color=c,ls=ls,label=label) for c,ls,label in
                        [(BLUE,"-","S09"),(RED,"--","L"),(GREEN,":","反馈或中断"),(GOLD,"-","首零或复驱")]],
               ncol=4,loc="upper center",bbox_to_anchor=(.5,.955))
    fig.suptitle("去命令消融 Sensors  /  起点 +13.5 mm：短窗通过，长窗失守",y=.985,weight="bold",fontsize=14)
    fig.subplots_adjust(top=.86,wspace=.24,hspace=.24)
    export(PACK/"figures","06_sensors",fig,df)


if __name__=="__main__":
    render()
