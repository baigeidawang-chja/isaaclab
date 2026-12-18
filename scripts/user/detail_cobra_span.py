"""Read-only post-freeze counterexamples. Never update policy, selection or adjudication."""
from pathlib import Path
import numpy as np
import pandas as pd
from run_cobra_span import stage,finished,read
from analyze_cobra_retreat import csv
from verify_cobra_span import AX
from plot_cobra_span import C,FONT,plt


def review(root,out):
    a=stage(root,"audit")
    h=pd.read_csv(a/"H.csv")
    methods=finished(root,"lock")["winners"]
    selected=h[(h.method==methods["learn"])&~h.MC].sort_values("entry")
    comparison=[]
    for v in h[(h.method==methods["learn"])].itertuples():
        for key in [methods["T"],methods["C"],methods["Odo"],"M0","M1","M2","Mask","L_old"]:
            peer=h[(h.method==key)&(h.entry==v.entry)&(h.s==v.s)].iloc[0]
            comparison.append(dict(entry=v.entry,s=v.s,d=v.d,new=v.id,baseline=key,other=peer.id,
                new_R=v.R,other_R=peer.R,new_mm=v.clearance_mm,other_mm=peer.clearance_mm,
                new_MC=v.MC,other_MC=peer.MC,first_break_new=v.motion_break,first_break_other=peer.motion_break,
                new_over=v.over_mm,other_over=peer.over_mm,identical=v.trajectory==peer.trajectory))
    csv(out,"specific_pairs",comparison)
    pts=[]
    failures=[]
    plt.rcParams.update({"font.family":FONT,"axes.unicode_minus":False,"pdf.fonttype":42,
                         "font.size":10,"legend.frameon":False})
    fig,axes=plt.subplots(2,len(selected),figsize=(10.6,6.1),squeeze=False,sharex=True)
    for i,r in enumerate(selected.itertuples()):
        p=Path(r.path)
        raw=np.concatenate([np.load(f,mmap_mode="r")[:,r.slot,:].copy()
                for f in sorted(p.glob("raw_[0-9]*.npy")) if int(f.stem.split("_")[-1])>737])
        assert len(raw)==30000
        t=np.arange(1,len(raw)+1)/2000
        w=raw[:,11:15]
        trigger=(np.abs(w)>.2).any(1)&(t>r.motion_confirm)
        assert abs(t[trigger][0]-r.motion_break)<1e-8
        peak=np.abs(w).max(1)
        dr=(t-r.motion_break)*1000
        speed=1000*np.hypot(raw[:,7:10]@AX,raw[:,8])
        window=np.flatnonzero(abs(dr)<=20.0001)
        wheel=int(np.argmax(abs(w[trigger][0])))
        assert abs(peak[trigger][0]-r.break_rad_s)<1e-7
        failures.append(dict(id=r.id,wheel=r.break_wheel,confirm_s=r.motion_confirm,
            first_break_s=r.motion_break,postconfirm_wheel_bad_samples=int(trigger.sum()),
            postconfirm_wheel_bad_runs=int(np.diff(np.r_[0,trigger*1]).clip(min=0).sum()),
            at_break_rad_s=w[trigger, wheel][0],planar_speed_mm_s=speed[trigger][0],
            end_mm=r.clearance_mm,MC=r.MC))
        for j in window:
            pts.append(dict(id=r.id,t_s=t[j],from_break_ms=dr[j],speed_mm_s=speed[j],
                   **dict(zip(["FL","FR","RL","RR"],w[j])),trigger=trigger[j],
                   load_N=raw[j,19+wheel],submitted_Nm=raw[j,35+wheel]))
        x=dr[window]
        top,bot=axes[:,i]
        for b,label in enumerate(["FL","FR","RL","RR"]):
            top.plot(x,w[window,b],lw=1.05,label=label,color=C[b])
        for val in (-.2,.2):
            top.axhline(val,color="#444",lw=.8,ls="--")
        top.set_ylim(-.25,.25)
        top.scatter([0.],[w[trigger,wheel][0]],color="#111",s=28,zorder=4)
        top.set_title(f"{r.entry}：{r.motion_break:.4f} s，{['FL','FR','RL','RR'][wheel]} 首次越限")
        bot.plot(x,speed[window],lw=1.3,color=C[0])
        bot.axhline(10.,ls="--",lw=.8,color="#444")
        bot.set_ylim(0,11)
        bot.set_xlabel("相对首次退出保持的时刻 (ms)")
        for ax in (top,bot):
            ax.axvline(0,lw=.7,ls=":",color="#111")
            ax.grid(alpha=.14)
    axes[0,0].set_ylabel("原始角速度 (rad/s)")
    axes[1,0].set_ylabel("坡面内车速模 (mm/s)")
    fig.suptitle("早中断 W(6,3)｜首次确认后的轮速越限与车体响应（各 81 点，虚线为原门槛）")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=4)
    fig.tight_layout(rect=(0,.07,1,.97))
    for ext in ("png","pdf"):
        fig.savefig(out/("09_spikes."+ext),dpi=300,bbox_inches="tight")
    plt.close(fig)
    csv(out,"09_spikes",pts)
    csv(out,"violations",failures)
    certified=[]
    for name in read(root/"state.json")["stages"]:
        if not name.startswith("score_"):
            continue
        p=stage(root,name)
        for r in read(p/"rows.json"):
            if r["learned"]:
                certified.append(r)
    proofs=pd.concat([pd.read_csv(stage(root,"score_"+b)/"replay.csv").assign(batch=b)
                      for b in {r["batch"] for r in certified}],ignore_index=True)
    proofs=proofs[proofs.kind!="Odo"]
    assert len(proofs)==len(certified) and not proofs.mismatch.any()
    proofs.to_csv(out/"replayed.csv",index=False)
    return dict(bad=len(failures),samples=len(pts),learned=len(certified),ticks=300*len(certified),
             hidden_max=proofs.hidden_error.max(),prob_max=proofs.prob_error.max(),mismatches=0)
