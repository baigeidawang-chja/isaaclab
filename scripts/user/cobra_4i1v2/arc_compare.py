"""Post-hoc, same-station diagnostics only. The tracking gate is unchanged."""
import csv
from figures import PACK, np, plt, save
from measure import write_table


def render():
    variables=("tangent_m_s","FR_limited","FL_load","arc_guard")
    ylabel=("Progress (m/s)","FR clipped (%)","FL visible (%)","Guard (ticks)")
    study=[("reference_arcs","00_p0_S5_N_C","C18 p0","#10565f"),("reference_arcs","14_d1_S5_N_C","C19 d1","#5b9f6d"),
           ("frozen_arcs","00_v0_S5_N_C","C24 v0","#bc381c"),("frozen_arcs","08_v1_S5_N_C","C24 v1","#925a9b"),
           ("frozen_arcs","00_v2_S5_N_C","C24 v2","#e39b2e")]
    fig,axs=plt.subplots(4,1,sharex=True,figsize=(10,8))
    summary=[]
    for source,case,label,color in study:
        with (PACK/source/"trace.csv").open() as f:
            rows=[r for r in csv.DictReader(f) if r["case"]==case and r["phase"]=="change"]
        def column(key):
            return np.asarray([float(r[key]) for r in rows])
        x=column("s_m")
        region=(x>=-1.30)&(x<=-1.24)
        assert region.any()
        summary.append(dict(src=source,case=case,version=label,n=int(region.sum()),max_guard=column("arc_guard").max(),
                     **{k:column(k)[region].mean() for k in (*variables[:-1],"FR_speed_rad_s","RR_speed_rad_s","FR_cmd_rad_s")}))
        for ax,k,name in zip(axs,variables,ylabel):
            y=column(k)*(100 if k in variables[1:3] else 1)
            ax.plot(x,y,color=color,lw=1.1,label=label,ls="--" if source.startswith("reference") else "-")
            ax.set_ylabel(name)
    for ax in axs:
        ax.axvspan(-1.30,-1.24,color="#888888",alpha=.10)
        ax.set_xlim(-1.43,-1.14)
    axs[0].axhline(.07,color="black",ls=":",lw=1.)
    axs[-1].axhline(41,color="black",ls=":",lw=1.)
    axs[-1].set_xlabel("Uphill station at interval start (m)")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="upper center",ncol=5,frameon=False,bbox_to_anchor=(.5,.956))
    fig.suptitle("S5 N | outbound lane change | dashed: completed development cases; solid: held-out cancellations")
    out=PACK/"frozen_arcs"
    save(out,"05_comparison",fig,"50 ms intervals. Dotted: 0.07 m/s lower tolerance and 41-tick cancellation. Shaded: common station range. All fail strict C.")
    write_table(out/"matched.csv",summary)


if __name__=="__main__":
    render()
