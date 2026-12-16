"""Direct paired contrasts on valid prefixes, no action replay on old trajectories."""
import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_cobra_coordination import SPEC, WHEELS, first, vec, read, save, table, DT
from cobra_flex.patrol import command


def difference(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if not np.array_equal(np.isnan(x),np.isnan(y)):
        raise ValueError("Different missingness on common prefix")
    return float(np.nanmax(abs(x-y))) if x.size else 0.


def compare(a,b,first_run,second_run,cross=False):
    # b intervenes relative to a; comparison ends at first different physical input.
    sa,x,la=first_run
    sb,y,lb=second_run
    n=min(len(x),len(y))
    ticks=(n+99)//100
    left,right=la.iloc[:ticks],lb.iloc[:ticks]
    packet=first((left[["M1","M2","M4","M3"]].values!=right[["M1","M2","M4","M3"]].values).any(1))
    k=ticks if packet is None else round(packet/.05)
    end=min(n,k*100)
    if cross:
        near=(np.maximum(x[:end,3:5].max(1),y[:end,3:5].max(1))>=.24)
        if near.any():
            end=int(near.argmax())
    inputs=["ref","nav","goal","error","imu_ax","imu_yaw"]+[c for c in la if
            c.endswith(("_sample_time_s","_receive_time_s","_age_s","_fresh","_feedback_valid","_encoder_rad_s","_previous"))]
    upto=min(ticks,end//100+1)
    errors=dict(settle=difference(sa,sb),raw=difference(x[:end],y[:end]),
                wire=difference(vec(left,"sent")[:end//100],vec(right,"sent")[:end//100]),
                received=difference(left[inputs][:upto],right[inputs][:upto]))
    good=max(errors["settle"],errors["raw"])<=1e-6 and errors["wire"]<=1e-8 and errors["received"]<=1e-7
    def changed(field):
        return first((abs(vec(left,field)-vec(right,field))>1e-9).any(1))
    def response(j):
        return first((abs(x[:n,j:j+4]-y[:n,j:j+4])>1e-7).any(1),DT,1)
    target,torque,omega=response(23),response(35),response(11)
    encoder=changed("encoder_rad_s")
    imu=first((abs(left[["imu_ax","imu_yaw"]].values-right[["imu_ax","imu_yaw"]].values)>1e-7).any(1))
    nav=first(abs(left.nav.values-right.nav.values)>1e-7)
    effective=all(z is not None for z in (packet,target,torque,omega)) and min(target,torque,omega)>packet
    delta={c:b[c]-a[c] for c in ("exit_s","post_exit_confirm_s","deficit30_m","rollback_mm","max_y",
                                 "heading_max_rad","sustained_s","mismatch_rms","last5_v")}
    return dict(control=a.id,case=b.id,cross=cross,prefix_s=end*DT,prefix_ok=good,**errors,
                first_candidate=changed("candidate"),first_ratio=changed("ratio"),first_speed=changed("v"),
                packet_s=packet,first_target=target,first_torque=torque,first_omega=omega,first_encoder=encoder,
                first_imu=imu,first_nav=nav,effective=effective,base_result=a.outcome,result=b.outcome,
                **{"delta_"+key:value for key,value in delta.items()})


def pair_list(methods):
    pairs=[("B1",m) for m in methods if m!="B1"]
    for model in ("T","F","H4"):
        for d in "124":
            pairs.append((model+"-L"+d,model+"-E"+d))
        for time in ("-E","-L"):
            pairs.extend((model+time+d,model+time+"4") for d in "12")
    pairs.extend((other,"H4-N") for other in ("H4-N1","H4-N2","H4-NS","H2-N","S4-N","F4-N","U0","U1","H4-E4"))
    pairs.extend([("F-E4","F4-N"),("U0","U1")])
    return [(m,n) for m,n in pairs if m in methods and n in methods]


def summarize(root,batches):
    base=root/"analysis"
    def merged(file):
        return pd.concat([pd.read_csv(base/s/(file+".csv")) for s in batches],ignore_index=True)
    df=merged("conditions")
    assert df.id.is_unique
    index=df.set_index("id",drop=False)
    @lru_cache(maxsize=40)
    def data(key):
        row=index.loc[key]
        d=base/row.stage
        return (np.load(root/row.stage/"settling.npy",mmap_mode="r")[:,row.slot],
                np.load(d/(key+".npy"),mmap_mode="r"),pd.read_csv(d/(key+".csv")))
    pairs=[]
    for medium,group in df.groupby("medium",sort=False):
        for a,b in pair_list(group.method.tolist()):
            left,right=medium+"-"+a,medium+"-"+b
            pairs.append(compare(index.loc[left],index.loc[right],data(left),data(right)))
    for method,group in df.groupby("method",sort=False):
        for _,r in group[group.medium!="D"].iterrows():
            ref="D-"+method
            pairs.append(compare(index.loc[ref],r,data(ref),data(r.id),True))
    pairs=pd.DataFrame(pairs)
    history_ok={}
    for key in df.id:
        relevant=pairs[(pairs.control==key)|(pairs.case==key)]
        history_ok[key]=bool(len(relevant) and relevant.prefix_ok.all())
    rows=[]
    timeline=[]
    phases=[]
    for _,r in df.iterrows():
        key=r.id
        dry="D-"+r.method
        ok=history_ok[key] and history_ok[dry] and bool(index.loc[dry].dry_pass)
        own=data(key)
        sa,x,log=own
        # Partition the already recorded applied ratios offline; never feed geometry to the policy.
        begin=log.t.to_numpy()
        finish=begin+log.duration.to_numpy()
        front,rear=min(r.end_s,r.first_front_s),min(r.end_s,r.first_rear_s)
        for phase,lo,hi in (("approach",3.,front),("between",front,rear),("after",rear,r.end_s)):
            span=(np.minimum(hi,finish)-np.maximum(lo,begin)).clip(0)
            if span.sum()<=0:
                continue
            a=vec(log,"ratio")
            avg=np.average(a,axis=0,weights=span)
            phases.append(dict(id=key,phase=phase,begin_s=lo,end_s=hi,
                               mean_ratio=avg.mean(),mean_spread=np.average(np.ptp(a,axis=1),weights=span),
                               **dict(zip(WHEELS,avg))))
        basekey=r.medium+"-B1"
        sb,ref,nav=data(basekey)
        both=min(len(x),len(ref))
        t=r.first_packet_s
        cross=pairs[(pairs.case==key)&pairs.cross]
        before=cross.iloc[0].first_encoder if len(cross) else np.nan
        paired_imu=cross.iloc[0].first_imu if len(cross) else np.nan
        signals=[s for s in (before,paired_imu) if pd.notna(s)]
        first_signal=min(signals) if signals else None
        effect=None
        if key!=basekey:
            pair=pairs[(pairs.case==key)&(pairs.control==basekey)].iloc[0]
            if pair.effective:
                effect=max(pair.first_target,pair.first_torque)
        if pd.isna(r.first_rear_s):
            category="no_rear"
        elif effect is None:
            category="no_effect"
        elif effect<r.first_front_s:
            category="before_front"
        elif r.first_front_s<effect<r.first_rear_s:
            category="between"
        else:
            category="after_front_window"
        if pd.notna(t):
            k=round(t*20)
            pos=sa[-1,3:7] if not k else x[k*100-1,3:7]
        else:
            pos=[None]*4
        rows.append(dict(**r.to_dict(),prefix_ok=history_ok[key],dry_ok=bool(index.loc[dry].dry_pass),
                         qualified=bool(ok and r.contact_ok and not r.route_lost),effect_s=effect,
                         lead_rear_s=None if effect is None else r.first_rear_s-effect,phase=category,
                         paired_encoder_s=before,early_vs_encoder=(t<before) if pd.notna(before) and pd.notna(t) else None,
                         paired_imu_s=paired_imu,paired_first_signal_s=first_signal,
                         before_paired_signal=(t<first_signal) if first_signal is not None and pd.notna(t) else None,
                         **{w+"_at_packet_m":v for w,v in zip(WHEELS,pos)}))
        size=min(len(nav),len(log))
        for j,w in enumerate(WHEELS):
            def diff(field):
                return first(abs(log[w+"_"+field].values[:size]-nav[w+"_"+field].values[:size])>1e-9)
            def physical(idx):
                return first(abs(x[:both,idx+j]-ref[:both,idx+j])>1e-7,DT,1)
            timeline.append(dict(id=key,wheel=w,candidate_s=diff("candidate"),allowed_s=diff("ratio"),
                  v_s=diff("v"),packet_s=diff("sent"),ramp_target_s=physical(23),requested_s=physical(27),
                  applied_s=physical(35),omega_s=physical(11),com_velocity_s=first(
                      (abs(x[:both,7:10]-ref[:both,7:10])>1e-7).any(1),DT,1),
                  entry_s=first(x[:,j+3]>=.3,DT,1),position_first_packet=pos[j]))
    full=pd.DataFrame(rows)
    ix=full.set_index("id")
    pairs["qualified"]=[not r.cross and r.prefix_ok and r.effective and ix.loc[r.control].qualified
                        and ix.loc[r.case].qualified for _,r in pairs.iterrows()]
    table(full,base/"conditions.csv")
    table(phases,base/"ratio_phases.csv")
    table(timeline,base/"wheel_timeline.csv")
    table(pairs,base/"contrasts.csv")
    for name in ("geometry","tiles","events","contacts","gaps"):
        table(merged(name),base/(name+".csv"))
    table(full[["id","contact30","contact_ok","dry_ok","prefix_ok","route_lost","qualified","outcome",
                "contact_min_fraction","max_no_contact_s","both_axles_supported_fraction"]],base/"validity.csv")
    print(full[["id","end_s","outcome","first_packet_s","effect_s","lead_rear_s","qualified"]].to_string(index=False))
    if len(full)==72:
        main=full[full.medium=="O070"]
        valid=ix.loc["O070-B1"].outcome=="no_exit"
        winners=main.loc[main.all_exited,"method"].tolist() if valid else []
        winner=next((m for m in SPEC["swap"] if m in winners),None)
        save(root/"swap_decision.json",dict(winner=winner,priority=list(SPEC["swap"]),baseline=bool(valid),
                                            exits=winners))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--base-only",action="store_true")
    args=cli.parse_args()
    summarize(args.root,["base_main","base_guard"]+([] if args.base_only else ["play_main","play_guard"]))
