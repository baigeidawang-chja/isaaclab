"""Cross-batch 4E-0 qualification, application-level contrasts and review tables."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from run_cobra_critical import ORDER, SPEC, read, sha
from analyze_cobra_critical import DT, TANGENT, WHEELS, spans, first_step, table, raw_data, save


def points_for(path):
    """Filtered normal contribution per wheel/ground tile. Compare to unfiltered net Z."""
    if read(path/"contact_source.json")["status"]!="read":
        return None
    n=len(SPEC["order"][path.name])
    parts=[]
    start=0
    for f in sorted(path.glob("points_[0-9]*.npy")):
        count=int(f.stem[7:])*100-start
        p=np.load(f)
        k,body,tile=p[:,:3].astype(int).T
        assert ((0<=k)&(k<count)&(0<=body)&(body<4*n)&(0<=tile)&(tile<3)).all()
        index=(k*4*n+body)*3+tile
        z=np.bincount(index,weights=p[:,3]*p[:,9],minlength=count*4*n*3)
        parts.append(z.reshape(count,n,4,3))
        start+=count
    return np.concatenate(parts) if parts else None


def describe_contacts(name, data, points, switch, rows):
    if points is None:
        rows.append(dict(id=name,status="NA"))
        return
    assert len(points)==len(data)
    z=data[:,19:23]
    for j,w in enumerate(WHEELS):
        center=data[:,j+3].astype(float)
        a,b,c=(points[:,j]>.01).T
        ii=switch*100-1
        hits=np.flatnonzero(b)
        delta=abs(points[:,j].sum(axis=1)-z[:,j])
        tail=points[-10000:,j,:]
        rows.append(dict(id=name,wheel=w,status="filtered",first_strip_load_s=(hits[0]+1)*DT if len(hits) else None,
                         approach_at_step_N=points[ii,j,0],strip_at_step_N=points[ii,j,1],
                         approach_and_strip_s=np.sum(a&b)*DT,strip_and_exit_s=np.sum(b&c)*DT,
                         first_strip_center_offset_mm=(center[hits[0]]-.3)*1000 if len(hits) else None,
                         inside_with_approach_s=np.sum((center>=.3)&a)*DT,
                         last5_approach_z=tail[:,0].mean(),last5_strip_z=tail[:,1].mean(),
                         last5_exit_z=tail[:,2].mean(),
                         last5_approach_s=np.sum(a[-10000:])*DT,last5_strip_s=np.sum(b[-10000:])*DT,
                         last5_exit_s=np.sum(c[-10000:])*DT,
                         net_z_error_max_N=delta.max(),net_z_error_rms_N=np.sqrt(np.mean(delta**2)),
                         flag_mismatches=int(((points[:,j].sum(axis=1)>.01)!=(z[:,j]>.01)).sum())))


def interventions(medium, histories, traces, compare, visible):
    for left,right in [("B1","R"),("B1","W"),("R","W")]:
        a,b=medium+"-"+left,medium+"-"+right
        x,y=traces[a],traces[b]
        n=min(len(x),len(y))
        first=lambda d: int(np.flatnonzero(d)[0]) if d.any() else None
        diff=lambda col: first(abs(x[col][:n].values-y[col][:n].values)>1e-10)
        k=diff("v")
        i=diff("sent")
        p,q=histories[a],histories[b]
        m=min(len(p),len(q))
        def response(j):
            h=first((abs(p[:m,j:j+4]-q[:m,j:j+4])>1e-7).any(1))
            return None if h is None else (h+1)*DT
        result=dict(medium=medium,base=left,branch=right,
                    first_action_s=k*.05 if k is not None else None,
                    first_packet_s=i*.05 if i is not None else None,
                    first_ramp_s=response(23),first_wheel_s=response(11),first_effort_s=response(35))
        result["effective"]=all(v is not None for v in result.values())
        if k is not None:
            # State before the first action difference includes the observation at that tick.
            result["same_history"]=(np.max(abs(p[:100*k]-q[:100*k]))<=SPEC["raw_atol"] and
                                    x.iloc[:k].equals(y.iloc[:k]))
            seen=[c for c in x if c.endswith(("_encoder_rad_s","_sample_time_s","_receive_time_s",
                                               "_age_s","_feedback_valid","_fresh")) or
                  c in ("t","ref","nav","imu_ax","imu_yaw","last_sent")]
            result["same_feedback"]=np.allclose(x[seen].iloc[:k+1],y[seen].iloc[:k+1],
                                                 rtol=0,atol=SPEC["feedback_atol"],equal_nan=True)
            result["base_cmd"]=x.v.iat[k]
            result["branch_cmd"]=y.v.iat[k]
            visible.append(dict(medium=medium,base=left,branch=right,**x[seen].iloc[k].to_dict()))
        compare.append(result)


def evidence(traces,clock):
    """Paired differences only, not thresholds for a deployable detector."""
    rows=[]
    cols=[w+"_encoder_rad_s" for w in WHEELS]
    for medium in ("O080","O075","O070"):
        for base in ["D","O080","O075"]:
            if list(SPEC["materials"]).index(base)>=list(SPEC["materials"]).index(medium):
                continue
            a,b=traces[base+"-B1"],traces[medium+"-B1"]
            h=clock+1
            dx=b[cols].values[:h]-a[cols].values[:h]
            diff=dx[:,:2].mean(1)-dx[:,2:].mean(1)
            k=np.flatnonzero((abs(dx)>1e-9).any(1))
            seen=np.flatnonzero(abs(b.nav[:h]-a.nav[:h])>1e-10)
            rows.append(dict(base=base,medium=medium,first_encoder_s=k[0]*.05 if len(k) else None,
                             first_nav_s=seen[0]*.05 if len(seen) else None,
                             peak_encoder_delta=float(np.nanmax(abs(dx))),peak_axis_delta=float(np.nanmax(abs(diff))),
                             axis_delta=diff[-1],nav_delta=b.nav.iat[clock]-a.nav.iat[clock],
                             ax_delta=b.imu_ax.iat[clock]-a.imu_ax.iat[clock],
                             yaw_delta=b.imu_yaw.iat[clock]-a.imu_yaw.iat[clock],
                             **{w+"_delta":dx[-1,j] for j,w in enumerate(WHEELS)}))
    return rows


def decision_rows(traces, switch):
    rows=[]
    for name,log in traces.items():
        tick=log.iloc[switch]
        window=log.iloc[switch-5:switch+1]
        cols=[w+"_encoder_rad_s" for w in WHEELS]
        speed=window[cols].values
        gap=speed[:,:2].mean(axis=1)-speed[:,2:].mean(axis=1)
        seen={c:tick[c] for c in log if c.endswith(("_encoder_rad_s","_age_s","_feedback_valid",
                                                  "_fresh","_sample_time_s","_receive_time_s"))}
        rows.append(dict(id=name,t=tick.t,last_v=log.v.iat[switch-1],nav=tick.nav,task=tick.ref,
                         sent=tick.sent,ax=tick.imu_ax,yaw_rate=tick.imu_yaw,axis_gap=gap[-1],
                         min_gap_250ms=gap.min(),max_gap_250ms=gap.max(),**seen))
    return rows


def classify(frame, actions):
    """Performance first; validity checks can only downgrade the strength of attribution."""
    records=[]
    index=frame.set_index("id")
    for a in actions:
        if a["base"]!="B1":
            continue
        medium=a["medium"]
        h=index.loc[medium+"-H"]
        b=index.loc[medium+"-B1"]
        branch=index.loc[medium+"-"+a["branch"]]
        tested=a["effective"] and a.get("same_history",False) and a.get("same_feedback",False)
        credible=tested and all(r.qualified for r in (h,b,branch))
        before=any(r.confirmed_pre for r in (h,b,branch))
        crosses=any(r.cross for r in (h,b,branch))
        if not all(r.geometry_ok for r in (h,b,branch)):
            outcome="edge_limited"
        elif not tested:
            outcome="invalid_action_contrast"
        elif not h.all_exited or before:
            outcome="prior_limitation"
        elif b.all_exited:
            outcome="both_exit" if branch.all_exited else "only_navigation_exits"
        elif not branch.all_exited:
            outcome="neither_exits"
        elif branch.reentry or not branch.full_exit_tail or pd.isna(branch.post_exit_confirm_s):
            outcome="exit_without_observed_recovery"
        else:
            outcome="intervention_exits_and_recovers"
        records.append(dict(medium=medium,intervention=a["branch"],outcome=outcome,qualified=credible,
            pre_switch_failure=before,cross_switch_streak=crosses,
            priority=bool(credible and not crosses and outcome=="intervention_exits_and_recovers"),
            delta_deficit30_m=branch.deficit30_m-b.deficit30_m,delta_exit_s=branch.exit_s-b.exit_s,
            delta_recovery_s=branch.recovery_confirm_s-b.recovery_confirm_s,
            delta_rollback_mm=branch.rollback_step_mm-b.rollback_step_mm,
            delta_bad30_s=branch.bad30_s-b.bad30_s))
    return records


def summarize(root, batches):
    out=root/"analysis"
    out.mkdir(exist_ok=True)
    switch=read(root/"clock.json")["tick"]
    traces,conditions,contact_rows,visible,compare={},{},[],[],[]
    idx=[]
    bounds=[]
    for batch in batches:
        path=root/batch
        for key,digest in read(path/"seal.json").items():
            assert sha(root/key)==digest, key
        runtime=read(path/"runtime.json")
        idx.append(dict(batch=batch,cmd=read(path/"launch.json"),exit=read(path/"exit.json"),
                        raw=str(path),slots=SPEC["order"][batch],seal=sha(path/"seal.json"),
                        point_source=read(path/"contact_source.json")["status"],
                        materials=runtime["materials_min"]))
        raw=raw_data(path)
        points=points_for(path)
        frame=pd.read_csv(path/"review/conditions.csv")
        for i,r in frame.iterrows():
            name=r.id
            traces[name]=pd.read_csv(path/"review"/(name+".csv"))
            conditions[name]=r
            n=int(r.effective_steps)
            ends=np.minimum(np.arange(1,len(traces[name])+1)*100,n)-1
            traces[name]["lateral"]=raw[ends,i,1]
            if points is not None:
                starts=np.arange(len(ends))*100
                weight=(ends-starts+1)[:,None,None]
                mean_z=np.add.reduceat(points[:n,i],starts,axis=0)/weight
                for j,wheel in enumerate(WHEELS[2:],start=2):
                    for tile,label in enumerate(("approach","strip","exit")):
                        traces[name][wheel+"_"+label+"_N"]=mean_z[:,j,tile]
            conditions[name]["max_abs_y_m"]=abs(raw[:n,i,1]).max()
            if n>=60000:
                win=traces[name].iloc[:600]
                s=raw[:60000,i,:3].astype(float)@TANGENT
                conditions[name]["withheld30_m"]=.05*(win.nav-win.v).sum()
                conditions[name]["saturation30_s"]=.05*(abs(win.nav-win.raw_nav)>1e-10).sum()
                for start,label in ((6000,"start"),(switch*100,"step")):
                    segment=s[start-1:]
                    conditions[name]["rollback30_"+label+"_mm"]=1000*max(np.maximum.accumulate(segment)-segment)
            traces[name].to_csv(out/(name+".csv"),index=False,na_rep="NA")
            conditions[name]["filtered_points"]=points is not None
            for reserve in (.25,.20,.15,0.):
                y=raw[:int(r.steps)*100,i,1] if r.outcome!="edge_limited" else raw[:,i,1]
                first=first_step(np.abs(y)>=2.-reserve)
                bounds.append(dict(id=name,reserve_m=reserve,first_cross_s=None if first is None else first*DT,
                                   recorded_s=len(y)*DT,decision_cutoff=reserve==.20))
            describe_contacts(name,raw[:n,i],None if points is None else points[:n,i],switch,contact_rows)
        del raw,points
    save(out/"index.json",idx)
    def combine(file):
        dfs=[]
        for batch in batches:
            p=root/batch/"review"/(file+".csv")
            if p.stat().st_size>3:
                dfs.append(pd.read_csv(p))
        result=pd.concat(dfs,ignore_index=True) if dfs else pd.DataFrame()
        result.to_csv(out/(file+".csv"),index=False,na_rep="NA")
        return result
    pairs=combine("prefix")
    gaps=combine("gaps")
    combine("geometry")
    combine("events")
    for medium in SPEC["materials"]:
        if medium+"-W" not in conditions:
            continue
        histories={}
        for batch in batches:
            if not SPEC["order"][batch][0].startswith(medium+"-"):
                continue
            data=raw_data(root/batch)
            for i,name in enumerate(SPEC["order"][batch]):
                histories[name]=data[:int(conditions[name].effective_steps),i]
        interventions(medium,histories,traces,compare,visible)
    frame=pd.DataFrame(conditions.values()).reset_index(drop=True)
    rows=[]
    for _,row in frame.iterrows():
        linked=pairs[(pairs.left==row.id)|(pairs.right==row.id)]
        base=conditions["D-"+row.branch]
        x=conditions[row.medium+"-B1"]
        gap=gaps[gaps.id==row.id].sort_values(["duration_ms","minimum_z_n"],ascending=[False,True])
        row["prefix_pass"]=linked.passed.all()
        row["matching_dry_gate"]=base.dry_gate
        row["geometry_ok"]=bool(conditions[row.id].get("geometry_ok",True))
        row["qualified"]=bool(row.geometry_ok and row.contact_ok and row.prefix_pass and base.dry_gate)
        row["worst_begin_s"]=gap.begin_s.iloc[0] if len(gap) else None
        row["worst_seam_m"]=gap.seam_distance_m.iloc[0] if len(gap) else None
        row["worst_gap_wheel"]=gap.wheel.iloc[0] if len(gap) else None
        row["worst_load_N"]=gap.minimum_z_n.iloc[0] if len(gap) else None
        tr=traces[row.id]
        row["release_s"]=None
        row["last_reduction_s"]=None
        if row.branch in ("R","W"):
            released=tr[(tr.t>=switch*.05)&(tr.cap>=.30)]
            if len(released):
                row["release_s"]=released.t.iat[0]
            reduced=tr[tr.v<tr.nav-1e-10]
            if len(reduced):
                row["last_reduction_s"]=reduced.t.iat[-1]
        row["delay_vs_B1_s"]=row.exit_s-x.exit_s if row.branch!="H" else None
        row["deficit_vs_B1_m"]=row.deficit30_m-x.deficit30_m if row.branch!="H" else None
        rows.append(row.to_dict())
    result=pd.DataFrame(rows)
    table(rows,out/"conditions.csv")
    table(contact_rows,out/"point_audit.csv")
    table(bounds,out/"side_boundary.csv")
    table(decision_rows(traces,switch),out/"at_switch.csv")
    table(visible,out/"visible.csv")
    table(compare,out/"actions.csv")
    table(classify(result,compare),out/"comparisons.csv")
    if len(rows)==16:
        table(evidence(traces,switch),out/"early.csv")
    print(result[["id","both_rear_s","exit_s","recovery_confirm_s","post_exit_confirm_s","first_confirm_s",
                  "contact_ok","qualified","max_no_contact_s"]].to_string(index=False))
    print(pd.DataFrame(compare).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--through",choices=ORDER[1:],default="O070")
    a=p.parse_args()
    summarize(a.root,ORDER[:ORDER.index(a.through)+1])
