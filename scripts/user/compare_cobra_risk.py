"""Offline information and counterfactual checks. Geometry never resets recognition."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_cobra_risk import (DT, TANGENT, WHEELS, SPEC, onset, runs, read, save, table,
                                reconstruct, vec, IDS)


def differences(a,b):
    # Compare actual logged SI values, authoritative wire units and normalized actor inputs separately.
    n=min(len(a),len(b))
    a,b=a.iloc[:n],b.iloc[:n]
    x,y=reconstruct(a),reconstruct(b)
    wheel=abs(vec(a,"encoder_rad_s")-vec(b,"encoder_rad_s"))
    good=(vec(a,"feedback_valid")*vec(b,"feedback_valid")).astype(bool)
    wheel=np.where(good,wheel,0.)
    wx=abs(x[:,2::5]-y[:,2::5])
    imu=abs(a[["imu_ax","imu_yaw"]].values-b[["imu_ax","imu_yaw"]].values)
    mask=(x[:,5:-1:5]!=y[:,5:-1:5])|(x[:,6:-1:5]!=y[:,6:-1:5])
    age=abs(x[:,3:-1:5]-y[:,3:-1:5])*.2
    rx=abs(x[:,4:-1:5]-y[:,4:-1:5])*.2
    info=(wheel.max(1)>1.e-8)|(imu>SPEC["imu_tolerance"]).any(1)
    quality=mask.any(1)|(age.max(1)>1.e-9)|(rx.max(1)>1.e-9)
    return pd.DataFrame(dict(t=a.t,raw_encoder_rad_s=wheel.max(1),raw_ax=imu[:,0],raw_yaw=imu[:,1],
                        mask_difference=mask.any(1),age_delta=age.max(1),rx_delta=rx.max(1),
                        exact_input_equal=(x==y).all(1),normalized_delta=abs(x-y).max(1),
                        encoder_difference=wx.max(1)>0,imu_difference=(imu>SPEC["imu_tolerance"]).any(1),
                        information=info,quality=quality))


def visibility(root):
    out=root/"analysis"
    base=lambda m:pd.read_csv(root/"baseline"/(m+"-B1.csv"))
    measures,spans,features=[],[],[]
    for m in ("D","O080","O070","O075"):
        a=base(m)
        for phase,start,end in (("wait",0,3),("start",3,4),("approach",4,5.75),("pre_step",5.75,7.45),
                               ("step",7.45,9.45),("late",9.45,75)):
            block=a[(a.t>=start)&(a.t<end)]
            features.append(dict(material=m,period=phase,start=start,end=min(end,a.t.max()+.05),
                 axis_peak=block.score.max(),axis_mean=block.score.mean(),R1=int(block.r1.sum()),RH=int(block.rh.sum()),
                 peak_abs_ax=abs(block.imu_ax).max(),peak_abs_yaw=abs(block.imu_yaw).max()))
    for medium in ["O080","D"]:
        df=differences(base("O070"),base(medium))
        table(df,out/("difference_"+medium+".csv"))
        for field in ["information","quality","encoder_difference","imu_difference"]:
            for lo,hi in runs(df[field].values):
                spans.append(dict(other=medium,source=field,first_s=lo*.05,last_s=(hi-1)*.05,
                                  frames=hi-lo,span_s=(hi-lo-1)*.05))
        for k in range(116,145):
            for length in (1,40):
                f=df.iloc[k-length:k]
                measures.append(dict(other=medium,send_s=k*.05,decision_s=(k-1)*.05,length=length,
                                     equal=f.exact_input_equal.all(),signal=f.information.any(),quality=f.quality.any(),
                                     mask=f.mask_difference.any(),max_age_s=f.age_delta.max(),max_rx_s=f.rx_delta.max(),
                                     max_normalized=f.normalized_delta.max(),omega=f.raw_encoder_rad_s.max(),
                                     ax=f.raw_ax.max(),yaw=f.raw_yaw.max()))
    table(measures,out/"visibility.csv")
    table(spans,out/"difference_spans.csv")
    table(features,out/"sensor_phases.csv")


def trace(root,row):
    name=row.id
    return (pd.read_csv(root/row.stage/(name+".csv")),
            np.load(root/"analysis"/row.stage/(name+".npy"),mmap_mode="r"),
            np.load(root/row.stage/"settling.npy",mmap_mode="r")[:,row.slot])


def paired(root,ref,row):
    a,x,settle=trace(root,ref)
    b,y,other=trace(root,row)
    k=min(len(a),len(b))
    first=onset((a[IDS].values[:k]!=b[IDS].values[:k]).any(1))
    end=round(first*20) if first is not None else k
    h=min(len(x),len(y))
    steps=min(h,end*100)
    ticks=min(k,end+1)
    raw=float(abs(x[:steps]-y[:steps]).max())
    initial=float(abs(settle-other).max())
    inp=["nav","error","goal","raw_nav","ref","imu_ax","imu_yaw"]+[c for c in a if
           c.endswith(("_feedback_valid","_encoder_rad_s","_sample_time_s","_receive_time_s","_age_s","_fresh"))]
    np.testing.assert_allclose(a[inp].values[:ticks],b[inp].values[:ticks],atol=1.e-7,rtol=0,equal_nan=True)
    assert max(raw,initial)<=1.e-6,(ref.id,row.id,raw,initial)
    def physical(j,size):
        return onset((abs(x[:h,j:j+size]-y[:h,j:j+size])>1.e-7).any(1),1,DT)
    ramp,torque=physical(23,4),physical(35,4)
    effect=max(ramp,torque) if ramp is not None and torque is not None else None
    body=onset((x[:h,7:10].astype(float)-y[:h,7:10].astype(float))@TANGENT>1.e-7,1,DT)
    return dict(control=ref.id,id=row.id,prefix_ticks=end,prefix_steps=steps,raw_error=raw,settle_error=initial,
                first_packet_s=first,ramp_s=ramp,torque_s=torque,effect_s=effect,omega_s=physical(11,4),
                response_s=physical(7,3),slower_than_reference_s=body)


def before(t,deadline):
    return pd.notna(t) and (pd.isna(deadline) or t<deadline)


def protect(row,pair,ref,log):
    request=row.first_request_s
    scheduled=row.method.startswith("G")
    first=row.first_center_s
    rear=row.rear_center_s
    start=row.send_s if scheduled else request
    effect=pair["effect_s"]
    after=bool(pd.notna(first) and pd.notna(start) and first<=start)
    timely=after and before(start,rear) and before(effect,rear)
    applied=log.applied.to_numpy(bool)
    sent=row.send_s
    gaps=np.flatnonzero(~applied & (log.t.values>sent+1.e-9))
    released=float(gaps[0])*.05 if len(gaps) else None
    def resumed(t):
        if pd.isna(t):
            return None
        return onset((log.t.values>=t-1.e-10)&(log.velocity.values>0))
    physical=bool(pd.notna(sent) and row.strict_hold==True and row.dmin_mm>0 and not row.route_lost)
    successful=bool(timely and physical and not len(gaps) and row.first_report_s==request and not scheduled)
    result=dict(id=row.id,control=ref.id,paired_front_s=ref.first_center_s,paired_rear_s=ref.rear_center_s,
                timely=timely,physical_stop=physical,protection=successful,early=bool(pd.notna(start) and not after),
                release_s=released,resume_after_tolerance_s=resumed(row.first_tolerance_s),
                resume_after_confirm_s=resumed(row.confirm_s),reported=pd.notna(row.first_report_s),
                delta_exit_s=row.exit_s-ref.exit_s,delta_deficit30_m=row.deficit30_m-ref.deficit30_m,
                delta_sustained_s=row.sustained_s-ref.sustained_s,added_near=bool(row.near_stop and not ref.near_stop))
    for key,t in dict(decision=request,send=sent,effect=effect,confirm=row.confirm_s).items():
        result[key+"_lead_s"]=float(ref.rear_center_s-t) if pd.notna(t) and pd.notna(ref.rear_center_s) else None
    return result


def compare(root,stages):
    out=root/"analysis"
    df=pd.concat([pd.read_csv(out/s/"cases.csv") for s in stages],ignore_index=True)
    assert df.id.is_unique
    for key in ["strict_hold","dmin_mm","confirm_s","first_tolerance_s","hold_status","unbroken_s","hold_exit_s"]:
        if key not in df:
            df[key]=np.nan
    ind=df.set_index("id",drop=False)
    pairs,assess,extras=[],[],[]
    for row in df.itertuples():
        base=ind.loc[row.medium+("-B0" if row.method in ("H0","B0") else "-B1")]
        p=paired(root,base,row)
        pairs.append(p)
        log=pd.read_csv(root/row.stage/(row.id+".csv"))
        assess.append(protect(row,p,base,log))
        if row.method=="H-Z":
            h=ind.loc[row.medium+"-H"]
            direct=paired(root,h,row)
            assert (pd.isna(h.first_request_s) and pd.isna(row.first_request_s)) or h.first_request_s==row.first_request_s
            extras.append(direct)
        if row.medium=="O070" and row.method in ("R1","RH","H","H-Z","S") and pd.notna(row.send_s):
            ident="O070-G"+str(round(row.send_s*20))
            if ident in ind.index:
                extras.append(paired(root,ind.loc[ident],row))
                assess[-1]["matched_grid"]=ident
    table(pairs,out/"prefixes.csv")
    if extras:
        table(extras,out/"direct.csv")
    f=df.merge(pd.DataFrame(pairs),on="id").merge(pd.DataFrame(assess),on=["id","control"])
    via=f.set_index("id")
    f["qualified"]=[bool(r.contact_ok and not r.route_lost and (r.method.startswith("G")
                       or via.loc["D-"+r.method].dry_ok==True)) for r in f.itertuples()]
    via=f.set_index("id")
    f["pair_ok"]=[bool(r.qualified and via.loc[r.control].qualified) for r in f.itertuples()]
    f["false_request"]=(f.medium.isin(["D","O080"]))&(f.requests>0)
    table(f,out/"conditions.csv")
    table(f[~f.method.str.startswith("G")],out/"methods.csv")
    g=f[f.method.str.startswith("G")]
    table(g,out/"brakes.csv")
    if len(g):
        v=pd.read_csv(out/"visibility.csv")
        v["matched_tick"]=np.rint(v.send_s*20).astype(int)
        g=g.assign(matched_tick=np.rint(g.send_s*20).astype(int))
        table(v.merge(g[["matched_tick","physical_stop","strict_hold","dmin_mm","contact_ok"]],on="matched_tick"),
              out/"distinguishability.csv")
    for name in ["windows","support","samples","breaks","geometry","gaps","progress","near"]:
        paths=[out/s/(name+".csv") for s in stages]
        parts=[pd.read_csv(p) for p in paths if p.exists()]
        if parts:
            table(pd.concat(parts,ignore_index=True),out/(name+".csv"))
    print(f.groupby("medium")[["all_exited","contact_ok","pair_ok","physical_stop","protection"]].sum())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("stages",nargs="*")
    args=cli.parse_args()
    visibility(args.root)
    if args.stages:
        compare(args.root,args.stages)
