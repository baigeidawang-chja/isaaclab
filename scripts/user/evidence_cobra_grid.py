"""Cross-method comparisons on pre-intervention physical endpoints, never policy input."""
from collections import defaultdict
from functools import lru_cache
import numpy as np
import pandas as pd

from run_cobra_grid import ROOT, read, path
from analyze_cobra_grid import result
from score_cobra_grid import a, Batch, DT, table, first, at
from cobra_flex.grid_plan import FULL, SPLIT, FAMILY, LENGTHS

@lru_cache(maxsize=4)
def batch(name):
    return Batch(ROOT/name)


@lru_cache(maxsize=24)
def _read(name,slot,stem):
    b=batch(name)
    return b.log(slot) if stem is None else b.get(slot,stem)


def get(row,stem=None):
    return _read(row.batch,row.slot,stem)


def diff(x,y,atol=0):
    different=abs(x-y)>atol
    return first(different if x.ndim==1 else different.any(1))


def delta(x,y):
    return float(np.max(abs(x-y),initial=0))


def compare(r,s):
    a1,b1=batch(r.batch),batch(s.batch)
    d,e=get(r),get(s)
    n=min(len(d),len(e))
    d,e=d.iloc[:n],e.iloc[:n]
    x,y=get(r,"raw")[:n*100],get(s,"raw")[:n*100]
    send=diff(a.vec(d,"sent"),a.vec(e,"sent"),1e-8)
    limit=n*100 if send is None else send*100
    de,df=a1.settle[:,r.slot],b1.settle[:,s.slot]
    settling=delta(de,df)
    pair=r.road==s.road
    if not pair:
        i=first((np.maximum(x[:,3:5],y[:,3:5])>=.24).any(1))
        if i is not None:
            limit=min(limit,i)
    f=diff(x,y)
    effective=f*.0005+.0005 if f is not None else None
    def layer(cols):
        z=diff(x[:,cols],y[:,cols])
        return (z+1)*DT if z is not None else None
    upto=min(n,limit//100+1)
    flags=["fresh","feedback_valid","sample_time_s","receive_time_s"]
    exact=all(np.array_equal(a.vec(d,c)[:upto],a.vec(e,c)[:upto],equal_nan=True) for c in flags)
    cols=["imu_ax","imu_yaw","ref","nav","error",*[w+"_"+k for w in a.WHEELS for k in ("age_s","encoder_rad_s")]]
    feedback=delta(d[cols].fillna(-999).values[:upto],e[cols].fillna(-999).values[:upto])
    raw=delta(x[:limit],y[:limit])
    return dict(id=r.id,base=s.id,same_road=pair,first_send=send,through_s=limit*DT,first_exact=effective,
                settle=settling,raw_max=raw,sensor_max=feedback,flags=exact,first_ramp=layer(slice(23,27)),
                first_torque=layer(slice(35,39)),first_wheel=layer(slice(11,15)),first_body=layer(slice(7,10)),
                first_load=layer(slice(19,23)),first_integral=layer(slice(39,43)),
                prefix_ok=bool(settling<=1e-6 and raw<=1e-6 and feedback<=1e-7 and exact))


def evidence(r,long):
    d,e=get(r),get(long)
    n=min(len(d),len(e))
    d,e=d.iloc[:n],e.iloc[:n]
    b=batch(r.batch)
    x,y=get(r,"raw")[:n*100],get(long,"raw")[:n*100]
    z=get(r,"tiles")[:n*100]
    name=r.id
    end=.30+LENGTHS[r.road]*.001
    arr=b.maps[r.slot]
    low=z[:,:,[m[-1]!="D" for m in arr]].sum(2)>.01
    after=z[:,:,[m[1]>=end-1.e-9 for m in arr]].sum(2)>.01
    clear=after&~low
    i=first(clear[:,:2].any(1))
    phys=at((z[:,:2,[m[1]>=end-1.e-9 for m in arr]]>.01).any((1,2)))
    table_rows=[]
    allhits=np.zeros(n,bool)
    first_imu=None
    for w_id,w in enumerate([*a.WHEELS,"IMU"]):
        if w=="IMU":
            available=d.t.values
            source=available
            diffval=abs(d[["imu_ax","imu_yaw"]].values-e[["imu_ax","imu_yaw"]].values)
            different=(diffval>1e-7).any(1)
            recovered=at(clear[:,:2].any(1))
            fresh=np.ones(n,bool)
        else:
            source=d[w+"_sample_time_s"].values
            available=d[w+"_receive_time_s"].values
            fresh=(d[w+"_feedback_valid"].values>0)&(d[w+"_fresh"].values>0)
            different=abs(d[w+"_encoder_rad_s"].values-e[w+"_encoder_rad_s"].values)>a.RAD_S_PER_UNIT-1e-8
            recovered=at(clear[:,w_id])
        good=fresh&(source>=(np.inf if recovered is None else recovered)-1e-10)
        assert not (available[good]>d.t.values[good]+1e-9).any()
        k=first(good)
        hit=first(good&different)
        if w=="IMU":
            first_imu=hit
        if w_id<2 or w=="IMU":
            allhits|=good&different
        table_rows.append(dict(id=name,signal=w,recovered=recovered,sample=source[k] if k is not None else None,
             receive=available[k] if k is not None else None,decision=k,first_diff_tick=hit,
             diff_sample=source[hit] if hit is not None else None,diff_receive=available[hit] if hit is not None else None,
             first_change_send=None if hit is None else hit+1))
    tick=first(allhits)
    sustained=first(allhits[1:]&allhits[:-1])
    p=compare(r,long)
    # Conservative upstream audit point: farther away than a wheel radius
    # plus the slab offset. Not a model of the contact patch.
    safe=first((np.maximum(x[:,3:5],y[:,3:5])>=end-.06).any(1))
    end_i=n*100 if safe is None else safe
    raw_t=diff(x,y)
    until=round(phys/DT)-1 if phys is not None else 0
    supported=delta(x[:end_i],y[:end_i])
    before_support=diff(x[:until,3:5],y[:until,3:5])
    return dict(id=name,base=long.id,first_center_exit=at((x[:,3:5]>=end).any(1)),first_loaded_beyond=phys,
            upstream_audit_to=end_i*DT,upstream_max=supported,
            first_delta_nearest_center_mm=None if raw_t is None else 1000*(end-x[raw_t,3:5].max()),
            center_difference_before_load=before_support is not None,
            before_load_omega=delta(x[:until,11:15],y[:until,11:15]) if phys is not None else None,
            before_load_force=delta(x[:until,19:23],y[:until,19:23]) if phys is not None else None,
            before_load_body=delta(x[:until,7:10],y[:until,7:10]) if phys is not None else None,
            first_exclusive=at(clear[:,:2].any(1)),both_exclusive=at(clear[:,:2].all(1)),first_imu_tick=first_imu,
            first_change_send=None if tick is None else tick+1,two_tick_send=None if sustained is None else sustained+2,
            long_rear=long.low_rear,preload_max=None if phys is None else delta(x[:round(phys/DT)-1],y[:round(phys/DT)-1]),
            **{k:v for k,v in p.items() if k not in ("id","base")}),table_rows


def budget_rows(r,df):
    k=r["first_change_send"]
    rows=[]
    for field in ("positive_margin","confirmed","short","long","short_C","long_C","both_C","strict_pair"):
        valid=df.loc[df[field].eq(True)&df.prefix_ok.eq(True)].send.dropna().astype(int).sort_values().tolist()
        left=[] if k is None else [v for v in valid if v>=k]
        rows.append(dict(id=r["id"],level=field,measured=",".join(map(str,valid)) or "none",
            earliest=k,next_feasible=min(left,default=None),latest=max(valid,default=None),
            signed_ms=None if k is None or not valid else 50*(max(valid)-k),available=len(left) if k is not None else None,
            latest_mm=None if not valid else float(df[df.send==max(valid)].margin_mm.iloc[0]),
            nearest_mm=None if not left else float(df[df.send==min(left)].margin_mm.iloc[0])))
    return rows


def bundle(stages):
    allrows=[]
    for s in stages:
        p=result("score_"+s)
        d=pd.read_csv(p/"trials.csv",float_precision="round_trip")
        allrows.append(d)
    df=pd.concat(allrows,ignore_index=True)
    assert not df.id.duplicated().any()
    return df


def summarize(out):
    stages=sorted(p.stem[len("latest_score_"):] for p in ROOT.glob("latest_score_*.json"))
    df=bundle(stages)
    tables=defaultdict(list)
    byid={r.id:r for r in df.itertuples()}
    for r in byid.values():
        tag=r.id.split("-")[0]
        akey=tag+"-"+r.road+"-"
        m="Q" if r.method.startswith(("Q","R")) and r.method!="Q" else "B1"
        b=byid.get(akey+m,byid[akey+"B1"])
        comparison=compare(r,b)
        tables["prefix"].append(comparison)
        if tag=="old":
            tables["bridge"].append(dict(compare(r,byid["A-"+r.road+"-"+r.method])))
        dry=byid.get(tag+"-D-"+r.method,byid.get(tag+"-D-B1"))
        if dry is None and tag=="H7":
            dry=byid.get("A-D-"+r.method,byid["A-D-B1"])
        if dry is None and tag=="HD":
            dry=byid.get("H-D-"+r.method,byid["H-D-B1"])
        line=dict(id=r.id,base=b.id,prefix_ok=comparison["prefix_ok"],strict_pair=False)
        if dry is not None:
            cmp=compare(r,dry)
            tables["dry_prefix"].append(cmp)
            match=dry.method==r.method and tag!="HD" or (dry.group==tag and dry.method==r.method)
            dc=byid[dry.id.rsplit("-",1)[0]+"-B1"]
            ordered=r.front<r.rear and (r.road=="D" or (pd.notna(r.low_front) and pd.notna(r.low_rear)))
            if r.road in ("S05","S07","S09"):
                ordered=ordered and r.both_front<r.both_rear and r.both_front<r.both_high
            line.update(dry_id=dry.id,dry_matched=match,dry_gate=dry.old_dry,ordered=ordered,
                        strict_pair=bool(match and r.contact and cmp["prefix_ok"] and b.contact and dry.old_dry and dc.old_dry
                              and comparison["prefix_ok"] and not r.mismatch_dispatch and not b.mismatch_dispatch
                              and (ordered if r.passage else True)))
        tables["qualifications"].append(line)
    df=df.merge(pd.DataFrame(tables["qualifications"]),on="id")
    df["positive_margin"]=df.margin_mm>0
    df["confirmed"]=df.positive_margin&df.long_confirm.notna()
    df["both_C"]=df.short_C.eq(True)&df.long_C.eq(True)
    df["strict_pair"]=df.strict_pair&df.mismatch_dispatch.eq(0)
    for tag in ["A","V","H"]:
        for m in ["B1","Q"]:
            long=byid.get(tag+"-L-"+m)
            if long is None:
                continue
            for road in ["S05","S09"]+(["S07"] if tag=="A" else []):
                r=byid.get(("H7" if road=="S07" else tag)+"-"+road+"-"+m)
                if r is None:
                    continue
                row,received=evidence(r,long)
                tables["information"].append(row)
                tables["samples"].extend(received)
                if tag=="A":
                    grid=df[(df.group=="A")&(df.road=="L")&df.method.str.fullmatch(("B" if m=="B1" else "Q")+r"\d{3}")].copy()
                    grid["strict_pair"]&=grid.both_C
                    tables["budget"].extend(budget_rows(row,grid))
    df["unique_physics"]=~df.trajectory.duplicated()
    table(df,out/"all.csv")
    from audit_cobra_grid import audit_streams,mirror
    audit_streams(df,out)
    mirror(df,out)
    for name,rows in tables.items():
        table(rows,out/(name+".csv"))
    return dict(n=len(df),unique=int(df.unique_physics.sum()),mismatch=int(df.mismatch_dispatch.sum()),
                stages=stages,failed_prefix=df[~df.prefix_ok].id.tolist())
