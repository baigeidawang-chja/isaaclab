"""Read-only endpoint evidence. No online controller imports this file."""
from collections import defaultdict
from hashlib import sha256
import numpy as np
import pandas as pd

from run_cobra_grid import path, read, ROBUST, ROOT, write
import analyze_cobra_risk as a
from cobra_flex.grid_plan import LENGTHS, SPLIT, FAMILY, Case, projection, layout
from cobra_flex.coordination import Feedback
from cobra_flex.coherent_policy import shifted
from cobra_flex.robust_actor import load, MODEL

DT=a.DT


def first(mask):
    idx=np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def at(mask):
    return a.onset(mask,1,DT)


def frames(d):
    # CsvStream writes NumPy float32 in shortest round-trip notation.
    imu=d[["imu_ax","imu_yaw"]].to_numpy(np.float32)
    rows=np.stack([a.sensors(imu[k],rx,rx["t"]) for k,rx in enumerate(d.to_dict("records"))])
    data=np.zeros((len(d)+39,23),np.float32)
    data[39:]=rows
    return np.lib.stride_tricks.sliding_window_view(data,40,axis=0).transpose(0,2,1).copy()


def history(d):
    return frames(d),shifted(a.vec(d,"sent"))


def passage(wheels,threshold,dx,ref):
    hit=a.first_step((wheels>=threshold).all(1))
    if hit is None:
        return dict(exit_s=None,reentry=None,tail=False,ref_confirm=None,step_confirm=None)
    k=(hit+99)//100
    ok=abs(dx[k:]/.05-ref[k:])<=.01+1e-12
    good=next(((k+i+20)*.05 for i,j in a.runs(ok) if j-i>=20),None)
    return dict(exit_s=hit*DT,reentry=bool((wheels[hit:]<threshold).any()),tail=len(wheels)>=hit+4000,
                ref_confirm=good,step_confirm=a.recovery(dx,max(14900,hit))[1])


def load_gate(x):
    q=a.contact(x[:,19:23])
    return q["contact_min_fraction"]>=.95 and q["max_no_contact_s"]<=.002 and q["both_axles_supported_fraction"]==1.


def table(rows,p):
    pd.DataFrame(rows).to_csv(p,index=False,na_rep="NA")


class Batch:
    def __init__(self,p):
        self.p=p
        self.cfg=read(p/"runtime.json")
        self.radius=self.cfg["source"]["wheels"]["front_left"]["radius_m"]
        self.routes=[Case(**kw) for kw in read(p/"registered.json")]
        self.init=read(p/"initial.json")
        self.settle=np.load(p/"settling.npy")
        self.extra=np.load(p/"extra_settling.npy")
        self.time=read(p/"timings.json")
        self.maps=read(p/"filters.json")["layouts"]
        self.games=read(p/"done.json")["ticks"]
        self.arrays={k:[np.load(f,mmap_mode="r") for f in sorted(p.glob(k+"_[0-9]*npy"))]
                     for k in ("raw","extra","tiles")}
        assert len(self.settle)==2000
        assert self.cfg["full_config_equal"] and not self.cfg["iq_valid"]
        for i,r in enumerate(self.routes):
            assert self.maps[i]==[list(u) for u in layout(r.road,r.bridge)]
            prefix=self.init["roots"][i]+"/ground/"
            for tile,*_,material in self.maps[i]:
                mu=dict(D=[.8,.6],O070=[.10,.070],O080=[.10,.08])[material]
                np.testing.assert_allclose(self.cfg["materials_min"][prefix+tile],[[*mu,0]],atol=1e-6)

    def get(self,i,name):
        return np.concatenate([v[:,i] for v in self.arrays[name]])[:self.games[i]*100].copy()

    def log(self,i):
        return pd.read_csv(self.p/(self.routes[i].key+".csv"),float_precision="round_trip")


def check(batch,i,d,x,policy):
    import torch
    r=batch.routes[i]
    sent=a.vec(d,"sent")
    np.testing.assert_allclose(d.t,np.arange(len(d))*.05,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(d.ref,a.demand(np.arange(len(d)),"B1",149))
    np.testing.assert_allclose(d[a.IDS]*a.RAD_S_PER_UNIT,sent,atol=1e-10,rtol=0)
    origin=batch.init["origin"][i]
    s=np.r_[origin,x[:,:3].astype(float)@a.TANGENT]
    np.testing.assert_allclose(d.pos,s[100::100],atol=1e-10,rtol=0)
    goal=np.r_[0.,np.cumsum(d.ref.to_numpy()[:-1]*.05)]
    _,nav=a.navigation(d.ref.values,goal-s[:-1:100]+origin)
    np.testing.assert_allclose(nav,d.nav,atol=1e-10,rtol=0)
    a.wheel_check(x,batch.settle[:,i],sent,batch.cfg["actuator"]["no_load_speed_rad_s"])
    recv=a.Receiver(batch.time[i])
    rows=[]
    feedback=Feedback("F4-N")
    suggestions=[]
    for k in range(len(d)):
        rows.append(recv.row)
        if r.method in FAMILY:
            imu=d.imu_ax.values[k].astype(np.float32),d.imu_yaw.values[k].astype(np.float32)
            c=feedback.propose(d.ref.values[k],nav[k],imu,recv.row)
            suggestions.append(projection(c,r.method))
            feedback.sent.append(sent[k])
        sub=x[k*100:k*100+100]
        recv.update(k,sub[:,11:15],sub[:,35:39])
    for col,v in pd.DataFrame(rows).items():
        np.testing.assert_allclose(d[col],pd.to_numeric(v),atol=1e-9,rtol=0,equal_nan=True)
    f,u=history(d)
    with torch.no_grad():
        p=policy.prob(f,u)
    err=abs(p-d.hu.values).max()
    assert err<1e-8,(err,r.key)
    v=np.repeat(d.nav.values[:,None],4,axis=1)
    m=r.method
    if m in FAMILY:
        v[1:]*=np.array(suggestions[:-1])
        np.testing.assert_allclose(suggestions,a.vec(d,"next"),atol=1e-10,rtol=0)
    elif m in ("HU","Task"):
        req=(p>.5)&(d.ref.values>0)
        assert np.array_equal(req,d.request)
        flag=np.r_[False,req[:-1]]
        assert np.array_equal(flag,d.queued)
        if m=="Task":
            flag=np.maximum.accumulate(flag)
        v[flag]=0
    elif m.startswith(("Q","R")):
        flag=np.r_[False,np.maximum.accumulate((p>.5)&(d.ref.values>0))[:-1]]
        if m.startswith("R"):
            flag[int(m[1:]):]=False
        v[flag]=np.minimum(.05,v[flag])
        if m.startswith("Q") and m[1:].isdigit():
            v[int(m[1:]):]=0
    elif m.startswith("B") and m!="B1":
        v[int(m[1:]):]=0
    elif m in ("UF","US","U4"):
        original=read(batch.p/"mean_targets.json")[r.key]
        baseline=pd.read_csv(path("main")/(original["key"]+".csv"),float_precision="round_trip")
        mean=a.vec(baseline,"ratio").mean(1)*baseline.nav.values
        np.testing.assert_array_equal(original["target"],mean)
        n=min(len(mean),len(d))
        cap=np.minimum(nav[:n],mean[:n])
        v[:n]=cap[:,None]
    elif m!="B1":
        raise ValueError(m)
    bad=int((abs(a.command(v,batch.radius)-sent)>1e-8).any(1).sum())
    return s,err,bad


def score(batch,i,policy,tables):
    r=batch.routes[i]
    key=r.key
    d=batch.log(i)
    raw,extra,z=[batch.get(i,k) for k in ("raw","extra","tiles")]
    assert len(d)*100==len(raw)==len(z)==len(extra) and all(np.isfinite(t).all() for t in [raw,extra,z])
    s,err,bad=check(batch,i,d,raw,policy)
    sent=a.vec(d,"sent")
    positive=d.ref.values>0
    zeros=positive&(sent==0).all(1)
    k=first(zeros)
    j=first(d.request.values>0)
    edge=a.geometry_limit(raw)
    common=a.first_step((raw[:edge,3:7]>=2.30).all(1))
    stop=k is not None and r.method not in FAMILY and r.method!="B1"
    horizon=min(150000,(k+600)*100 if stop else max(60000,common+4000) if common else 150000)
    n=min(horizon,edge) if edge is not None else horizon
    assert n<=len(raw)<=n+100,(key,n,len(raw))
    x,z,yaw,lat=raw[:n],z[:n],extra[:n,0],extra[:n,1:]
    s=s[:n+1]
    ds=np.diff(s[::100])
    nt=len(ds)
    ref=d.ref.values[:nt]
    t=np.arange(nt)*.05
    _,deficit,events=a.evaluate(t,t+.05,ref*.05,ds,t>=4,a.SLOPE["failure"])
    sustained=[e for e in events if e["confirmation_s"] is not None]
    tables["progress"].extend(dict(id=key,**e) for e in events)
    near=[(b,c) for b,c in a.runs((abs(ds/.05)<=.01)&(t>=4)) if c-b>=10]
    w=x[:,3:7]
    threshold=.30+LENGTHS[r.road]/1000
    local=passage(w,threshold,ds,ref)
    far=passage(w,2.30,ds,ref)
    lost=n<horizon
    split=r.road in SPLIT
    crossed=(lat*np.array([1,-1,1,-1])<=0)
    swap=bool(split and crossed.any())
    on=(z>.01)
    mask=np.array([m[-1]!="D" for m in batch.maps[i]])
    low=on[:,:,mask].any(2)
    dry=on[:,:,~mask].any(2)
    mixed=low&dry
    downstream=np.array([m[1]>=threshold-1e-10 for m in batch.maps[i]])
    high=on[:,:,downstream].any(2)&~low
    loaderr=abs(z.sum(-1)-x[:,19:23]).max()
    common_low=low.all(1)
    contact=a.contact(x[:,19:23])
    loading=load_gate(x) and loaderr<=.0001
    ok=all(g["step_confirm"] is not None and g["tail"] and not g["reentry"] for g in (far,local)) and not lost and not swap
    passed=ok and j is None and not zeros.any()
    geom=a.geometry(key,w,149,tables["geometry"])
    heading=float(abs(x[:,10]-batch.init["heading"][i]).max())
    gates=a.dry_gates(dict(logs_complete=True,all_exited=common is not None,failure_count=len(sustained),
                          heading_max_rad=heading,**contact,**geom),a.SLOPE,"V1")
    gates["moving_acceleration_after_rear_entry"]=geom["both_rear_s"] is not None and geom["both_rear_s"]<7.45
    dry_ok=a.gate_pass(gates) and passed and loading
    before=batch.settle[-1,i]
    omega=x[:,11:15]
    ramp=x[:,23:27]
    sat=abs(x[:,27:31]-x[:,31:35])>1e-7
    mismatch=batch.radius*.5*(omega+np.vstack([before[11:15],omega[:-1]]))-np.diff(np.vstack([before[3:7],w]).astype(float),axis=0)/DT
    requested=np.repeat(sent,100,axis=0)[:n]
    for l,name in enumerate(a.WHEELS):
        tables["wheels"].append(dict(id=key,wheel=name,center_entry=at(w[:,l]>=.30),center_exit=at(w[:,l]>=threshold),
             low_first=at(low[:,l]),low_last=at_last(low[:,l]),downstream_only=at(high[:,l]),low_s=low[:,l].sum()*DT,
             mixed_s=mixed[:,l].sum()*DT,wrong_side_s=crossed[:,l].sum()*DT,load_mean=x[:,19+l].mean(),
             loaded_fraction=(x[:,19+l]>.01).mean(),saturation=sat[6000:,l].mean(),
             mean_target=requested[6000:,l].mean(),mean_ramp=ramp[6000:,l].mean(),mean_actual=omega[6000:,l].mean(),
             tracking_mae=abs(omega[6000:,l]-requested[6000:,l]).mean(),
             mismatch_mae=abs(mismatch[6000:,l]).mean(),mismatch_peak=abs(mismatch[6000:,l]).max()))
    row=dict(id=key,group=r.group,road=r.road,method=r.method,batch=batch.p.name,slot=i,
        length_mm=LENGTHS[r.road],n=n,end_s=n*DT,ticks=len(d),lost=lost,swap=swap,passage=passed,exit_recovery=ok,
        exit_s=far["exit_s"],reentry=far["reentry"],recovered=far["step_confirm"],
        **{"local_"+k:v for k,v in local.items()},front=geom["first_front_s"],rear=geom["first_rear_s"],
        low_front=at(low[:,:2].any(1)),both_front=at(low[:,:2].all(1)),low_rear=at(low[:,2:].any(1)),
        both_rear=at(low[:,2:].all(1)),both_high=at(high[:,:2].all(1)),one_high=at(high[:,:2].any(1)),
        four_low_s=common_low.sum()*DT,longest_four=a.longest(common_low)*DT,
        mixed_s=mixed.any(1).sum()*DT,left_swap=at(crossed.any(1)),rear_middle_s=on[:,2:,1:-1].any((1,2)).sum()*DT,
        contact=loading,load_error=loaderr,**contact,old_dry=dry_ok if r.road=="D" else None,
        current_y=x[-1,1],peak_y=abs(x[:,1]).max(),peak_heading=heading,peak_yaw_rate=abs(yaw).max(),
        mismatch=abs(mismatch[6000:]).mean(),saturation=sat[6000:].mean(),progress=s[-1]-s[0],
        progress30=s[60000]-s[0] if n>=60000 else None,deficit30=deficit[80:600].sum() if n>=60000 else None,
        mean_speed=(s[-1]-s[6000])/(n*DT-3),first_failure=sustained[0]["confirmation_s"] if sustained else None,
        insufficient_s=sum(e["duration_s"] for e in sustained),near_s=sum(c-b for b,c in near)*.05,
        send=k,request=j,denied=d.denied.sum(),zeros=zeros.sum(),redrives=int((~zeros[k:]).sum()) if k else None,
        margin_mm=a.clearance(x).min(),start_pos=s[0],hu_err=err,mismatch_dispatch=bad,
        steering_ticks=(np.ptp(sent,axis=1)>1e-8).sum(),avg_sent=sent[positive].mean()*batch.radius,
        avg_ramp=ramp[6000:].mean()*batch.radius,avg_vcmd=(a.vec(d,"ratio")[positive]*d.nav.values[positive,None]).mean(),
        trajectory=sha256(raw.tobytes()+sent.tobytes()).hexdigest(),wire_hash=sha256(sent.tobytes()).hexdigest())
    if stop:
        b=k*100
        decel=at((np.arange(n)>=b)&(x[:,7:10].astype(float)@a.TANGENT < x[b-1,7:10].astype(float)@a.TANGENT))
        row.update(decel=decel,upstream=bool(on[b-1,2:,0].all()),post_rear_mixed=bool(on[:,2:,1:].any()))
        for label,want in [("short",max(189,k+120)*100),("long",(k+600)*100)]:
            end=min(n,want)
            stoprow=a.stopping(key,x,yaw,s,k*.05,end,tables["violations"],label)
            if not stoprow:
                continue
            if stoprow["confirm_s"] is None:
                stoprow["hold_breaks"]=None
            timing=(geom["first_front_s"] is not None and geom["first_front_s"]<=(k-1)*.05
                    and decel is not None and (j is None or j==k-1))
            safe=timing and stoprow["dmin_mm"]>0 and row["upstream"] and not on[:end,2:,1:].any()
            passed_stop=bool(end==want and not lost and safe and stoprow["strict_hold"] and zeros[k:end//100].all())
            row[label]=passed_stop
            row[label+"_C"]=passed_stop and load_gate(x[:end]) and loaderr<=.0001
            row[label+"_confirm"]=stoprow["confirm_s"]
            row[label+"_breaks"]=stoprow["hold_breaks"]
            tables["holds"].append(dict(id=key,window=label,end=end*DT,complete=end==want,
                                        timely_support=safe,success=passed_stop,**stoprow))
    return row


def at_last(mask):
    return float((np.flatnonzero(mask)[-1]+1)*DT) if mask.any() else None


def batch_scores(folder,out):
    import torch
    torch.set_num_threads(1)
    policy=load(MODEL,None,ROBUST.parent)
    batch=Batch(folder)
    tables=defaultdict(list)
    for i,r in enumerate(batch.routes):
        if r.key=="V-S09-HU" and (ROOT/"correction.json").exists():
            note=read(ROOT/"correction.json")
            if folder.name==note["batch"]:
                from run_cobra_grid import digest
                assert digest(folder/(r.key+".csv"))==note["source"]
                d=batch.log(i)
                f,u=history(d)
                z=batch.get(i,"raw")
                hit=a.first_step((z[:,3:7]>=2.30).all(1))
                cut=max(600,(hit+4099)//100)
                intended=policy.prob(f,u)
                mismatch=abs(intended-d.hu.values)
                assert cut==624 and first(mismatch>1e-8)==cut
                f[cut:]=0.
                actual=policy.prob(f,u)
                assert abs(actual-d.hu.values).max()<1e-8
                tables["rejected"].append(dict(id=r.key,slot=i,cut=cut,ticks=len(d),max_error=mismatch.max(),
                    reconstructed_max=abs(actual-d.hu.values).max(),
                    mismatch=int(((intended>.5)!=(actual>.5)).sum()),reason=note["reason"]))
                continue
            original=Batch(ROOT/note["batch"])
            j=original.routes.index(r)
            step=62400
            old=original.get(j,"raw")
            new=batch.get(i,"raw")
            p=abs(old[:step]-new[:step]).max()
            delta=abs(a.vec(original.log(j),"sent")[:624]-a.vec(batch.log(i),"sent")[:624]).max()
            warm=abs(original.settle[:,j]-batch.settle[:,i]).max()
            assert p<=1e-6 and delta<=1e-8 and warm<=1e-6
            tables["repair"].append(dict(id=r.key,prefix_max=p,command_max=delta,settle=warm,
                equal_full_raw=np.array_equal(old,new),replaces=note["batch"]))
        row=score(batch,i,policy,tables)
        tables["trials"].append(row)
        print(r.key,row["exit_s"],row["passage"],row["contact"],row.get("long"),row["margin_mm"],flush=True)
    for name,rows in tables.items():
        table(rows,out/(name+".csv"))
    return tables["trials"]
