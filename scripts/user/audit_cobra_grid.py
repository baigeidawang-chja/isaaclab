"""Deployment, causal pairing and force attribution audits. Independent of policy dispatch."""
import numpy as np
import pandas as pd
from evidence_cobra_grid import batch,get,compare,delta
from score_cobra_grid import table, first, at, a, DT
from run_cobra_grid import read
from cobra_flex.grid_plan import SPLIT, FAMILY


def audit_streams(frame,out):
    streams=[]
    events=[]
    loadrows=[]
    reports=[]
    for source,rows in frame.groupby("batch"):
        b=batch(source)
        info=read(b.p/"filters.json")
        auth=read(b.p/"acks.json")
        messages=read(b.p/"reports.json")
        polls=pd.read_csv(b.p/"polls.csv",float_precision="round_trip")
        assert len(set(info["paths"]))==4*len(b.routes)
        assert len(set(info["ids"]))==4*len(b.routes)
        for r in rows.itertuples():
            i=r.slot
            for j in range(4):
                sensors=info["paths"][4*i+j]
                assert sensors.startswith(b.init["roots"][i]+"/Cobra/")
                assert info["filters"][4*i+j]==[b.init["roots"][i]+"/ground/"+v[0] for v in b.maps[i]]
            d=get(r)
            x=get(r,"raw")
            z=get(r,"tiles")
            obs=polls[polls.slot==i]
            t=b.time[i]
            assert t["wire_order"]==[a.WHEELS[k] for k in [0,1,3,2]]
            assert not obs.iq_valid.any() and not a.vec(d,"iq_valid").any()
            assert np.array_equal(obs.sequence,np.arange(len(obs)))
            order=np.array(t["wire_order"])[np.arange(len(obs))%4]
            np.testing.assert_array_equal(obs.wheel,order)
            expected=(1+np.arange(len(obs)))*t["slot_s"]+t.get("phase_offset_s",0)
            np.testing.assert_allclose(obs.scheduled_poll_s,expected,atol=1e-9,rtol=0)
            np.testing.assert_allclose(obs.receive_time_s,expected+t["receive_latency_s"],atol=1e-9,rtol=0)
            assert (obs.sample_time_s<=obs.receive_time_s+1e-9).all()
            np.testing.assert_array_equal(obs.decision_tick,np.ceil(obs.receive_time_s.values*20-1e-9))
            flags=a.vec(d,"feedback_valid").astype(bool)
            sample=a.vec(d,"sample_time_s")
            rx=a.vec(d,"receive_time_s")
            assert np.all((sample[flags]<=rx[flags])&(rx[flags]<=np.broadcast_to(d.t.values[:,None],rx.shape)[flags]+1e-9))
            assert len(z)==r.ticks*100
            assert not (a.vec(d,"sent")<0).any()
            assert np.isfinite(b.settle[:,i]).all()
            for j,w in enumerate(a.WHEELS):
                for k,g in enumerate(b.maps[i]):
                    v=z[:r.n,j,k]
                    on=v>.01
                    loadrows.append(dict(id=r.id,wheel=w,tile=g[0],material=g[-1],first=at(on),last=at_last(on),
                            duration_s=on.sum()*DT,impulse_Ns=v.astype(float).sum()*DT,peak_N=v.max(),
                            share=v.astype(float).sum()/x[:r.n,j+19].astype(float).sum()))
            nz=(a.vec(d,"sent")!=0).any(1)
            if r.method=="Task" and len(auth.get(r.id,[])):
                tick=round(20*auth[r.id][0]["revoked_s"])
                assert tick==r.send and not nz[tick:].any()
            for event in messages[r.id]:
                ack=next((q for q in auth.get(r.id,[]) if q["sequence"]==event["sequence"]),{})
                reports.append(dict(id=r.id,task=r.id+"/forward",event=event["sequence"],at_s=event["monotonic_s"],
                                    accepted=ack.get("accepted_s"),revoked_at=ack.get("revoked_s"),
                                    kind="local-risk",quality=str(event["valid"]),message=event["message"],
                                    replan=event["replan_requested"],revoked=bool(auth.get(r.id)),
                                    width="unknown",length="unknown",new_route=False))
            streams.append(dict(id=r.id,ticks=len(d),steps=len(x),eval_steps=r.n,slot=i,delivered=len(obs),
                                polls=len(obs),unreceived_by_last_decision=(obs.decision_tick>=r.ticks).sum(),
                                material_count=len(b.maps[i]),matching_filters=True,iq_valid=False,
                                settle_error=delta(np.load(b.p/"tiles_settling.npy",mmap_mode="r")[:,i].sum(2),b.settle[:,i,19:23]),
                                peak_sum_error_N=r.load_error,proposal_max_error=r.hu_err,dispatch_mismatch=r.mismatch_dispatch,
                                overflow_warning="overflow" in (b.p/"console.txt").read_text(errors="replace").lower()))
            if pd.notna(r.send):
                k=int(r.send)
                q=x[k*100:]
                b0=x[k*100-1]
                sat=(abs(q[:,27:31]-q[:,31:35])>1e-7).any(1)
                onset=lambda test: None if not test.any() else k*.05+at(test)
                events.append(dict(id=r.id,send=k/20,request=None if pd.isna(r.request) else r.request/20,
                                   first_ramp=onset((q[:,23:27]<b0[23:27]).any(1)),
                                   torque=onset((q[:,35:39]<b0[35:39]).any(1)),
                                   wheel=onset((q[:,11:15]<b0[11:15]).any(1)),
                                   decel=r.decel,post_sat_s=hot(sat),confirm=r.long_confirm,margin_mm=r.margin_mm,
                                   load_ok=r.contact,short=r.short,long=r.long,long_C=r.long_C))
    for name,rows in [("streams",streams),("force_map",loadrows),("stopping",events),("risk_events",reports)]:
        table(rows,out/(name+".csv"))


def hot(m):
    return int(m.sum())*DT


def at_last(m):
    return None if not m.any() else (np.flatnonzero(m)[-1]+1)*DT


def mirror(df,out):
    pairs=[]
    budget=[]
    lookup={r.id:r for r in df.itertuples()}
    for x in df[df.method.isin(["UF","US","U4"])].itertuples():
        y=lookup[x.id[:-2]+"A"+x.method[-1]]
        d,e=get(x),get(y)
        n=min(len(d),len(e))
        radius=batch(y.batch).radius
        pre=a.vec(e,"ratio").mean(1)[:n]*e.nav.values[:n]
        cap=a.vec(d,"ratio").mean(1)[:n]*d.nav.values[:n]
        np.testing.assert_allclose(cap,np.minimum(pre,d.nav.values[:n]),atol=1e-12,rtol=0)
        dd=(a.vec(d,"sent").mean(1)[:n]-a.vec(e,"sent").mean(1)[:n])*radius
        q=get(x,"raw")[:n*100,23:27]-get(y,"raw")[:n*100,23:27]
        budget.append(dict(**compare(x,y),ticks=n,own_cap_limited=int((pre-cap>1e-12).sum()),
                      cmd_mae_mm_s=abs(cap-pre).mean()*1000,wire_mae_mm_s=abs(dd).mean()*1000,
                      ramp_mae_mm_s=abs(q.mean(1)).mean()*radius*1000,own_C=x.contact,other_C=y.contact,
                      strict=x.strict_pair and y.strict_pair,uniform_pass=x.passage,source_pass=y.passage,
                      source_y_mm=y.peak_y*1000,uniform_y_mm=x.peak_y*1000,
                      source_angle_mrad=y.peak_heading*1000,uniform_angle_mrad=x.peak_heading*1000,
                      source_progress_m=y.progress30,uniform_progress_m=x.progress30))
    if budget:
        table(budget,out/"matched_uniform.csv")
    for g in ["A","V","H","HD"]:
        for base,method in [("B1","A1"),("A1","AF"),("A1","AS"),("AF","A4"),("AS","A4"),("B1","HU")]:
            for road in SPLIT:
                key=g+"-"+road+"-"
                if key+base not in lookup or key+method not in lookup:
                    continue
                x,y=lookup[key+method],lookup[key+base]
                pred=compare(x,y)
                d,e=get(x),get(y)
                count=min(len(d),len(e))
                u,v=a.vec(d,"sent")[:count],a.vec(e,"sent")[:count]
                same=abs(u-v).max(1)<1e-8
                good=x.strict_pair and y.strict_pair and pred["prefix_ok"]
                q={**pred,"group":g,"road":road,"against":base,"method":method,
                   "n_changed":int((~same).sum()),"different_mean":int((abs(u.mean(1)-v.mean(1))>1e-8).sum()),
                   "delta_sent_m_s":x.avg_sent-y.avg_sent,"delta_ramp_m_s":x.avg_ramp-y.avg_ramp,
                   "delta_y_mm":1000*(x.peak_y-y.peak_y),"delta_yaw_mrad":1000*(x.peak_heading-y.peak_heading),
                   "delta_exit_ms":1000*(x.exit_s-y.exit_s),"delta_deficit_mm":1000*(x.deficit30-y.deficit30),
                   "delta_progress_mm":1000*(x.progress30-y.progress30),
                   "status":("both" if x.passage and y.passage else "method" if x.passage else "base" if y.passage else "neither"),
                   "qualified":good}
                for field in ["peak_y","peak_heading"]:
                    dk=g+"-D-"
                    if dk+method in lookup and dk+base in lookup:
                        tol=abs(getattr(lookup[dk+method],field)-getattr(lookup[dk+base],field))+1e-6
                        q["dry_"+field]=tol
                        q["better_"+field]=getattr(y,field)-getattr(x,field)>tol
                pairs.append(q)
    table(pairs,out/"paired.csv")
    if pairs:
        f=pd.DataFrame(pairs)
        f["strict"]=np.where(f.qualified,f.status,"unqualified")
        f.groupby(["group","against","method","strict"]).size().rename("n").to_csv(out/"paired_counts.csv")
