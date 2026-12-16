"""Full-rate contact, causal replay and original-demand scores for Cobra 4B-D."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from analyze_cobra_motion_demand import progress, dry_gates, gate_pass, evaluation_end, reference, MODULE, frame
sys.path.insert(0,str(MODULE.parent))
from cobra_flex.patrol import CASES, CFG, DT, WHEELS, command, navigation, Receiver, Comparator

TANGENT = frame(8)[:,0]
SLOPE = json.loads((MODULE/"slope_strip.json").read_text())


def read(p):
    return json.loads(p.read_text())


def save(p, obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.item()))


def spans(mask):
    edges = np.diff(np.r_[False,mask,False].astype(int))
    return np.flatnonzero(edges==1),np.flatnonzero(edges==-1)


def longest(mask):
    a,b = spans(mask)
    return int(max(b-a,default=0))


def contact(load):
    on = load > .01
    result = dict(contact_min_fraction=float(on.mean(0).min()),
        max_no_contact_s=max(longest(~x) for x in on.T)*DT,
        both_axles_supported_fraction=float((on[:,:2].any(1)&on[:,2:].any(1)).mean()))
    for w,x in zip(WHEELS,on.T):
        result[w+"_load_fraction"] = x.mean()
        result[w+"_gap_ms"] = longest(~x)*DT*1000
    return result


def batch(directory):
    pos = 0
    for path in sorted(directory.glob("raw_*.npy")):
        a = np.load(path,mmap_mode="r")
        assert a.shape == (100*(int(path.stem[4:])-pos),len(CASES),43)
        pos += len(a)//100
        yield a


def causal_check(log, driver, raw, case, timing):
    np.testing.assert_allclose(driver.t,log.t)
    rx = Receiver(timing)
    method = Comparator()
    for i,row in enumerate(driver.itertuples()):
        for w in WHEELS:
            for key in ("feedback_valid","fresh","sample_time_s","receive_time_s","age_s","encoder_rad_s","iq_valid"):
                field = w+"_"+key
                v, orig = getattr(row,field),rx.row[field]
                assert (np.isnan(v) if orig=="" else abs(v-orig)<1e-10), (i,field,v,orig)
        expected = 1 if case=="B0" else method.action(case,log.ref.iat[i],rx.row)
        assert abs(log.action.iat[i]-expected)<1e-9
        sub = raw[i*100:i*100+100]
        rx.update(i,sub[:,11:15],sub[:,35:39])


def historical(root, name, raw, driver, out):
    history = root.parents[1]/"cobra_flex_motion_demand/20261215_3C1_r1"
    source = Path(next(x["path"] for x in read(history/"run_index.json") if x["id"]==name))
    cols = ["com_world_x_m","com_world_y_m","com_world_z_m"]
    body = pd.read_csv(source/"physics_truth.csv",usecols=cols+["post_time_s","slope_v_m_s"])
    wheels = pd.read_csv(source/"physics_steps.csv",usecols=["wheel","post_speed_rad_s","submitted_torque_nm","contact_fz_n"])
    upper = pd.read_csv(source/"deployment_observations.csv")
    assert list(wheels.wheel[:4])==list(WHEELS)
    n = min(len(body),len(raw))
    assert n>=60000
    np.testing.assert_allclose(body.post_time_s[:n],np.arange(1,n+1)*DT)
    orig = body[cols].to_numpy()[:n] @ TANGENT
    new = raw[:n,:3].astype(float) @ TANGENT
    u = min(len(driver)-1,len(upper))
    enc = [w+"_encoder_rad_s" for w in WHEELS]
    diff = dict(position_m=orig-new,speed_m_s=body.slope_v_m_s.to_numpy()[:n]-raw[:n,7:10].astype(float)@TANGENT,
        wheel_rad_s=wheels.post_speed_rad_s.to_numpy()[:n*4].reshape(n,4)-raw[:n,11:15],
        torque_nm=wheels.submitted_torque_nm.to_numpy()[:n*4].reshape(n,4)-raw[:n,35:39],
        load_n=wheels.contact_fz_n.to_numpy()[:n*4].reshape(n,4)-raw[:n,19:23],
        encoder_rad_s=upper[enc].to_numpy()[:u]-driver[enc].to_numpy()[1:u+1],
        imu_ax=upper.imu_ax_m_s2.to_numpy()[:u]-driver.imu_ax.to_numpy()[1:u+1])
    pd.DataFrame(dict(t=body.post_time_s[:n:100],single=orig[::100],parallel=new[::100],
                      error_mm=(new-orig)[::100]*1000)).to_csv(out/(name+"_consistency.csv"),index=False)
    return dict(id=name,source=str(source),common_s=n*DT,identical_duration=len(raw)==len(body),
                **{"max_abs_"+k:float(np.nanmax(abs(v))) for k,v in diff.items()})


def analyze(root, medium):
    src = root/(medium+"_v2")
    run = read(src/"runtime.json")
    initial = read(src/"initial.json")
    first = np.load(src/"initial.npy")
    assert np.all(first==first[0])
    data = list(batch(src))
    assert sum(map(len,data))==max(read(src/"done.json")["steps"])*100
    out = root/"analysis"
    out.mkdir(exist_ok=True)
    rows, history, checks = [], [], {}
    for j,(v,c) in enumerate(CASES):
        name = v+"-"+c
        key = name+"-"+medium
        log = pd.read_csv(src/(name+".csv"))
        driver = pd.read_csv(src/(name+"_driver.csv"))
        raw = np.concatenate([x[:,j] for x in data])[:len(log)*100]
        assert np.isfinite(raw).all()
        causal_check(log,driver,raw,c,run["timing"])
        np.testing.assert_array_equal(raw[::2,23:],raw[1::2,23:])
        np.testing.assert_allclose(log.t,np.arange(len(log))*.05)
        np.testing.assert_allclose(log.ref,reference(v,log.t))
        np.testing.assert_allclose(log.v,log.action*log.nav)
        radius = run["source"]["wheels"]["front_left"]["radius_m"]
        np.testing.assert_allclose(log.sent,command(log.v.to_numpy(),radius))
        t = np.arange(1,len(raw)+1)*DT
        s = raw[:,:3].astype(float)@TANGENT
        np.testing.assert_allclose(log.pos,s[99::100],atol=1e-11)
        origin = initial["origin"][j]
        demand_s = np.r_[0.,np.cumsum(log.ref.to_numpy()[:-1]*.05)]
        err = demand_s - np.r_[0.,log.pos.to_numpy()[:-1]-origin]
        np.testing.assert_allclose(log.error,err,atol=1e-10)
        if c!="B0":
            np.testing.assert_allclose(log.nav,navigation(log.ref.to_numpy(),err)[1],atol=1e-10)
        else:
            np.testing.assert_allclose(log.nav,log.ref)
            history.append(historical(root,v+"-"+medium[0].upper(),raw,driver,out))
        coords = raw[:,3:7]
        exited = (coords>=2.30).all(1)
        first_s = lambda x: float(t[x.argmax()]) if x.any() else None
        exit_s = first_s(exited)
        end = evaluation_end(exit_s)
        assert -1e-8 <= len(raw)*DT-end < .05
        n = round(end/DT)
        tr = pd.DataFrame(dict(time_s=t,com_s_m=s))
        full, _, events = progress(tr,origin,v,end)
        common, tab, _ = progress(tr,origin,v,30.)
        geom = dict(exit_s=exit_s, all_exited=exit_s is not None, evaluation_end_s=end,
            both_rear_s=first_s((coords[:,2:]>=.30).all(1)), first_front_s=first_s((coords[:,:2]>=.30).any(1)),
            common_inside_s=DT*longest(((coords[:n]>=.30)&(coords[:n]<2.30)).all(1)),
            heading_max_rad=float(abs(raw[:n,10]-initial["heading"][j]).max()))
        metrics = dict(logs_complete=True, **full, **geom, **contact(raw[:n,19:23]))
        gates = dry_gates(metrics,SLOPE,v)
        checks[key] = dict(gates=gates,events=events,causal_replay=True,held_state_exact=True)
        ds = np.diff(np.r_[origin,s[:n]])
        mismatch = radius*(raw[:n,11:15]+np.vstack([first[j,11:15],raw[:n-1,11:15]]))*.5 - np.diff(
            np.vstack([first[j,3:7],coords[:n]]).astype(float),axis=0)/DT
        pos = np.r_[origin,s[:n]]
        slow = (tab.eligible & (tab.actual_progress_m_s.abs()<=.01)).to_numpy()
        starts, ends = spans(slow)
        win = log.iloc[:600]
        confirmed = [e for e in events if e["confirmation_s"] is not None]
        rows.append(dict(id=key, demand=v, medium=medium, mode=c, **metrics,
            strict_dry_pass=gate_pass(gates) if medium=="dry" else None,contact_ok=gates["contact_ok"],
            completed=bool(exit_s is not None and exited[n-1]),steps=len(log),raw_samples=len(raw),
            deficit30_m=common["deficit_eligible_m"],bad30_s=common["bad_duration_s"],
            confirmed30_s=sum(max(0.,min(30.,e["onset_s"]+e["duration_s"])-e["onset_s"]) for e in confirmed
                                if e["confirmation_s"]<=30),
            completion_progress_m=pos[-1]-origin,rollback_mm=1000*max(np.maximum.accumulate(pos)-pos),
            moving_rollback_mm=1000*max(np.maximum.accumulate(pos[8000:])-pos[8000:]),
            slip30_rms_m_s=float(np.sqrt(np.mean(mismatch[8000:60000]**2))),
            slow30_events=int(((ends-starts)>=10).sum()),zero_command30_s=float(.05*((win.ref>0)&(win.sent==0)).sum()),
            intervention30_m=float(.05*(win.nav-win.v).sum()),nav_saturation30_s=float(.05*win.saturated.sum()),
            nav_correction30_m=float(.05*(win.nav-win.ref).abs().sum())))
        trace = log.assign(actual=log.dx/.05,position=log.pos-origin,eligible_loss=np.where(
            log.t>=4,(log.ref*.05-log.dx).clip(lower=0),0).cumsum())
        trace.to_csv(out/(key+".csv"),index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out/(medium+".csv"),index=False,na_rep="NA")
    pd.DataFrame(history).to_csv(out/("historical_"+medium+".csv"),index=False)
    save(out/(medium+"_audit.json"),checks)
    save(out/(medium+"_seal.json"),{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted(src.iterdir()) if p.is_file()})
    print(df[["id","deficit30_m","bad30_s","exit_s","contact_min_fraction","max_no_contact_s",
              "strict_dry_pass","nav_saturation30_s","intervention30_m"]].to_string(index=False))
    print(history)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("medium",choices=["dry","oil"])
    a = parser.parse_args()
    analyze(a.root,a.medium)
