"""Independent clock, material, servo and real-trajectory receiver regression."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from analyze_cobra_patrol import batch, read, save, CASES, DT, MODULE, WHEELS
from cobra_flex.timed_feedback import TimedWheelFeedback


def verify(root,medium):
    src = root/(medium+"_v2")
    arm = read(src/"runtime.json")
    init = np.load(src/"initial.npy")
    source = arm["source"]
    cfg = read(root.parents[1]/"cobra_flex_motion_demand/20261215_3C1_r1/V2-O/config.json")
    assert arm["timing"]==cfg["observation_timing"] and arm["actuator"]==cfg["actuator"]
    assert arm["joint_ids"]==[0,1,2,3] and arm["body_ids"]==[1,2,3,4]
    assert arm["clock"]=={"physics":.0005,"servo":.001,"policy":.05,"settle":1.}
    assert source["usd_sha256"]==read(root/"audit.json")["usd"]
    assert len(arm["materials_min"])==len(CASES)*7
    for path,mat in arm["materials_min"].items():
        expected = [.10,.08,0.] if path.endswith("/strip") and medium=="oil" else [.8,.6,0.]
        np.testing.assert_allclose(mat,[expected],atol=1e-6)
    frozen=read(root/"audit.json")["hashes"]
    for name in ("ground_stop_criteria.json","review_servo.py","baseline.json","five_body_asset.py",
                 "actuator.py","protocol.py","timed_feedback.py","progress_failure.py","slope_strip.json","config.py"):
        assert frozen[name]==hashlib.sha256((MODULE/name).read_bytes()).hexdigest()
    raw = list(batch(src))
    checks=[]
    for i,(demand,method) in enumerate(CASES):
        label=demand+"-"+method
        log=pd.read_csv(src/(label+".csv"))
        rows=np.concatenate([part[:,i] for part in raw])[:100*len(log)]
        prev=np.vstack((init[i],rows[:-1]))[::2]
        now=rows[::2]
        omega=prev[:,11:15]
        error=now[:,23:27]-omega
        request=.012*error+prev[:,39:43]
        speed=cfg["actuator"]["no_load_speed_rad_s"]
        limit=request.clip(-.08*np.clip(1+omega/speed,0.,1.),.08*np.clip(1-omega/speed,0.,1.))
        integral=prev[:,39:43]+.001*(.010*error+(limit-request)/.05)
        torque=prev[:,35:39]+np.float32(-np.expm1(-.001/.005))*(limit-prev[:,35:39])
        target = np.repeat(log.sent.to_numpy(),50)[:,None]
        r = prev[:,23:27].astype(float)
        ramp = r + np.clip(target-r,-np.pi/30,np.pi/30)
        peak=lambda x:float(abs(x).max())
        err=dict(ramp_rad_s=peak(ramp-now[:,23:27]),request_nm=peak(request-now[:,27:31]),
                 limited_nm=peak(limit-now[:,31:35]),submitted_nm=peak(torque-now[:,35:39]),
                 integral_nm=peak(integral-now[:,39:43]))
        assert err["ramp_rad_s"]<1e-6 and max(v for k,v in err.items() if k.endswith("_nm"))<5e-8,err
        assert np.array_equal(rows[::2,23:],rows[1::2,23:])
        checks.append(dict(id=label+"-"+medium,servo_updates=len(now),**err))
    # Use the original driver on every single raw step. This does not use Receiver's sparse logic.
    log=pd.read_csv(src/"V2-B1_driver.csv")
    original=TimedWheelFeedback(arm["timing"])
    rows=np.concatenate([part[:,1] for part in raw])[:100*len(log)]
    for k,sample in enumerate(rows):
        if k%100==0:
            pkt=original.observe((k//100)*.05)
            for key,value in pkt.items():
                if value=="":
                    assert pd.isna(log[key].iat[k//100])
                else:
                    assert abs(value-log[key].iat[k//100])<1e-10,key
        original.advance((k+1)*DT,dict(zip(WHEELS,sample[11:15].tolist())),
                         dict(zip(WHEELS,sample[35:39].astype(float)/.30)))
    pd.DataFrame(checks).to_csv(root/"analysis"/(medium+"_servo.csv"),index=False)
    print(medium,"full-rate V2-B1 feedback matches",len(log),"reads",original.sequence,"packets")
    print(pd.DataFrame(checks).to_string(index=False))


def corrections(root):
    first=root/"dry"
    correct=root/"dry_v2"
    old=list(batch(first))
    new=list(batch(correct))
    result=[]
    for i,(v,c) in enumerate(CASES):
        name=v+"-"+c
        a,b=[pd.read_csv(d/(name+".csv")) for d in (first,correct)]
        pd.testing.assert_frame_equal(a,b,check_exact=True)
        prev,cur=[pd.read_csv(d/(name+"_driver.csv")) for d in (first,correct)]
        stamps=[w+"_sample_time_s" for w in WHEELS]
        speed=[w+"_encoder_rad_s" for w in WHEELS]
        altered=np.sum((abs(prev[stamps]-cur[stamps])>1e-9).to_numpy())
        same=np.array_equal(np.concatenate([x[:,i] for x in old])[:len(a)*100],
                            np.concatenate([x[:,i] for x in new])[:len(b)*100])
        result.append(dict(id=name,changed_sample_stamps=int(altered),command_identical=True,
                            max_encoder_change_rad_s=abs(prev[speed]-cur[speed]).max().max(),
                            physics_identical=same))
    pd.DataFrame(result).to_csv(root/"analysis/dry_correction.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("medium",choices=["dry","oil"])
    a=parser.parse_args()
    verify(a.root,a.medium)
    if a.medium=="dry" and (a.root/"dry").is_dir():
        corrections(a.root)
