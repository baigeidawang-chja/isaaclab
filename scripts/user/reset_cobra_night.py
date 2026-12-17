"""Audit training initialization with original 0.5 ms states including hidden reset intervals."""
from pathlib import Path
import numpy as np
import pandas as pd

from run_cobra_night import read, stage


def scan(path, steps):
    virgin = np.load(path/"settling.npy")
    n = len(steps)//32
    assert virgin.shape == (2000,32,43) and n%128 == 0
    physics = [np.load(path/f"physics_{u:02}.npy",mmap_mode="r") for u in range(1,n//128+1)]
    frames = np.concatenate([np.load(path/f"frames_{u:02}.npy") for u in range(1,n//128+1)])
    ticks = steps.tick.to_numpy().reshape(n,32)
    np.testing.assert_array_equal(frames[:,:,-1], ticks>=0)
    assert not frames[ticks<0].any() and not frames[ticks==0,2:-1].any()
    def trace(slot,a,b):
        return np.concatenate([physics[k][max(0,a-128*k)*100:(b-128*k)*100,slot,:43]
                               for k in range(a//128,(b-1)//128+1)])
    rows=[]
    normal = np.array([-.08,0.,1.])/np.hypot(.08,1.)
    tangent = np.array([1.,0.,.08])/np.hypot(.08,1.)
    for start,j in zip(*np.where(ticks==0)):
        cold=not start
        x=virgin[:,j] if cold else trace(j,start-20,start)
        if not cold:
            np.testing.assert_array_equal(ticks[start-20:start,j],np.arange(-20,0))
        assert not x[:,23:27].any() and not x[0,27:].any()
        delta=x-virgin[:,j]
        step=steps.iloc[start*32+j]
        assert start==step.step and step.slot==j
        entry=None
        if start+120<=n and ticks[start+119,j]==119 and step.material=="O070":
            e=steps.iloc[start*32+j:(start+120)*32+j:32]
            if not e.applied.any():
                t=trace(j,start,start+120)
                a=np.flatnonzero(t[:,3:5].max(1)>=.30)
                entry=(a[0]+1)*.0005 if len(a) else None
        rows.append(dict(slot=int(j),episode=int(step.episode),start=int(start),material=step.material,
            cold=cold,initial_h_mm=(x[0,:3]@normal)*1000,first_load_N=x[0,19:23].sum(),
            initial_dh_mm=(delta[0,:3]@normal)*1000,
            last_ds_mm=(delta[-1,:3]@tangent)*1000,last_heading_diff_rad=delta[-1,10],
            last_w_diff_rad_s=np.max(np.abs(delta[-1,11:15])),last_pi_diff=np.max(np.abs(delta[-1,39:])),
            last_tau_diff_Nm=np.max(np.abs(delta[-1,35:39])),
            imu_ax_diff_m_s2=(frames[start,j,0]-frames[0,j,0])*9.81,
            no_brake_O070_front_before_6s=entry))
    result=pd.DataFrame(rows)
    if (path/"reset_pose.json").exists():
        assert result.initial_dh_mm.abs().max()<.1 and result.first_load_N.max()==0
    return result


if __name__=="__main__":
    import sys
    root,key,out=sys.argv[1:]
    path=stage(Path(root),key)
    steps=pd.concat([pd.read_csv(p) for p in sorted(path.glob("steps_*.csv"))],ignore_index=True)
    data=scan(path,steps)
    data.to_csv(out,index=False,na_rep="NA")
    print(data.groupby("cold").agg({"start":"count","initial_dh_mm":"min","first_load_N":"max",
         "no_brake_O070_front_before_6s":"median"}).to_string())
