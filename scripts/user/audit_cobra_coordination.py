"""Verify the timing, masks and reward logs of bounded 4E-1R rollouts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_cobra_coordination import read, sha, table, contact


def audit_train(root,name):
    src=root/("train_"+name)
    summary=read(src/"done.json")
    count=read(root/"budget.json")["updates"]
    assert count==summary["updates"]
    runtime=read(src/"runtime.json")
    matrix=read(root/"preregistration.json")["matrix"]
    assert runtime["cases"]==matrix[src.name] and len(runtime["cases"])==32
    for u in (12,16,24):
        if u<=count:
            assert (src/f"agent_{u}.pt").is_file()
    assert sha(src/f"agent_{count}.pt")==summary["checkpoint"]
    logs=pd.concat([pd.read_csv(src/f"steps_{u:02}.csv") for u in range(1,count+1)],ignore_index=True)
    frames=np.concatenate([np.load(src/f"frames_{u:02}.npy") for u in range(1,count+1)])
    assert frames.shape==(128*count,32,29)
    active=logs.active.to_numpy().astype(bool)
    ticks=logs.tick.to_numpy()
    frames=frames.reshape(-1,29)
    assert (active==(ticks>=0)).all() and (frames[:,-1]==active).all()
    assert not frames[~active].any()
    assert not frames[ticks==0,4:28].any()
    action=logs[["fl","fr","rl","rr"]].to_numpy()
    sent=logs[["sent_fl","sent_fr","sent_rl","sent_rr"]].to_numpy()
    if name=="H2":
        np.testing.assert_array_equal(action[:,::2],action[:,1::2])
    prev=np.roll(action,32,axis=0)
    prev[ticks<=0]=1
    precommand=np.roll(sent,32,axis=0)
    precommand[ticks<=0]=0
    np.testing.assert_allclose(precommand/8,frames[:,4:28:6],atol=1e-6)
    np.testing.assert_allclose(frames[:,0]*.2,np.where(ticks<60,0,np.where(ticks<149,.1,.2)),atol=1e-7)
    # Navigation is float32 in the model. Verify quantization within half of one wire unit.
    radius=runtime["source"]["wheels"]["front_left"]["radius_m"]
    assert abs(sent*radius-action*frames[:,1:2]*.30).max() <= np.pi/600*radius+1e-7
    assert np.isfinite(frames).all()
    assert not logs.loc[~active,["reward","term","timeout"]].to_numpy().any()
    dones=logs.term.to_numpy()|logs.timeout.to_numpy()
    np.testing.assert_array_equal(ticks[32:],np.where(dones[:-32],-20,ticks[:-32]+1))
    assert (ticks[logs.timeout==1]==1499).all()
    logs["episode"]=logs.groupby("slot").tick.transform(lambda x:(x==0).cumsum())
    ok=logs[active].copy()
    parts="progress deficit rollback slew pass_bonus speed_bonus reentry_cost edge_cost".split()
    np.testing.assert_allclose(logs[parts].sum(axis=1),logs.reward,atol=1e-8)
    np.testing.assert_allclose(logs.slew,-.005*np.mean((action-prev)**2,axis=1)*(ticks>=60),atol=1e-8)
    for tag,factor,key in zip(("exit","recovery","reentry","edge"),(15,30,-45,-250),parts[4:]):
        np.testing.assert_array_equal(logs[tag]*factor,logs[key])
    assert len(ok)==pd.read_csv(src/"updates.csv").samples.sum()
    assert (ok.groupby(["slot","episode"])[["exit","recovery","reentry"]].sum()<=1).all().all()
    assert (ok.groupby(["slot","episode"]).exit.sum()>=ok.groupby(["slot","episode"]).recovery.sum()).all()
    loads=[]
    for u in range(1,count+1):
        z=np.load(src/f"loads_{u:02}.npy",mmap_mode="r")
        assert z.shape==(12800,32,4) and np.isfinite(z).all()
        loads.append(z)
    loads=np.concatenate(loads)
    segments=[]
    for (slot,episode),group in ok.groupby(["slot","episode"]):
        a,b=group.step.iloc[0],group.step.iloc[-1]+1
        assert b-a==len(group) and group.tick.iloc[0]==0
        stats=contact(loads[a*100:b*100,slot])
        passed=(stats["contact_min_fraction"]>=.95 and stats["max_no_contact_s"]<=.002
                and stats["both_axles_supported_fraction"]==1)
        segments.append(dict(model=name,slot=slot,episode=episode,material=group.material.iloc[0],
                             complete=bool(group.term.iloc[-1] or group.timeout.iloc[-1]),ticks=b-a,
                             contact_ok=passed,**stats))
    table(segments,root/"analysis"/("training_contacts_"+name+".csv"))
    ok["done"]=ok.term+ok.timeout
    ok["a"]=action[active].mean(1)
    rows=ok.groupby("material").agg(valid=("step","size"),episodes=("done","sum"),
        timeout=("timeout","sum"),edge=("edge","sum"),exit=("exit","sum"),recovery=("recovery","sum"),
        reentry=("reentry","sum"),mean_action=("a","mean"),mean_reward=("reward","mean")).reset_index()
    rows.insert(0,"model",name)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("models",nargs="+")
    args=parser.parse_args()
    rows=pd.concat([audit_train(args.root,name) for name in args.models])
    table(rows,args.root/"analysis/training.csv")
    print(rows.to_string(index=False))
