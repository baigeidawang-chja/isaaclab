"""Offline physical diagnostics only. The strict R3 score remains the source of truth."""
import hashlib

import numpy as np
from cobra_flex.patrol import command
from score_cobra_r3 import score as base_score, index, AXIS


def physical(d):
    """Cumulative through the beginning of k. Deliberately no rx, HU, or network state."""
    h=hashlib.sha256(d["settled"].tobytes())
    out=[h.digest()]
    for k in range(len(d["rx"])):
        for f in ("raw","tiles"):
            h.update(d[f][100*k:100*k+100].tobytes())
        out.append(h.digest())
    return np.frombuffer(b"".join(out),dtype=np.uint8).reshape(-1,32)


def hold_diagnostics(d,s):
    from score_cobra_r3 import AXIS
    if s.get("confirm") is None:
        return {}
    a=round(s["confirm"]/.0005)-1
    x=d["raw"][a:s["scored"]]
    speed=x[:,7:10].astype(float)
    wheel=abs(x[:,11:15]).max(axis=1)
    v=np.hypot(speed@AXIS,speed[:,1])
    yaw=abs(d["extra"][a:s["scored"],0])
    outside=np.stack([wheel>.2,v>.01,yaw>.05],1)
    bad=outside.any(1)
    assert int((bad & ~np.r_[False,bad[:-1]]).sum())==s["breaks"]
    first=None if not bad.any() else "+".join(np.array(["wheel","speed","yaw"])[outside[bad.argmax()]])
    return dict(first_exit_type=first,worst_rad_s=float(wheel.max()),peak_v_mps=float(v.max()),
                wheel_exit_steps=int(outside[:,0].sum()),speed_exit_steps=int(outside[:,1].sum()),
                yaw_exit_steps=int(outside[:,2].sum()),out_ms=float(bad.sum()*.5),
                post_confirm_mm=1000*float((x[-1,:3].astype(float)-x[0,:3])@AXIS))



def reduced_packets(wire, nav_packet, issued):
    valid = (issued >= 0) & (wire > 0).all(1) & (wire <= nav_packet[:, None]).all(1)
    lower = wire < nav_packet[:, None]
    return valid & lower.any(1), valid & lower.all(1)


def score(d, road, radius, grid):
    s = base_score(d, road, radius, grid)
    s.update(hold_diagnostics(d, s))
    n = (s["scored"] + 99) // 100
    w = d["wire"][:n]
    issued = d["issued"][:n]
    nav = command(d["nav"][:n], radius)
    low, both = reduced_packets(w, nav, issued)
    s.update(limit=index(low), nlimit=int(low.sum()), double_limit=index(both),
             n_double=int(both.sum()), unique_packets=len(np.unique(w[low], axis=0)))
    assert np.array_equal(w[:, ::2], w[:, 1::2])
    assert not ((w > nav[:, None]) | (w < 0)).any()
    move = (issued >= 0) & (d["applied"][:n] > 0)
    room = move & (d["applied"][:n] > .05) & (d["applied"][:n] < 1.)
    unequal = move & (w[:, 0] != w[:, 2])
    diff = w[:, 0] - w[:, 2]
    omega = d["raw"][99::100, 11:15][:n]
    response = omega[:, :2].mean(1) - omega[:, 2:].mean(1)
    s.update(moves=int(move.sum()), room=int(room.sum()), split_packets=int(unequal.sum()),
             front_fast=int((diff[move] > 0).sum()), rear_fast=int((diff[move] < 0).sum()),
             gap_sum=float(abs(diff[move]).sum()), response_sum=float(abs(response[unequal]).sum()),
             first_split=index(unequal), maximum_gap=float(abs(diff).max()))
    j, k = s["proposal"], s["zero"]
    event = s["loss_s"] if road == "L" else None
    s["late_hu"] = event is not None and s["hu"] is not None and s["hu"]*.05 >= event
    s["no_chance"] = event is not None and (s["hu"] is None or (s["hu"]+1)*.05 >= event)
    s["restart_after_loss"] = event is not None and s["redrive"] is not None and s["redrive"]*.05 >= event
    s["contact_class"] = ("pass" if s["C"] else "bypass" if not (issued >= 0).any()
                          else "pre" if s["pre_dispatch_failure"] else "post")
    if road != "L" and j is not None:
        proxy = s["recovered_both"]
        ready = None
        if proxy is not None:
            rx = d["rx"][:, 2:].reshape(-1, 4, 5)[:, :2]
            ready = index(((rx[:, :, 1] >= proxy) & (rx[:, :, 3] > 0) & (rx[:, :, 4] > 0)).cumsum(0).all(1))
        s["both_after_proxy"] = ready
        s["false_stage"] = ("before_proxy" if proxy is None or j*.05 < proxy else
                            "no_new_pair" if ready is None or ready > j else "after_feedback")
    if k is not None:
        assert index((np.arange(n) > k) & (w > 0).any(1)) == s["redrive"]
    return s


def enrich(d):
    d["physical"] = physical(d)
    d["omega"] = d["raw"][99::100, 11:15].copy()
    d["velocity"] = d["raw"][99::100, 7:10].astype(float) @ AXIS
    d["ramped"] = d["raw"][99::100, 23:27].copy()
