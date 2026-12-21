"""Causal controller. Only public mission limits, pose history and delivered sensors enter here."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import torch

from ..axis_gru import WheelHistory
from ..hybrid_gru import WARM
from ..flow4h.history import History
from ..flow4h.proposals import recovery, decode
from ..span_net import Agent
from ..patrol import command, navigation
from .mission import AXIS, TICK, SIDE, track, turn_packet, inside, extent
from .authority import Authority, Mark, alternatives, front


class Mission:
    def __init__(self,vehicle,method,side,goal,net,m3,settings):
        self.vehicle=vehicle
        self.mode=method
        self.side=side
        self.goal=goal
        self.net=net
        self.recovery=SimpleNamespace(model=str(m3),seed=42,learned=True,kind="M3",
             sha="78732a2cdb277bb8b5321f33c7f9584d439c53e42811f11b3e02df4aa55b03e5")
        self.settings=settings
        self.auth=Authority(vehicle)
        self.mark=Mark(vehicle)
        self.scope=(vehicle,"patrol","continuous")
        self.hist=History(self.scope)
        self.owner="forward"
        self.obs=[]
        self.stream=None
        self.h=self.eh=None
        self.pending=1.
        self.active=False
        self.prev=None
        self.last_pose=None
        self.path_center=0.
        self.parking=0
        self.reverse_seen=False
        self.q=None
        self.events=[]
        self.approach=None
        self.done=""
        self.past=[]

    def log(self,kind,**kw):
        self.events.append(dict(event=kind,task=self.auth.task,**kw))

    def issue(self,role,k,room,ttl):
        self.auth.cancel()
        g=self.auth.issue(k,role,room,ttl,True)
        if g is None:
            self.done="denied_"+role
            return False
        self.log("grant",grant=asdict(g))
        self.owner=role
        self.parking=0
        return True

    def enqueue(self,k,wire):
        role=self.owner
        g=self.auth.permit
        if self.auth.authorized(g,k+1,role,wire):
            self.q=(g,k,wire.copy())
        else:
            self.done="queue_denied_"+role
            self.q=None

    def deliver(self,k):
        wire=np.zeros(4)
        source="withdrawn"
        if self.q is not None:
            g,j,u=self.q
            self.q=None
            if j+1==k and self.auth.authorized(g,k,self.owner,u):
                source,wire=g.role,u
            else:
                self.done="pending_cancelled"
        return source,wire

    def motion(self,k,p,rx,wire):
        self.past.append(p.copy())
        valid=rx[2:].reshape(4,5)
        stable=(self.last_pose is not None and np.linalg.norm(p[:2]-self.last_pose[:2])<=.01*TICK
                and np.isfinite(rx[:2]).all() and abs(rx[1])<=.05 and (valid[:,3]>0).all()
                and np.all(k*TICK-valid[:,1]<=.200001) and abs(valid[:,0]).max()<.50)
        if stable and self.prev is not None and not self.prev.any() and not wire.any():
            self.parking+=1
        else:
            self.parking=0
        return self.parking>=51

    def local_navigation(self,p,speed):
        _,v=navigation(np.array(speed),np.array(self.ref_distance-(p[0]-self.start_s)))
        self.ref_distance+=TICK*speed
        return float(v)

    def propose(self,k,row):
        if self.h is None:
            assert k>=WARM-1
            self.h=self.net(torch.from_numpy(np.asarray(self.obs[-WARM:-1]))[None])[-1]
        output,self.h=self.net.propose(torch.from_numpy(self.obs[-1])[None,None],self.h,None)
        z=output[0]
        row.update(y=z.tolist(),proposed=float(z[5]),proposal_tick=k)
        return float(z[5])

    def step(self,k,p,rx,frame,hu,ref,nav,radius):
        self.events=[]
        if self.stream is None:
            self.stream=WheelHistory(radius)
        sent_before=None if self.prev is None else tuple(self.prev.tolist())
        received=self.hist.append(self.scope,k,tuple(rx.tolist()),sent_before)
        # Use the exact float32 deployed frame as in the calibrated span encoder.
        np.testing.assert_allclose(frame,received[:23],rtol=1e-6,atol=1e-7)
        self.hist.rows[-1]=(*frame.astype(float).tolist(),*received[23:])
        base=self.stream.frame(rx,self.pending)
        est,self.eh=self.net.estimator(torch.from_numpy(base)[None,None],self.eh)
        value=est[0,0].numpy()
        self.obs.append(np.r_[base,value])
        a=self.auth
        phase=self.owner
        speed=0 if self.last_pose is None else (p[0]-self.last_pose[0])/.05
        row=dict(phase=phase,task=a.task,ref=0.,ref_y=self.path_center,ref_psi=0.,ref_yaw=0.,
                 nav=0.,yaw=0.,done="",est=value.tolist(),issued=-1,active=False,events=self.events)
        validity=bool(np.isfinite(p).all() and inside(*p))
        if not validity:
            self.q=None
            self.done="invalid_pose_or_boundary"
            a.cancel()
            row.update(done=self.done,src="abort")
            return np.zeros(4),row

        # The previous proposal is applied to the current navigation speed. STOP intent
        # creates one notice; it does not zero the currently authorized MOVE early.
        if phase in ("forward","trial","final"):
            if phase!="forward":
                ref=.10 if phase=="trial" and k-self.local_start<89 else .20
                nav=self.local_navigation(p,ref)
            pending=self.pending
            wire=np.full(4,float(command(nav*pending,radius)))
            source="Y" if self.active else "B1"
            row.update(ref=ref,nav=nav,issued=k-1 if self.active else -1)
            if self.mode!="B1" and ref>0 and hu>.5 and not self.active:
                self.active=True
                self.log("hu_takeover")
            row["active"]=self.active
            if self.active:
                self.pending=self.propose(k,row)
            stop=self.active and self.pending==0.
            if stop:
                event=a.raise_stop(k)
                assert a.accept(event,k)
                self.log("notice_ack",notice=event,effect=a.ack)
                self.owner="brake"
                self.parking=0
                a.cancel()
            if self.active:
                mark=self.mark.observe(k,a.task,p,value,True,stop,True)
                row["mark"]=mark
                if stop:
                    self.limit=mark["upper_exit_limit"]
                    self.log("recorded",key=mark["key"],exit_limit=self.limit)
            if not stop and phase=="trial" and p[0]>=self.settings["return_s"] and not self.active:
                self.turn_plan=(p[0],p[0]+self.settings["length"],p[1],0.)
                self.turn_next="return"
                self.log("return_requested")
                self.owner="turn_request"
            # Stop acquisition well beyond the public check, never at the patch exit itself.
            if p[0]>=self.goal+.55 and not stop and k>=599:
                self.done="end_of_route"
        else:
            source,wire=self.deliver(k)
            if self.done:
                row.update(done=self.done,src=source)
                return np.zeros(4),row
            room=float(p[0]-extent(p[2])[0]+2.8)
            ready=self.motion(k,p,rx,wire)
            row.update(ready=ready,ready_ticks=self.parking,room=room)
            if phase=="brake":
                assert a.ack is not None and k>=a.ack
                if k==a.ack:
                    source="Y_STOP_ACK"
                    row["issued"]=k-1
                    self.log("withdrawn",old=a.task)
                    self.pending=0.
                # Relative pose drift over the last two seconds is available at hand-off.
                # It never alters the protection decision or a retreat packet.
                drift=float(np.linalg.norm(self.past[-41][:2]-p[:2])) if self.parking>=40 else None
                bound=self.settings.get("handoff_displacement_m")
                row["pose_change_2s_m"]=drift
                quiet=bound is None or (drift is not None and drift<=bound)
                if ready and quiet and self.hist.ready(a.ack) and room>.85 and abs(p[2])<.08726646:
                    if self.issue("M3",k,room,300):
                        self.log("handoff",anchor=a.ack,h=k,first=k+1)
                        self.m3=Agent(self.recovery,radius)
                        self.reverse_seen=False
                        self.handoff=k
                elif (k-a.ack)*TICK>=self.settings.get("readiness_timeout_s",12.):
                    self.done="not_ready_or_no_clearance"
            if self.owner=="M3":
                first=k==self.handoff
                if first:
                    assert not wire.any()
                x,full,anchor=self.hist.call(a.ack,first)
                pr,_,odo=self.m3.step(np.asarray(x),None if full is None else np.asarray(full),anchor)
                assert np.isfinite(pr)
                reverse=recovery(pr)=="R"
                target=np.asarray(decode((-128,)*4)) if reverse else np.zeros(4)
                row.update(m3=pr,m3_intent=reverse,m3_odo=odo)
                if (wire<0).any() and not self.reverse_seen:
                    self.log("first_reverse")
                self.reverse_seen|=bool((wire<0).any())
                if not wire.any() and self.prev is not None and (self.prev<0).any():
                    self.log("reverse_zero")
                clear=max(x for x,y in front(p))<self.limit and abs(p[2])<.08726646
                row["exit_estimate"]=bool(clear)
                if self.reverse_seen and clear and ready and not reverse and not first:
                    self.log("retired",exit_limit=self.limit)
                    a.cancel()
                    self.pending=1.
                    if not self.side:
                        self.done="replan"
                    elif not self.settings.get("dry_qualified"):
                        _,options=alternatives(p,self.settings,self.mark,a.tried,self.goal)
                        self.log("rejected",alternatives=options)
                        self.done="dry_manoeuvre_unverified"
                    elif len(a.tried)>=2:
                        self.done="side_budget"
                    else:
                        self.stage_s=self.limit-self.settings["length"]-.42
                        if p[0]-self.stage_s+.15<room and self.issue("stage",k,room,1300):
                            self.enqueue(k,np.full(4,-128*np.pi/300))
                        else:
                            self.done="no_stage_space"
                elif k-self.handoff>=299 or room<.10:
                    self.log("incomplete_retreat")
                    self.done="retreat_unconfirmed"
                    a.cancel()
                    # Record blocked options for audit. No motion without verified exit.
                    if self.side:
                        _,options=alternatives(p,self.settings,self.mark,a.tried,self.goal)
                        self.log("blocked",reason=self.done,alternatives=options)
                else:
                    self.enqueue(k,target)
            elif phase=="stage":
                remaining=p[0]-self.stage_s
                target=-max(0,min(128,round(remaining*.95/radius*300/np.pi))) if remaining>.004 else 0
                if target==0 and ready:
                    side,options=alternatives(p,self.settings,self.mark,a.tried,self.goal)
                    self.log("paths",alternatives=options,choice=side)
                    if side is None:
                        self.done="replan_no_path"
                    else:
                        self.turn_plan=(p[0],p[0]+self.settings["length"],p[1],SIDE if side=="L" else -SIDE)
                        self.turn_next="change"
                        self.pick=side
                        self.owner="turn_request"
                else:
                    self.enqueue(k,np.full(4,target*np.pi/300))
            elif phase in ("turn_request","change","return"):
                if phase=="turn_request":
                    if not self.issue(self.turn_next,k,room,900):
                        self.done="turn_denied"
                if self.owner=="change" and phase=="change" and a.permit.first==k:
                    assert a.start_side(self.pick)
                    self.log("attempt",choice=self.pick)
                y,b,v,w,drive,yaw=track(self.turn_plan,p,speed,rx[1],self.settings)
                row.update(ref=v,ref_y=y,ref_psi=b,ref_yaw=w,nav=drive,yaw=yaw)
                if p[0]>=self.turn_plan[1] and abs(p[1]-y)<=.05 and abs(p[2])<.08726646:
                    self.path_center=y
                    self.owner="trial" if phase=="change" else "final"
                    self.log("aligned",next_phase=self.owner)
                    a.cancel()
                    a.ack=a.notice=None
                    a.task+=1
                    self.local_start=k+1
                    self.ref_distance=0.
                    self.start_s=p[0]
                    self.active=False
                    self.pending=1.
                    self.h=None
                elif p[0]>self.turn_plan[1]+.25:
                    self.done="alignment_failed"
                else:
                    self.enqueue(k,turn_packet(drive,yaw,radius))
        if phase in ("forward","trial","final"):
            self.past.append(p.copy())
        row.update(src=source,done=self.done,queued=None if self.q is None else self.q[2].tolist())
        self.stream.sent(wire,command(row["nav"],radius),row["issued"])
        self.last_pose=p.copy()
        self.prev=wire.copy()
        return wire,row
