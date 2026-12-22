"""4H R1 isolated driving. Sensor models never receive terrain geometry or pose."""
from dataclasses import asdict
import numpy as np
from ..flow4h_physics.controller import Mission
from ..flow4h_physics.mission import extent, inside, track, turn_packet, SIDE
from ..flow4h_physics.authority import front, alternatives
from ..flow4h.proposals import recovery,decode
from ..span_net import Agent
from ..patrol import command
from .permits import Desk,can_return

STEP=.05
UNIT=np.pi/300


class Recovery(Mission):
    def __init__(self,vehicle,method,side,goal,net,m3,settings):
        super().__init__(vehicle,method,side,goal,net,m3,settings)
        self.auth=Desk(vehicle)
        self.include_extra=method not in ("baseR","B1")
        self.ready_origin=None
        self.motion_exit=False
        self.forward_gate=None
        self.last_rx=None
        self.limit=None
        self.intervention=None
        self.open_s=0.
        self.next_return=None
        self.predictor=None
        if method=="assist":
            from .predict import Online
            self.predictor=Online(settings["predictor"])

    def deny(self,why):
        if not self.done:
            self.done=why
            self.log("blocked",reason=why)
        self.auth.cancel()
        self.q=None

    def reset_park(self):
        self.parking=0
        self.ready_origin=None
        self.motion_exit=False

    def issue(self,role,k,room,ttl):
        if self.done:
            return False
        g=self.auth.issue(k,role,float(room),ttl,True)
        if not g:
            self.deny(self.auth.decision)
            return False
        self.owner=role
        self.log("grant",grant=asdict(g))
        self.reset_park()
        return True

    def enqueue(self,k,wire):
        if self.done:
            return
        g=self.auth.permit
        if not self.auth.authorized(g,k+1,self.owner,wire):
            self.deny("enqueue_"+self.owner)
            return
        self.q=(g,k,wire.copy())

    def ready_to_move(self,k,p,rx,wire,room,row):
        if wire.any():
            self.reset_park()
            return False
        prev=self.parking
        stable=self.motion(k,p,rx,wire)
        if prev>=11 and self.parking==0:
            self.motion_exit=True
        if self.parking==11 and self.ready_origin is None:
            self.ready_origin=p.copy()
        if self.ready_origin is None:
            return False
        radius=float(np.linalg.norm(p[:2]-self.ready_origin[:2]))
        if radius>.020:
            self.motion_exit=True
        displacement=p[:2]-self.past[-min(11,len(self.past))][:2]
        drift=float(np.linalg.norm(displacement)/.5)
        required=.003+.020+(.05+drift)*.05
        row.update(drift_m_s=drift,park_offset_m=radius,predicted_reserve_m=required,broken=self.motion_exit)
        return bool(stable and not self.motion_exit and radius+drift*.05+.003<=.020 and room>required)

    def handover(self,k,p,row):
        """Complete one locally tracked trial. HU being active is not a STOP."""
        permit=self.auth.permit
        decision=can_return(p,p[1]-self.path_center,k-self.local_start>=20 and
            p[0]-self.past[-21][0]>=.15,self.owner=="brake" or self.pending==0.,
            inside(*p),p[0]+self.settings["length"]+.40<self.goal)
        if decision:
            if decision!=self.next_return:
                self.log("return_denied",reason=decision)
            self.next_return=decision
            return
        if not permit or not self.auth.finish(k,"trial"):
            self.deny("invalid_trial")
            return
        self.log("return_requested",hu_latched=self.active)
        self.turn_plan=(p[0],p[0]+self.settings["length"],p[1],0.)
        if self.issue("return",k,7.8-p[0],900):
            self.enqueue(k,np.zeros(4))

    def drive(self,k,p,rx,frame,hu,ref,nav,radius):
        # Retain the original 42+8 Y stream and one-tick application, including STOP.
        role=self.owner
        if role!="forward" and not self.auth.authorized(self.auth.permit,k,role,np.zeros(4)):
            self.deny("forward_permission_lost")
            return np.zeros(4),self.failed()
        risk=self.predictor.step(k,rx,self.prev,ref) if self.predictor else None
        # Disable the R0 implicit return transition. The new transfer requires a receipt.
        public=self.settings["return_s"]
        self.settings["return_s"]=np.inf
        wire,row=super().step(k,p,rx,frame,hu,ref,nav,radius)
        self.settings["return_s"]=public
        if risk is not None:
            row["prediction"]=risk
        if self.owner=="brake":
            self.reset_park()
            self.q=None
            self.frontier=self.limit-.040
            self.log("exit_target",value=self.frontier)
        if self.owner==role and not self.done:
            trigger=(self.mode=="limited" and self.active) or (risk and risk["request"] and self.active)
            if trigger and self.intervention is None:
                self.intervention=k
                self.log("bounded_adaptation")
            if self.intervention is not None and k-self.intervention<10:
                self.pending=min(self.pending,.65)
                row["adaptation"]=self.pending
            if role=="trial":
                self.handover(k,p,row)
            if self.done:
                row["done"]=self.done
        return wire,row

    def failed(self):
        return dict(phase=self.owner,task=self.auth.task,ref=0.,ref_y=self.path_center,ref_psi=0.,
                    ref_yaw=0.,nav=0.,yaw=0.,done=self.done,src="cancel",events=self.events,issued=-1)

    def complete(self,k,p,room,radius,clear):
        if not clear:
            self.deny("exit_not_confirmed")
            return
        self.log("retired",exit_limit=self.frontier)
        if not self.side:
            self.done="replan"
            self.log("request_replan")
            return
        self.stage_s=self.frontier-self.settings["length"]-.42
        self.open_s=p[0]
        selected,options=alternatives((self.stage_s,p[1],p[2]),self.settings,self.mark,self.auth.tried,self.goal)
        self.log("paths",choice=selected,alternatives=options)
        if not selected or len(self.auth.tried)>=2:
            self.done="no_qualified_path"
            self.log("request_replan")
            return
        if p[0]-self.stage_s+.15>room:
            return self.deny("stage_space")
        if self.issue("stage",k,room,1300):
            self.enqueue(k,np.zeros(4))

    def reverse(self,k,p,rx,room,wire,row,ready,radius):
        a=self.auth
        if self.owner=="brake":
            if a.ack is None or k<a.ack:
                return self.deny("invalid_ack")
            if k==a.ack:
                row.update(src="Y_STOP_ACK",issued=k-1)
                self.log("withdrawn",old=a.task)
            if self.motion_exit:
                return self.deny("hold_lost")
            if ready and self.hist.ready(a.ack) and room>.85 and abs(p[2])<np.deg2rad(5):
                if self.issue("M3",k,room,300):
                    self.handoff=k
                    self.log("handoff",anchor=a.ack,h=k)
                    self.m3=Agent(self.recovery,radius)
                    self.reverse_seen=False
            elif k-a.ack>=240:
                return self.deny("not_ready")
        if self.owner!="M3":
            return
        first=k==self.handoff
        if first:
            assert not wire.any()
        inputs,full,anchor=self.hist.call(a.ack,first)
        pr,_,odo=self.m3.step(np.asarray(inputs),None if full is None else np.asarray(full),anchor)
        intent=recovery(pr)=="R"
        row.update(m3=pr,m3_intent=intent,m3_odo=odo)
        if (wire<0).any():
            if not self.reverse_seen:
                self.log("first_reverse")
            self.reverse_seen=True
        if not wire.any() and (self.prev<0).any():
            self.log("reverse_zero")
        if self.motion_exit or abs(p[2])>=np.deg2rad(5) or room<.10:
            return self.deny("reverse_unstable")
        if self.reverse_seen and ready and not first and not intent:
            assert a.finish(k,"M3")
            error=max(s for s,_ in front(p))-self.frontier
            self.log("M3_closed",error=error)
            if error>0 and self.include_extra and error<.16 and room>.24 and self.mark.journal:
                self.open_s=p[0]
                if self.issue("supplement",k,room,200):
                    self.extra(k,p,room,row,radius,False,0.)
            else:
                self.complete(k,p,room,radius,error<=0)
        elif k-self.handoff>=299:
            self.deny("no_reliable_M3_stop")
        else:
            self.enqueue(k,np.asarray(decode((-128,)*4)) if intent else np.zeros(4))

    def extra(self,k,p,room,row,radius,ready,v):
        stage=self.owner=="stage"
        error=p[0]-self.stage_s if stage else max(s for s,_ in front(p))-self.frontier
        row.update(position_error_m=error)
        if (abs(p[2])>=np.deg2rad(5) or self.motion_exit or room<.05 or
                (not stage and self.open_s-p[0]>.20)):
            return self.deny("position_guard")
        remaining=error+.004
        u=min(.049,max(0.,1.55*remaining+.20*v))
        if remaining<=max(.003,-v*.065):
            u=0.
        units=min(128,round(u/(radius*UNIT)))
        row["nav"]=-u
        if units==0 and ready:
            role=self.owner
            assert self.auth.finish(k,role)
            self.log(role+"_closed",error=error)
            if not stage:
                self.complete(k,p,room,radius,error<=0)
            else:
                side,opts=alternatives(p,self.settings,self.mark,self.auth.tried,self.goal)
                self.log("paths",choice=side,alternatives=opts)
                if not side or abs(p[1])>.05:
                    return self.deny("no_verified_side_transition")
                self.pick=side
                self.turn_plan=(p[0],p[0]+self.settings["length"],p[1],SIDE if side=="L" else -SIDE)
                if self.issue("change",k,room,900):
                    self.enqueue(k,np.zeros(4))
        else:
            self.enqueue(k,np.full(4,-units*UNIT))

    def turn(self,k,p,rx,radius,v,row,hu):
        if not self.settings["dry_qualified"]:
            return self.deny("no_measured_turn")
        if self.owner=="change" and self.auth.permit.first==k:
            if not self.auth.start_side(self.pick):
                return self.deny("side_budget")
            self.log("attempt",choice=self.pick)
        y,b,speed,w,drive,yaw=track(self.turn_plan,p,v,rx[1],self.settings)
        row.update(ref=speed,ref_y=y,ref_psi=b,ref_yaw=w,nav=drive,yaw=yaw)
        if hu>.5:
            self.pending=self.propose(k,row)
            if self.pending==0:
                return self.deny("turn_protection_stop")
            drive*=self.pending
            yaw*=self.pending
        if p[0]>=self.turn_plan[1] and abs(p[1]-y)<=.05 and abs(p[2])<np.deg2rad(5):
            role=self.owner
            assert self.auth.finish(k,role)
            next_role="trial" if role=="change" else "final"
            if self.issue(next_role,k,7.8-p[0],1000):
                self.path_center=y
                self.start_s=p[0]
                self.ref_distance=0.
                self.local_start=k+1
                self.active=False
                self.pending=1.
                self.intervention=None
                self.h=None
                self.log("aligned",next_phase=next_role)
        elif p[0]>self.turn_plan[1]+.25:
            self.deny("alignment_failed")
        else:
            self.enqueue(k,turn_packet(drive,yaw,radius))

    def step(self,k,p,rx,frame,hu,ref,nav,radius):
        self.auth.pose=p
        self.events=[]
        if not np.isfinite(p).all() or not inside(*p):
            self.deny("invalid_position")
            return np.zeros(4),self.failed()
        if self.owner in ("forward","trial","final"):
            return self.drive(k,p,rx,frame,hu,ref,nav,radius)
        received=self.hist.append(self.scope,k,tuple(rx.tolist()),tuple(self.prev.tolist()))
        np.testing.assert_allclose(frame,received[:23],rtol=1.e-6,atol=1.e-7)
        self.hist.rows[-1]=(*frame.astype(float).tolist(),*received[23:])
        import torch
        base=self.stream.frame(rx,self.pending)
        est,self.eh=self.net.estimator(torch.from_numpy(base)[None,None],self.eh)
        self.obs.append(np.r_[base,est[0,0].numpy()])
        row=self.failed()
        src,wire=self.deliver(k)
        row.update(src=src,issued=k-1 if src!="withdrawn" else -1)
        if self.done:
            return np.zeros(4),self.failed()
        room=float(p[0]+2.8-extent(p[2])[0])
        v=(p[0]-self.last_pose[0])/.05
        allow=self.ready_to_move(k,p,rx,wire,room,row)
        row.update(room=room,ready=allow,ready_ticks=self.parking)
        if self.owner in ("brake","M3"):
            self.reverse(k,p,rx,room,wire,row,allow,radius)
        elif self.owner in ("stage","supplement"):
            self.extra(k,p,room,row,radius,allow,v)
        else:
            self.turn(k,p,rx,radius,v,row,hu)
        self.prev=wire.copy()
        self.last_pose=p.copy()
        self.stream.sent(wire,0.,row["issued"])
        row.update(done=self.done,queued=None if self.q is None else self.q[2].tolist())
        return wire,row


def create(i,c,net,m3,settings):
    return Recovery(str(i),c["method"],c["side"],c["goal"],net,m3,settings.copy())
