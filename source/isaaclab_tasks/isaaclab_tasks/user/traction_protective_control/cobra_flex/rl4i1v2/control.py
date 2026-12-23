"""4I-only continuity, risk ledger and authority. Fixed maneuvers adapted from R2A."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
from ..flow4h.history import History
from ..flow4h.proposals import recovery, decode
from ..span_net import Agent
from ..patrol import command, navigation
from ..flow4h_physics.mission import TICK, turn_packet, inside, extent
from ..flow4h_physics.authority import front
from ..flow4h.exploration.memory import Patch, Evidence
from ..flow4h.exploration.ranking import choose
from ..flow4h_r1.permits import Desk, Ticket, can_return
from ..r2a_mobility.driver import Traverse, align, follow, Differential, Lane
from .policy import Inputs, UNIT, wheels


def reserve(settings,ref,p,v,path):
    """Allocate common speed on the straight chord, without changing yaw or the reference."""
    version=settings.get("allocation")
    if not version:
        return
    assert version in ("push","release")
    u=(p[0]-path[0])/(path[1]-path[0])
    original=ref["nav"]
    if abs(u-.50)<settings["tangent"]*.50 and ref["ref_yaw"]==0.:
        # The measured 0.04 m/s chord deficit coincides with the loss of the
        # arc feedforward. Stay under the original 1.62 x reference bound.
        extra=np.clip(.9*(ref["ref"]-v),0.,.040)
        ref["nav"]=float(min(1.62*ref["ref"],original+extra))
    ref.update(common_unmodified=original,reserve=ref["nav"]-original)


def release(memory,radius):
    return -memory*radius/(.159*.010*2.225)


def trial_bias(x,recent,scale,innovation):
    """On-policy sampling tilt. Always exactly zero for deployed inference."""
    if not scale:
        return 0.
    fast=.6*abs(x[1])/.19+.4*max(0.,np.mean(recent[-3:]))/.55
    if innovation:
        # A contemporaneous gyro and wheel response can be earlier than
        # a three-observation average. No pose, target side or entry cue.
        gap=np.abs(x[29:31]-x[27:29]).max()
        fast=max(fast,np.sqrt(abs(x[1])/.06*min(gap/1.2,2.)))
    return -2.3+(scale+2.3)*float(np.clip(fast,0,1))


class DryCheck(Lane):
    """Commissioning without any protective policy. Revoke the next signed packet."""
    last=None
    misses=0

    def step(self,k,p,rx,frame,unused,ref,nav,radius):
        previous=self.last
        sensors=rx[2:].reshape(4,5)
        fresh=np.isfinite(rx).all() and (sensors[:,3]>0).all() and (k*.05-sensors[:,1]<=.200001).all()
        if previous is not None and previous[1]["phase"] in ("change","return","parallel","final"):
            q,r=previous
            a=r["ref_psi"]
            speed=(p[:2]-q[:2])@np.array([np.cos(a),np.sin(a)])/.05
            bad=(abs(q[1]-r["ref_y"])>.05 or abs(q[2]-a)>np.deg2rad(5)
                 or abs(speed-r["ref"])>max(.03,.25*r["ref"]))
            self.misses=self.misses+1 if bad else 0
        else:
            self.misses=0
        if k>=60 and (not fresh or self.misses>40):
            self.abort="guard"
        prev=self.previous
        wire,row=super().step(k,p,rx,frame,unused,ref,nav,radius)
        if self.settings.get("allocation") and self.state in ("change","return"):
            reserve(self.settings,self.ref,p,(p[0]-prev[0])/.05,self.arc.path)
            self.pending=turn_packet(self.ref["nav"],self.ref["yaw"],radius)
            row["queued"]=self.pending.tolist()
        if self.settings.get("allocation")=="release" and self.state=="parallel":
            # Same observer, trim and saturation as the authorized trial lane.
            trim=release(self.observer.memory,radius)
            self.ref.update(estimated_bias=self.observer.memory,trim_unclipped=trim,
                            yaw=float(np.clip(self.ref["yaw"]+trim,-.38,.38)))
            self.pending=follow(self.ref["nav"],self.ref["yaw"],radius)
            row["queued"]=self.pending.tolist()
        row.update(arc_guard=self.misses,sensors_ok=bool(fresh))
        self.last=p.copy(),row
        return wire,row


class Ledger:
    """Sensor evidence projected by the navigator only, never used as actor inputs."""
    def __init__(self,vehicle):
        self.vehicle=vehicle
        self.pending=[]
        self.journal={}

    def observe(self,k,p,task,x,stop):
        head=front(p)
        rear=tuple((s-.154*np.cos(p[2]),y-.154*np.sin(p[2])) for s,y in head)
        wheels_rx=x[2:22].reshape(4,5)
        fresh=wheels_rx[:,4]>0
        err=np.abs(x[27:31])
        score=float(max(err*fresh))
        now=dict(task=task,k=k,seconds=.05*k,front=head,rear=rear,imu=x[:2].tolist(),
                 residual=x[27:31].tolist(),valid_fresh=wheels_rx[:,3:].tolist(),
                 received_age=wheels_rx[:,2].tolist(),score=score,
                 signal=bool(score>.18 or abs(x[1])>.09),direction="advance")
        self.pending.append(now)
        if not stop:
            return None
        key=f"{self.vehicle}/{task}/{k}"
        # Conservative spatial envelope over the latest 154 mm (one wheelbase).
        recent=[r for r in self.pending if r["task"]==task and
                0<=min(s for s,y in head)-min(s for s,y in r["front"])<=.154]
        raised=[r["k"] for r in recent if r["signal"]]
        limit=min(s for r in recent for s,y in r["front"])-.012
        self.journal[key]=recent
        self.pending=[]
        return dict(key=key,records=recent,first_indicator=min(raised,default=None),
                    upper_exit_limit=limit,entry="unknown",uncertainty_m=.154,revoked=k+1)

    def evidence(self):
        result=[]
        for key,rows in self.journal.items():
            patches=[]
            for before,after in zip(rows,rows[1:] or rows):
                for (x,y),(a,b) in zip(before["front"],after["front"]):
                    patches.append(Patch((min(x,a)-.001,max(x,a)+.001),(min(y,b)-.011,max(y,b)+.011),
                                         "risk",(key,)))
            result.append(Evidence(key,False,np.mean(rows[-1]["front"],axis=0)[1],tuple(patches),(key,),
                                   (),0,SimpleNamespace(target="patrol",scope=(self.vehicle,)),False,"PENDING",()))
        return result



class Dispatch(Desk):
    def issue(self,k,role,room,ttl,ready):
        receipt=self.receipts.get(self.task)
        if role!="center" and not (role=="stage" and receipt and receipt[2]=="center"):
            return super().issue(k,role,room,ttl,ready)
        cond=(receipt and receipt[:3]==(self.vehicle,self.task,"stage" if role=="center" else "center")
              and receipt[3]<=k and not self.permit and room>0 and ready and ttl>0)
        if not cond:
            self.decision="recenter_parent"
            return None
        self.task+=1
        self.permit=Ticket(self.vehicle,self.task-1,self.task,role,k+1,k+ttl,room,
                           "signed" if role=="center" else "negative")
        return self.permit



class Fixed:
    def __init__(self,i,c,model,m3):
        self.vehicle=vehicle=str(i)
        self.mode=c["method"]
        self.side=c["side"]
        self.goal=c["goal"]
        self.policy=model
        self.settings=c["path"]
        self.auth=Dispatch(vehicle)
        self.mark=Ledger(vehicle)
        self.inputs=Inputs()
        self.forward=None
        self.bonus=c.get("bias",0.)
        self.trial_explore=c.get("trial_explore",0.)
        self.innovation=c.get("innovation",False)
        self.diag=c.get("diag")
        self.diag_start=None
        self.recent=[]
        self.recovery=SimpleNamespace(model=str(m3),seed=42,learned=True,kind="M3",
             sha="78732a2cdb277bb8b5321f33c7f9584d439c53e42811f11b3e02df4aa55b03e5")
        self.scope=(vehicle,"patrol","continuous")
        self.hist=History(self.scope)
        self.owner="forward"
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

        self.include_extra=True
        self.ready_origin=None
        self.motion_exit=False
        self.forward_gate=None
        self.last_rx=None
        self.limit=None
        self.intervention=None
        self.open_s=0.
        self.next_return=None
        self.delta=0.
        self.arc=None
        self.carried=False
        self.centering=False
        self.cut=None
        self.observer=Differential()


    def log(self,kind,**kw):
        self.events.append(dict(event=kind,task=self.auth.task,**kw))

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
        """Complete a trial only after a new return permit."""
        permit=self.auth.permit
        decision=can_return(p,p[1]-self.path_center,k-self.local_start>=20 and
            p[0]-self.past[-21][0]>=.15,self.owner=="brake" or self.forward is None,
            inside(*p),p[0]+self.settings["length"]+.40<self.goal)
        if decision:
            if decision!=self.next_return:
                self.log("return_denied",reason=decision)
            self.next_return=decision
            return
        if not permit or not self.auth.finish(k,"trial"):
            self.deny("invalid_trial")
            return
        self.log("return_requested")
        self.turn_plan=(p[0],p[0]+self.settings["length"],p[1],0.)
        if self.issue("return",k,7.8-p[0],900):
            self.enqueue(k,np.zeros(4))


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

    def reverse(self,k,p,rx,room,wire,row,ready,radius):
        a=self.auth
        if self.owner=="brake":
            if a.ack is None or k<a.ack:
                return self.deny("invalid_ack")
            if k==a.ack:
                row.update(src="PPO_STOP_ACK",issued=k-1)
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
                self.deny('stage_guard')
        else:
            self.enqueue(k,np.full(4,-units*UNIT))


class Patrol(Fixed):

    def issue(self,role,k,room,ttl):
        ok=super().issue(role,k,room,ttl)
        self.forward=None
        if ok:
            self.arc=None
            self.delta=0.
            self.centering=False
            if role=="trial":
                self.carried=False
            if not self.auth.tried and role in ("stage","change","trial"):
                setattr(self,"first_"+role,k+1)
        return ok

    def remaining_plan(self,distance):
        """Booking estimate after returning from a failed side; never a success label.

        Reserve the observed time of our first stage + change, a second
        reverse up the attempted lane, centering and a return change.
        Even the straight portions use the faster .20 m/s reference.
        """
        first_stage=(self.first_change-self.first_stage)*TICK
        first_arc=(self.first_trial-self.first_change)*TICK
        assert first_arc>0 and first_stage>0
        straight=max(0.,self.goal-self.stage_s-2*self.settings["length"])/.20
        return dict(repeat_stage_s=first_stage,three_arcs_s=3*first_arc,
                    lane_backup_s=max(0.,distance)/.049,forward_s=straight)

    def options(self,p):
        paths=[]
        for name,(approach,back) in self.settings["paths"].items():
            target=.32 if name=="L" else -.32
            a=[(p[0]+s,p[1]+y,h) for s,y,h in approach]
            z=[(2.85+s,target+y,h) for s,y,h in back]
            points=a+[(a[-1][0]+.04,target,0.),(2.85,target,0.)]+z+[(self.goal,0.,0.)]
            reason=None
            if not self.settings["dry_qualified"] or abs(p[1])>.05 or abs(p[2])>=np.deg2rad(5):
                reason="not_centered"
            if (not all(inside(*point) for point in points) or z[-1][0]+.40>=self.goal or
                    any(s+extent(h)[0]+.05>=self.frontier for s,y,h in a)):
                reason="swept_envelope"
            points=[tuple(map(float,t)) for t in points]
            wheels=[]
            for point in points:
                head=front(point)
                wheels.append(head+tuple((float(x-.154*np.cos(point[2])),float(y-.154*np.sin(point[2]))) for x,y in head))
            length=sum(np.hypot(x-v,y-w) for (x,y,_),(v,w,_) in zip(points,points[1:]))
            paths.append(SimpleNamespace(key=name,side=name,offset=target,points=points,wheels=wheels,reason=reason,
                 length=float(length),extra=float(length-self.goal+p[0]),segments=[SimpleNamespace(start_index=len(a))]))
        pick,options=choose(paths,SimpleNamespace(wheel_width=.021151),self.mark.evidence(),tried=self.auth.tried)
        # Millimetric discrepancies in the dry sweeps are not evidence about an untried side.
        if all(q.metrics for q in options):
            left,right=options
            if abs(left.rank-right.rank)<.003 and left.metrics.R==right.metrics.R:
                pick=left
        selected=pick.path.side if pick else None
        self.log("paths",choice=selected,alternatives=[dict(side=q.path.side,score=q.rank,
            reason=q.reason,risk=q.metrics.R if q.metrics else None,extra=q.path.extra,
            uncertainty=q.metrics.U if q.metrics else None,unseen="unknown") for q in options])
        return selected

    def complete(self,k,p,room,radius,clear):
        if not self.side or not clear:
            return super().complete(k,p,room,radius,clear)
        self.log("retired",exit_limit=self.frontier)
        # 0.164 m maximal body projection + 0.05 tracking + two reserves.
        self.stage_s=min(self.settings["stage_s"],self.frontier-self.settings["length"]-.26)
        distance=p[0]-self.stage_s
        seconds=distance/.049+4+22.2+18+19.2+8
        self.log("space",stage=self.stage_s,reverse=distance,remaining=180.-.05*k,
                 estimate_s=seconds,need_center=bool(self.auth.tried))
        self.open_s=p[0]
        if len(self.auth.tried)>=2 or distance+.15>room:
            self.log("request_replan")
            return self.deny("no_stage_room_or_budget")
        if self.auth.tried:
            booking=self.remaining_plan(distance)
            available=180.-k*TICK
            self.log("retry_budget",remaining=available,required=sum(booking.values()),**booking)
            if available<sum(booking.values()):
                # No partial third mission. This is checked only after
                # physical withdrawal, re-stop and retirement of the trial.
                self.log("request_replan",reason="insufficient_retry_time")
                return self.deny("retry_budget")
        if not self.auth.tried and not self.options((self.stage_s,p[1],p[2])):
            return self.deny("no_qualified_path")
        if self.issue("stage",k,room,1300):
            self.enqueue(k,np.zeros(4))

    def extra(self,k,p,room,row,radius,ready,v):
        # On a failed trial drive back on that same lane. Centering is a
        # separate, positive-direction maneuver, never a third trial.
        if self.owner=="stage" and abs(p[1])>.05 and self.auth.tried:
            if (p[0]-self.stage_s+.004<=max(.003,-v*.065) and ready
                    and abs(p[2])<np.deg2rad(5) and abs(p[1]-self.path_center)<=.05 and room>.05):
                assert self.auth.finish(k,"stage")
                if self.issue("center",k,room,900):
                    self.turn_plan=(p[0],p[0]+self.settings["length"],p[1],0.)
                    self.enqueue(k,np.zeros(4))
                return
        if (self.owner=="stage" and p[0]-self.stage_s+.004<=max(.003,-v*.065) and ready
                and abs(p[2])<np.deg2rad(5) and not self.motion_exit and room>.05):
            assert self.auth.finish(k,"stage")
            self.pick=self.options(p)
            if not self.pick:
                return self.deny("no_verified_side_transition")
            self.turn_plan=(p[0],p[0]+self.settings["length"],p[1],.32 if self.pick=="L" else -.32)
            if self.issue("change",k,room,900):
                self.enqueue(k,np.zeros(4))
            return
        super().extra(k,p,room,row,radius,ready,v)

    def turn(self,k,p,rx,radius,v,row):
        role=self.owner
        if self.cut is not None:
            if k-self.cut>=120:
                self.deny("arc_stop")
            return
        if self.centering:
            if self.motion_exit or p[0]+extent(p[2])[0]>self.frontier:
                return self.deny("recenter_guard")
            if row["ready"]:
                assert self.auth.finish(k,"center")
                self.path_center=0.
                self.open_s=p[0]
                if self.issue("stage",k,row["room"],1300):
                    self.enqueue(k,np.zeros(4))
            return
        if self.arc is None:
            self.arc=Traverse(p,self.turn_plan[3],dict(self.settings,length=self.settings["arc_length"]))
            self.low=self.off=0
        proposed,aligned=self.arc.tick(p,rx,v,self.observer)
        reserve(self.settings,proposed,p,v,self.arc.path)
        row.update(proposed)
        elapsed=k-self.auth.permit.first
        self.low=self.low+1 if elapsed>20 and v<proposed["ref"]*.5 else 0
        outside=(abs(p[1]-proposed["ref_y"])>.05 or abs(p[2]-proposed["ref_psi"])>np.deg2rad(5)
                 or abs(v-proposed["ref"])>max(.03,.25*proposed["ref"]))
        self.off=self.off+1 if elapsed>0 and outside else 0
        enc=rx[2:].reshape(4,5)
        valid=np.isfinite(rx).all() and (enc[:,3]>0).all() and (.05*k-enc[:,1]<=.200001).all()
        row.update(arc_guard=self.off,arc_low=self.low,sensors_ok=valid,authority="signed_local")
        if not valid or self.off>40 or not self.auth.authorized(
                self.auth.permit,k,role,np.zeros(4)):
            self.log("safety_cancel",at=k,effect=k+1,low=self.low,off=self.off,valid=valid,stop=False)
            self.cut=k
            self.auth.cancel()
            self.q=None
            return
        if role!="return" and p[0]+extent(p[2])[0]>=self.frontier:
            return self.deny("sweep_clearance")
        if aligned:
            if role=="center":
                self.centering=True
                self.reset_park()
                self.enqueue(k,np.zeros(4))
                return
            assert self.auth.finish(k,role)
            new="trial" if role=="change" else "final"
            if self.issue(new,k,7.8-p[0],1000):
                self.path_center=self.turn_plan[3]
                self.start_s=p[0]
                self.ref_distance=0.
                self.local_start=k+1
                self.log("aligned",next_phase=new)
            return
        if p[0]>self.turn_plan[1]:
            return self.deny("unverified_sweep")
        self.enqueue(k,turn_packet(proposed["nav"],proposed["yaw"],radius))


    def drive(self,k,p,rx,ref,nav,radius,row):
        role=self.owner
        if role!="forward":
            if not self.auth.authorized(self.auth.permit,k,role,np.zeros(4)):
                self.deny("forward_permission_lost")
                return np.zeros(4)
            ref=.10 if role=="trial" and k-self.local_start<89 else .20
            nav=self.local_navigation(p,ref)
        base=(np.full(4,float(command(nav,radius))) if role=="forward" else follow(nav,self.delta,radius))
        wire=base.copy()
        row.update(ref=ref,nav=nav,nominal=base.tolist(),src="nav",yaw=self.delta)
        if self.forward is not None:
            j,task,auth,d,z=self.forward
            self.forward=None
            assert j+1==k and task==self.auth.task and auth==self.auth.permit
            wire,detail=wheels(base,ref,radius,d,z)
            row.update(issued=j,src=self.mode,**detail)
        if role!="forward" and not self.auth.authorized(self.auth.permit,k,role,wire):
            self.deny("stale_or_negative")
            return np.zeros(4)
        if role=="trial" and not self.carried and wire.any():
            if not self.auth.start_side(self.pick):
                self.deny("attempt_budget")
                return np.zeros(4)
            self.carried=True
            self.log("attempt",choice=self.pick)
        if role!="forward":
            self.delta=align(p,rx,self.path_center)
            if role=="trial":
                trim=release(self.observer.memory,radius)
                row.update(estimated_bias=self.observer.memory,trim_unclipped=trim)
                self.delta=float(np.clip(self.delta+trim,-.38,.38))
            row["next_delta"]=self.delta
        self.past.append(p.copy())
        return wire

    def prepare(self,k,p,rx,ref,nav,radius):
        a=self.auth
        a.pose=p
        self.events=[]
        self.observer.receive(k,rx,self.prev)
        self.hist.append(self.scope,k,tuple(rx.tolist()),None if self.prev is None else tuple(self.prev.tolist()))
        assert np.isfinite(p).all() and inside(*p)
        row=self.failed()
        phase=self.owner
        forward=phase in ("forward","trial","final")
        if forward:
            wire=self.drive(k,p,rx,ref,nav,radius,row)
        else:
            src,wire=self.deliver(k)
            row.update(src=src,issued=k-1 if src!="withdrawn" else -1)
            if self.done:
                wire=np.zeros(4)
            room=float(p[0]+2.8-extent(p[2])[0])
            v=(p[0]-self.last_pose[0])/.05
            allow=self.ready_to_move(k,p,rx,wire,room,row)
            row.update(room=room,ready=allow,ready_ticks=self.parking)
            if self.owner in ("brake","M3"):
                self.reverse(k,p,rx,room,wire,row,allow,radius)
            elif self.owner in ("stage","supplement"):
                self.extra(k,p,room,row,radius,allow,v)
            else:
                self.turn(k,p,rx,radius,v,row)
        valid=forward and not self.done and row["ref"]>0
        # Current packet committed before the observation, next residual is still pending.
        x=self.inputs(k,rx,wire,ref,row["ref"],row["ref_yaw"],phase,
                      [int(forward),int(phase in ("M3","stage","supplement")),int(phase in ("center","change","return"))])
        self.frame=x
        score=float(max(abs(x[27:31])*x[6:22:5]))
        # Exploration only. Integrate opposite signed axle response, not a global
        # drive step. Evaluation has zero bonus; all legal choices always remain.
        axle=(x[29]+x[30]-x[27]-x[28])*.5
        self.recent=(self.recent+[float(np.clip(axle,-.6,.6))])[-22:]
        boost=(-2.3+(self.bonus+2.3)*float(np.clip((sum(self.recent)/22-.20)/.17,0,1))
               if self.bonus else 0.)
        if self.trial_explore and phase=="trial":
            # Stochastic training only. Raw feedback/IMU, never zone, clock or localization.
            boost=trial_bias(x,self.recent,self.trial_explore,self.innovation)
        self.staged=k,p,phase,wire,row,valid
        return x,valid,boost

    def finish(self,proposal):
        k,p,phase,wire,row,valid=self.staged
        a=self.auth
        x=self.frame
        row.update(proposal)
        if self.diag is not None and valid:
            if (self.diag_start is None and len(self.inputs.sent)>20
                    and np.min(np.asarray(self.inputs.sent[-18:]))>0
                    and x[29:31].mean()-x[27:29].mean()>.52):
                self.diag_start=k
            if self.diag_start is not None:
                row.update(d=2 if k>=self.diag_start+self.diag else 1,z=[-1.,0.,0.,0.])
        if valid:
            stop=row.get("d")==2
            mark=self.mark.observe(k,p,a.task,x,stop)
            if stop:
                event=a.raise_stop(k)
                assert a.accept(event,k)
                self.log("notice_ack",notice=event,effect=a.ack)
                self.owner="brake"
                self.reset_park()
                a.cancel()
                self.q=None
                row["mark"]=mark
                self.frontier=mark["upper_exit_limit"]-.040
                self.log("recorded",key=mark["key"],exit_limit=self.frontier)
            else:
                if "d" in row:
                    if phase!="forward" and not a.authorized(a.permit,k+1,phase,np.zeros(4)):
                        self.deny("expired_"+phase)
                        row.update(done=self.done)
                        return wire,row
                    self.forward=(k,a.task,a.permit,row["d"],np.asarray(row["z"]))
                if phase=="trial":
                    self.handover(k,p,row)
                if p[0]>=self.goal+.55 and k>=599:
                    self.done="end_of_route"
        self.prev=wire.copy()
        self.last_pose=p.copy()
        row.update(done=self.done,queued=None if self.q is None else self.q[2].tolist())
        return wire,row
