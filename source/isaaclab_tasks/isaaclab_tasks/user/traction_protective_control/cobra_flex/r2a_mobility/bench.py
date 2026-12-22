"""Signed, permit-limited, loaded mirrored turns. No task permissions."""
import numpy as np
from ..flow4h_physics.mission import turn_packet, inside


class Bench:
    def __init__(self,c):
        self.c=c
        self.pending=np.zeros(4)
        self.phase="settled"
        self.stop=None
        self.times=np.array(c.get("times",[3,4,15,16,27,30,35]))*20
        self.sign=c["sign"]
        self.cut=False

    def step(self,k,p,rx,frame,hu,ref,nav,radius):
        c=self.c
        issued=self.pending.copy()
        phase=self.phase
        why=None
        if not (inside(*p) and -2.1<p[0]<7.1 and abs(p[1])<1.21):
            why="workspace"
        elif abs(p[2])>np.deg2rad(65):
            why="attitude"
        if why and self.stop is None:
            self.stop=k
        events=[] if k else [dict(event="dry_permit",first=1,last=c["timeout"]*20-1)]
        if self.stop is not None:
            issued[:]=0
            phase="guard"
            if k==self.stop:
                events.append(dict(event=why))
        j=k+1
        state=np.searchsorted(self.times,j,side="right")
        self.phase=["settle","lead","initial","release","reverse","straight","brake","brake"][state]
        v=c["v"] if 1<=state<=5 else 0.
        yaw=c["w"]*(1 if state==2 else -1 if state==4 else 0)
        if self.stop is not None:
            v=yaw=0.
        self.pending=turn_packet(v,yaw,radius)
        end=("safety_brake" if self.stop is not None and j>=min(self.stop+100,c["timeout"]*20) else
             "bench_end" if j>=c["timeout"]*20 else "")
        return issued,dict(phase=phase,nav=v,yaw=yaw,ref=v,src="bench",events=events,task=0,
                           request_delta=yaw*.159/radius,queued=self.pending.tolist(),issued=k-1,done=end)
