"""Per-wheel Cobra variant. No preset policy or intervention clock in this environment."""
import numpy as np
import torch
from gymnasium.spaces import Box

from . import slope_strip
from .critical_passage import SPEC as ORIGINAL, demand
from .coordination import HISTORY, WIDTH, boundary, frame, reward, stack
from .patrol import navigation, command, SUB, CONTROL
from .patrol_env import PatrolEnv


class CoordinationEnv(PatrolEnv):
    def terrain_config(self):
        cfg = slope_strip.settings()
        cfg["conditions"].update(ORIGINAL["materials"])
        return cfg

    def __init__(self,cases,data_root,output,evaluation):
        super().__init__(cases,data_root,output,detailed=True,evaluation=evaluation)
        n = self.num_envs
        self.sent = np.zeros((n,4))
        self.ramp = np.zeros_like(self.sent)
        self.prev = np.ones_like(self.sent)
        self.frames = np.zeros((n,HISTORY,WIDTH),np.float32)
        self.observation_space = Box(-np.inf,np.inf,shape=(WIDTH*HISTORY,),dtype=np.float32)
        self.action_space = Box(0.,1.,shape=(4,),dtype=np.float32)
        self.good = np.zeros(n,int)
        self.recovered = np.zeros(n,bool)
        self.reentered = np.zeros(n,bool)
        self.settling = []

    def reset_idx(self, indices):
        super().reset_idx(indices)
        self.good[indices] = 0
        self.recovered[indices] = self.reentered[indices] = False

    def _observe(self):
        self.ref = demand(self.tick,"B1",149)
        self.pos = self._position()
        self.error = self.goal-(self.pos-self.origin)
        self.raw_nav,self.nav = navigation(self.ref,self.error)
        imu = self.scene["imu"].data
        self.imu = torch.stack((imu.lin_acc_b[:,0],imu.ang_vel_b[:,2]),1).cpu().numpy()
        rows = [frame(k*CONTROL,r,v,s,x,p.row) for k,r,v,s,x,p in
                zip(self.tick,self.ref,self.nav,self.sent,self.imu,self.receiver)]
        self.frames = stack(self.frames,rows,self.tick>=0)
        assert np.isfinite(self.frames).all()
        return torch.as_tensor(self.frames.reshape(self.num_envs,-1),device=self.device)

    def _advance(self, desired):
        super()._advance(np.broadcast_to(desired[:,None],self.sent.shape) if desired.ndim==1 else desired)
        if not self.tick.any() or not (self.tick<0).all():
            return
        if len(self.settling)<20:
            self.settling.append(self.last_raw)

    def transition(self, actions):
        a = np.asarray(actions,float).copy()
        assert a.shape==self.sent.shape and ((0<=a)&(a<=1)).all()
        t = self.tick.copy()
        active = (t>=0)&~self.done
        a[~active] = 1.
        ref,nav,before = self.ref,self.nav,self.pos
        velocity = nav[:,None]*a
        velocity[~active] = 0.
        self.sent[:] = command(velocity,self.radius)
        self._advance(self.sent)
        self.tick += 1
        pos = self._position()
        self.origin[self.tick==0] = pos[self.tick==0]
        self.goal += ref*CONTROL*active
        dx = pos-before
        inside = (self.raw["wheel_s"]>=2.30).all(axis=2)
        edge = boundary(self.last_raw)
        if (edge.any(0)&(t<0)).any():
            raise ValueError("Invalid settling state")
        ids = t[None,:]*SUB + np.arange(1,101)[:,None]
        crossing = np.where(inside,ids,np.inf).min(0)
        limit = np.minimum(150000,np.maximum(60000,np.minimum(crossing,self.exit_tick)+4000))
        lost = (edge & (ids<=limit)).any(0)&active
        first = np.isinf(self.exit_tick)&np.isfinite(crossing)&active&~lost
        self.exit_tick[first] = crossing[first]
        back = ((ids>self.exit_tick)&(ids<=limit)&~inside).any(0)&active&~lost&~self.reentered
        self.reentered |= back
        good = (active & ~lost & ~self.reentered & (t*SUB>=self.exit_tick)
                & (self.tick*SUB<=limit) & (np.abs(dx/CONTROL-.20)<=.01+1e-12))
        self.good = (self.good+1)*good
        restored = (self.good>=20)&~self.recovered
        self.recovered |= restored
        term = active & (lost | (self.tick*SUB>=np.maximum(60000,self.exit_tick+4000)))
        trunc = active & ~term & (self.tick>=1500)
        self.done |= term|trunc
        parts = reward(dx,ref,a,self.prev,first,restored,back,lost)*active[:,None]
        for i in np.flatnonzero(active):
            self.receiver[i].update(t[i],self.raw["omega"][:,i],self.raw["submitted"][:,i])
        self.prev[active]=a[active]
        info = dict(tick=t,active=active,term=term,trunc=trunc,parts=parts,dx=dx,edge=lost,
                    v=velocity,sent=self.sent.copy(),pos=pos,exit_step=self.exit_tick.copy(),
                    full=restored,first=first,back=back)
        obs = self._observe()
        if not self.evaluation and self.done.any():
            reset = np.flatnonzero(self.done)
            # Final timeout observation precedes the partial reset. Other histories shift only once.
            info["final_observation"]=obs.clone()
            self.reset_idx(reset)
            self.pos[reset] = self._position()[reset]
            self.origin[reset] = self.pos[reset]
            for field in (self.ref,self.nav,self.raw_nav,self.error):
                field[reset]=0.
            obs[reset]=0.
            assert not self.servo.integral[reset].any() and not self.servo.count[reset].any()
        return obs,info
