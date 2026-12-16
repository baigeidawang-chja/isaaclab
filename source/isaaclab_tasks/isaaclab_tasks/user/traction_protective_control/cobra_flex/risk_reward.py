"""Training-only truth path. No risk inference imports this module."""
import numpy as np

from .risk_stop import tolerance

PARTS = ("reverse", "switch", "edge", "progress", "demand_loss", "false_stop", "exit",
         "early", "crossing", "brake", "slowdown", "confirm", "hold", "break")


def value(danger, dx, goal, switch, edge, stop, exit_event, before_front, crossing, first_brake,
          deceleration, confirmed, margin, held, interrupted):
    """SI units throughout, with weights fixed in risk_stop.json."""
    dx = np.where(edge, 0., dx)
    normal = ~danger
    return np.column_stack((
        -20*(-dx).clip(0), -.10*switch, -120.*edge,
        10*np.minimum(dx.clip(0),goal)*(normal|before_front),
        -10*(goal-dx).clip(0)*normal, -.5*stop*normal, 25.*exit_event*normal,
        -1.*stop*before_front*danger, -35.*crossing*danger, 3.*first_brake*danger,
        .5*deceleration*danger, (20+40*margin.clip(0))*confirmed*danger,
        .10*held*danger, -25.*interrupted*danger))


class RewardPath:
    """Integer consecutive physical samples; 1001 endpoints span exactly 0.500 s."""
    def __init__(self,n):
        self.previous = np.zeros(n,bool)
        self.front = np.zeros(n,bool)
        self.eligible = np.zeros(n,bool)
        self.count = np.zeros(n,int)
        self.confirmed = np.zeros(n,bool)
        self.failed = np.zeros(n,bool)
        self.brake_bonus = np.zeros(n,bool)

    def update(self, env, z):
        x, yaw, axis = env.last_raw, env.yaw, env.tangent
        active = z["moving"]
        prior = z["entered_before"]
        front = prior[:,0]
        rear = (x[:,:,5:7] >= .30).any((0,2))
        inside = front & ~prior[:,1]
        stop = z["applied"]
        switch = stop != self.previous
        self.previous[:] = stop
        self.eligible |= z["first"] & self.front & inside
        self.front[:] = inside
        self.eligible &= stop & ~rear & ~z["lost"]
        v = np.abs(x[:,:,7:10].astype(float)@axis)
        v0 = np.abs(z["raw_before"][:,7:10].astype(float)@axis)
        decel = np.clip((v0-v[-1])/.10,0.,1.)*self.eligible
        brake = (decel>0) & ~self.brake_bonus
        self.brake_bonus |= brake
        good = tolerance(x,yaw,axis) & self.eligible
        # Include a qualifying run ending before the end of this tick.
        prefix = np.where(good.all(0),len(good),(~good).argmax(0))
        tail = np.where(good.all(0),self.count+len(good),(~good[::-1]).argmax(0))
        new = (self.count+prefix>=1001) & ~self.confirmed
        self.confirmed |= new
        self.count = tail
        broken = self.confirmed & ~self.failed & ~good.all(0)
        self.failed |= broken
        held = self.confirmed & ~self.failed
        margin = .30-x[:,:,5:7].astype(float).max((0,2))
        parts = value(env.danger,z["dx"],z["ref"]*.05,switch,z["lost"],stop,z["exit"],~front,
                      rear & ~prior[:,1],brake,decel,new,margin,held,broken)
        parts *= active[:,None]
        info = dict(window=inside,attempt=inside&stop,confirmation=new,holding=held.copy(),
                    hold_break=broken,front=front.copy(),rear=prior[:,1]|rear,margin=margin)
        reset = z["term"] | z["trunc"]
        for field in vars(self).values():
            field[reset] = 0
        return parts, info
