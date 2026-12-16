"""Explicit 4A2B envelope-only candidate. Not a measured FOC model."""
import math
import torch
from isaaclab.utils import configclass
from .review_servo import SampledCobraSpeedServo, SampledCobraSpeedServoCfg


class ConstantLowSpeedServo(SampledCobraSpeedServo):
    def compute(self,control_action,joint_pos,joint_vel):
        update=self.review_count%self.review_stride==0
        self.review_count+=1
        if update:
            p=self.cfg.parameters;dt=self.cfg.physics_dt_s
            drive=p['torque_limit_nm']*((p['no_load_speed_rad_s']-joint_vel.abs())/
                (p['no_load_speed_rad_s']-self.cfg.knee_rad_s)).clamp(0.,1.)
            cap=torch.full_like(joint_vel,p['torque_limit_nm'])
            self.actual_upper=torch.where(joint_vel>0,drive,cap)
            self.actual_lower=torch.where(joint_vel<0,-drive,-cap)
            error=control_action.joint_velocities-joint_vel
            requested=p['kp_nm_per_rad_s']*error+self.integral
            self.limited_torque=requested.clamp(self.actual_lower,self.actual_upper)
            self.integral+=dt*(p['ki_nm_per_rad']*error+(self.limited_torque-requested)/p['antiwindup_time_s'])
            self.torque_state+=(-math.expm1(-dt/p['response_time_s']))*(self.limited_torque-self.torque_state)
            self.computed_effort=requested
            self.applied_effort=self.torque_state.clone()
        control_action.joint_efforts=self.applied_effort
        control_action.joint_positions=None
        control_action.joint_velocities=None
        return control_action


@configclass
class ConstantLowSpeedServoCfg(SampledCobraSpeedServoCfg):
    class_type: type = ConstantLowSpeedServo
    knee_rad_s: float = 8.
