"""Explicit assumed wheel-speed servo, without invented q-axis current feedback."""

import math
import torch
from isaaclab.actuators import ActuatorBase, ActuatorBaseCfg
from isaaclab.utils import configclass


class CobraSpeedServo(ActuatorBase):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.integral = torch.zeros_like(self.computed_effort)
        self.torque_state = torch.zeros_like(self.computed_effort)
        self.limited_torque = torch.zeros_like(self.computed_effort)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for tensor in (self.integral, self.torque_state, self.computed_effort, self.applied_effort, self.limited_torque):
            tensor[ids] = 0.

    def compute(self, control_action, joint_pos, joint_vel):
        p, dt = self.cfg.parameters, self.cfg.physics_dt_s
        error = control_action.joint_velocities - joint_vel
        requested = p["kp_nm_per_rad_s"] * error + self.integral
        cap, speed = p["torque_limit_nm"], p["no_load_speed_rad_s"]
        upper = cap * (1 - joint_vel / speed).clamp(0., 1.)
        lower = -cap * (1 + joint_vel / speed).clamp(0., 1.)
        self.limited_torque = requested.clamp(lower, upper)
        self.integral += dt * (p["ki_nm_per_rad"] * error +
                              (self.limited_torque - requested) / p["antiwindup_time_s"])
        alpha = -math.expm1(-dt / p["response_time_s"])
        self.torque_state += alpha * (self.limited_torque - self.torque_state)
        self.computed_effort = requested
        self.applied_effort = self.torque_state.clone()
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class CobraSpeedServoCfg(ActuatorBaseCfg):
    class_type: type = CobraSpeedServo
    parameters: dict = {}
    physics_dt_s: float = 0.01
    stiffness: float = 0.0
    damping: float = 0.0
