"""Numerical-study-only zero-order hold of the unchanged Cobra speed servo."""

from .actuator import CobraSpeedServo, CobraSpeedServoCfg
from isaaclab.utils import configclass


class SampledCobraSpeedServo(CobraSpeedServo):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.review_count = 0
        self.review_stride = round(cfg.physics_dt_s / cfg.solver_dt_s)
        if self.review_stride < 1 or abs(self.review_stride*cfg.solver_dt_s-cfg.physics_dt_s)>1e-10:
            raise ValueError("Servo period must be an integer multiple of physics dt")

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.review_count = 0

    def compute(self, control_action, joint_pos, joint_vel):
        update = self.review_count % self.review_stride == 0
        self.review_count += 1
        if update:
            return super().compute(control_action, joint_pos, joint_vel)
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class SampledCobraSpeedServoCfg(CobraSpeedServoCfg):
    class_type: type = SampledCobraSpeedServo
    solver_dt_s: float = .0005
