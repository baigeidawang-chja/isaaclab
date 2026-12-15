"""Extra3B diagnostics; never feed physics truth back to the clock scheduler."""

import json
import numpy as np
from .ground_stop import GroundRecorder
from .recording import CsvStream
from .protocol import WHEELS
from .slope_strip import frame


class BrakeRecorder(GroundRecorder):
    def __init__(self, scene, sim, p, out, criteria, scheduler, grade):
        super().__init__(scene, sim, p, out, criteria)
        self.scheduler = scheduler
        self.rotation = frame(grade)
        self.brake_log = CsvStream(self.output/"brake_commands.csv")
        self.state_log = (self.output/"execution_state.jsonl").open("x")
        self.integral_pre, self.torque_pre = {}, {}
        self.ramp = np.zeros(4)

    def before_write(self):
        super().before_write()
        servo = self.robot.actuators["wheels"]
        for w in WHEELS:
            i = servo.joint_names.index(self.joint_names[w])
            self.integral_pre[w] = float(servo.integral[0,i])
            self.torque_pre[w] = float(servo.torque_state[0,i])

    def physics_extra(self, wheel, row):
        out = super().physics_extra(wheel, row)
        servo = self.robot.actuators["wheels"]
        i = servo.joint_names.index(self.joint_names[wheel])
        out.update(pi_integral_pre_nm=self.integral_pre[wheel], pi_integral_post_nm=float(servo.integral[0,i]),
                   torque_state_pre_nm=self.torque_pre[wheel], original_reference_speed_m_s=self.reference,
                   effective_message_target_rad_s=self.scheduler.active[wheel],
                   first_brake_effect_s=self.scheduler.effects.get(wheel, ""),
                   scheduled_brake_send_s=self.scheduler.send_s if self.scheduler.send_s is not None else "")
        return out

    def truth_extra(self):
        d = self.robot.data
        local = d.root_lin_vel_w[0].cpu().numpy() @ self.rotation
        return dict(world_vz_m_s=float(d.root_lin_vel_w[0,2]), slope_v_m_s=float(local[0]),
                    slope_lateral_v_m_s=float(local[1]), slope_normal_v_m_s=float(local[2]))

    def snapshot(self, t, ramp):
        servo = self.robot.actuators["wheels"]
        self.state_log.write(json.dumps(dict(time_s=t, integral_nm=servo.integral[0].cpu().tolist(),
            torque_state_nm=servo.torque_state[0].cpu().tolist(), ramp_rad_s=ramp.tolist(),
            root_state=self.robot.data.root_state_w[0].cpu().tolist(),
            joint_vel=self.robot.data.joint_vel[0].cpu().tolist(),
            feedback_sequence=self.driver.sequence, feedback_pending=self.driver.pending,
            feedback_latest=self.driver.latest, feedback_last_read=self.driver.last_read_sequence,
            feedback_previous=self.driver.previous, downstream_pending=self.scheduler.pending,
            effective_targets=self.scheduler.active)) + "\n")

    def close(self):
        super().close()
        self.brake_log.close()
        self.state_log.close()

    def flush(self):
        super().flush()
        self.brake_log.flush()
        self.state_log.flush()
