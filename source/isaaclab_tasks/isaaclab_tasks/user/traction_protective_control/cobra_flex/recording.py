"""Separate raw physics diagnostics from quantized deployable protocol feedback."""

import csv
import json
import math
import os
from pathlib import Path
import numpy as np
from .asset import JOINTS
from .protocol import WHEELS, WIRE_FIELDS, decode_feedback, simulate_feedback


class CsvStream:
    def __init__(self, path):
        self.file = Path(path).open("x", newline="")
        self.writer = None
        self.count = 0

    def append(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.count += 1

    def flush(self):
        self.file.flush()
        os.fsync(self.file.fileno())

    def close(self):
        if not self.file.closed:
            self.flush()
            self.file.close()


class CobraRecorder:
    def __init__(self, scene, sim, parameters, output, airborne, asset_mapping=None):
        self.robot, self.sim, self.p = scene["robot"], sim, parameters
        self.airborne, self.output = airborne, Path(output)
        self.joints, self.bodies, self.suspensions = {}, {}, {}
        mapping = asset_mapping or {w: {"joint": JOINTS[w], "body": f"{w}_wheel", "suspension": f"{w}_suspension"} for w in WHEELS}
        self.joint_names = {w: mapping[w]["joint"] for w in WHEELS}
        self.body_paths = {w: f"/World/envs/env_0/Cobra/{mapping[w]['body']}" for w in WHEELS}
        for w, name in self.joint_names.items():
            ids, names = self.robot.find_joints([name], preserve_order=True)
            if names != [name] or len(ids) != 1:
                raise RuntimeError(f"Invalid wheel mapping: {name}: {names}")
            self.joints[w] = ids[0]
            self.bodies[w] = self.robot.find_bodies([mapping[w]["body"]], preserve_order=True)[0][0]
            suspension = mapping[w]["suspension"]
            self.suspensions[w] = self.robot.find_joints([suspension], preserve_order=True)[0][0] if suspension else None
        self.physics = CsvStream(self.output / "physics_steps.csv")
        self.settling = CsvStream(self.output / "settling_physics.csv")
        self.control = CsvStream(self.output / "steps.csv")
        self.feedback = CsvStream(self.output / "feedback.csv")
        self.wire = (self.output / "protocol.jsonl").open("x")
        self.contact_views = {w: sim.physics_sim_view.create_rigid_contact_view(self.body_paths[w]) for w in WHEELS}
        self.initial_root = self.robot.data.root_pos_w[0].cpu().numpy().copy()
        self.initial_angles = {w: float(self.robot.data.joint_pos[0, j]) for w, j in self.joints.items()}
        self.unwrapped_angles = dict(self.initial_angles)
        self.min_clearance, self.max_contact, self.max_root_displacement = math.inf, 0., 0.
        self.last = {}

    def before_write(self):
        d = self.robot.data
        self.pre = {w: {"pre_speed_rad_s": float(d.joint_vel[0, j]),
                        "pre_position_rad": float(d.joint_pos[0, j]),
                        "target_speed_rad_s": float(d.joint_vel_target[0, j])} for w, j in self.joints.items()}

    def after_write(self):
        forces = self.robot.root_physx_view.get_dof_actuation_forces()
        servo = self.robot.actuators["wheels"]
        for w, j in self.joints.items():
            ai = servo.joint_names.index(self.joint_names[w])
            self.pre[w].update(requested_torque_nm=float(self.robot.data.computed_torque[0, j]),
                               limited_torque_nm=float(servo.limited_torque[0, ai]),
                               applied_torque_nm=float(self.robot.data.applied_torque[0, j]),
                               submitted_torque_nm=float(forces[0, j]))
            if abs(self.pre[w]["submitted_torque_nm"] - self.pre[w]["applied_torque_nm"]) > 1e-7:
                raise RuntimeError("Submitted torque differs from actuator output.")

    def after_physics(self, physics_step, control_step, substep, stage_index, dt, settling=False):
        d = self.robot.data
        row_stream = self.settling if settling else self.physics
        for w, j in self.joints.items():
            bid = self.bodies[w]
            center = d.body_pos_w[0, bid].cpu().numpy()
            force = self.contact_views[w].get_net_contact_forces(dt)[0].cpu().numpy()
            post_pos, post_speed = float(d.joint_pos[0, j]), float(d.joint_vel[0, j])
            raw_delta = post_pos-self.pre[w]["pre_position_rad"]
            # PhysX revolute coordinates can wrap by 4*pi. Per-step motion is below pi.
            delta = math.atan2(math.sin(raw_delta), math.cos(raw_delta))
            self.unwrapped_angles[w] += delta
            radius_bound = math.hypot(self.p["geometry"]["wheel_radius_m"], self.p["geometry"]["wheel_width_m"]/2)
            clearance = float(center[2]) - radius_bound
            self.min_clearance = min(self.min_clearance, clearance)
            self.max_contact = max(self.max_contact, float(np.linalg.norm(force)))
            row = {
                "physics_step": physics_step, "control_step": control_step, "substep": substep,
                "stage_index": stage_index, "pre_time_s": physics_step*dt, "post_time_s": (physics_step+1)*dt,
                "dt_s": dt, "wheel": w, "wire_field": WIRE_FIELDS[w], "joint_name": self.joint_names[w], "joint_id": j,
                **self.pre[w], "post_speed_rad_s": post_speed, "post_position_rad": post_pos,
                "raw_position_delta_rad": raw_delta, "position_delta_rad": delta,
                "unwrapped_position_rad": self.unwrapped_angles[w],
                "wheel_x_m": float(center[0]), "wheel_y_m": float(center[1]), "wheel_z_m": float(center[2]),
                "contact_fx_n": float(force[0]), "contact_fy_n": float(force[1]), "contact_fz_n": float(force[2]),
                "contact_force_norm_n": float(np.linalg.norm(force)), "contact_detected": int(np.linalg.norm(force) > 1e-5),
                "clearance_bound_m": clearance,
                "suspension_position_m": float(d.joint_pos[0, self.suspensions[w]]) if self.suspensions[w] is not None else "",
                "iq_a": "", "iq_valid": 0,
            }
            row.update(self.physics_extra(w, row))
            if not math.isfinite(post_speed) or not math.isfinite(post_pos):
                raise RuntimeError("Nonfinite wheel state.")
            row_stream.append(row)
            self.last[w] = row
            if self.airborne and (clearance <= .1 or np.linalg.norm(force) > 1e-5):
                raise RuntimeError(f"Airborne wheel contacted terrain: {w}: {clearance}, {force}")
        displacement = np.linalg.norm(d.root_pos_w[0].cpu().numpy() - self.initial_root)
        self.max_root_displacement = max(self.max_root_displacement, float(displacement))
        if self.airborne and displacement > 1e-5:
            raise RuntimeError("Fixed chassis moved.")

    def physics_extra(self, wheel, row):
        return {}

    def control_extra(self):
        return {}

    def after_control(self, step, stage_index, reference_v, reference_yaw, packet, control_dt):
        d, radius = self.robot.data, self.p["feedback"]["firmware_odometry_diameter_m"] / 2
        time = (step+1)*control_dt
        speeds = {w: self.last[w]["post_speed_rad_s"] for w in WHEELS}
        left = (self.unwrapped_angles["front_left"] - self.initial_angles["front_left"]) * radius
        right = (self.unwrapped_angles["front_right"] - self.initial_angles["front_right"]) * radius
        feedback_packet = simulate_feedback(speeds, left, right, self.p["feedback"]["voltage_v"])
        fb = decode_feedback(feedback_packet, time)
        self.wire.write(json.dumps({"command_time_s": step*control_dt, "tx": packet,
                                    "receive_time_s": time, "rx": feedback_packet}) + "\n")
        feedback_row = {"step": step, "receive_time_s": time, **feedback_packet,
                        "left_odometry_m": fb.left_odometry_m, "right_odometry_m": fb.right_odometry_m,
                        "voltage_v": fb.voltage_v, "source": "simulation_protocol_emulator"}
        for w in WHEELS:
            feedback_row[f"{w}_speed_rad_s"] = fb.wheel_speed_rad_s[w]
            feedback_row[f"{w}_iq_a"] = ""
            feedback_row[f"{w}_iq_valid"] = 0
        self.feedback.append(feedback_row)
        row = {"step": step, "stage_index": stage_index, "command_time_s": step*control_dt, "sample_time_s": time,
               "reference_v_m_s": reference_v, "reference_yaw_rate_rad_s": reference_yaw,
               "actual_body_vx_m_s": float(d.root_lin_vel_b[0, 0]), "actual_body_vy_m_s": float(d.root_lin_vel_b[0, 1]),
               "actual_world_vx_m_s": float(d.root_lin_vel_w[0, 0]), "actual_world_vy_m_s": float(d.root_lin_vel_w[0, 1]),
               "actual_heading_rad": float(d.heading_w[0]), "actual_yaw_rate_rad_s": float(d.root_ang_vel_b[0, 2]),
               "actual_world_x_m": float(d.root_pos_w[0, 0]), "actual_world_y_m": float(d.root_pos_w[0, 1]),
               "ground_truth_role": "offline_only_not_control_input"}
        for w, j in self.joints.items():
            row[f"target_{w}_rad_s"] = self.last[w]["target_speed_rad_s"]
            row[f"actual_{w}_rad_s"] = self.last[w]["post_speed_rad_s"]
            row[f"submitted_torque_{w}_nm"] = self.last[w]["submitted_torque_nm"]
        row.update(self.control_extra())
        self.control.append(row)
        if step % 20 == 19:
            self.flush()

    def flush(self):
        for stream in (self.physics, self.settling, self.control, self.feedback):
            stream.flush()
        self.wire.flush()
        os.fsync(self.wire.fileno())

    def close(self):
        for stream in (self.physics, self.settling, self.control, self.feedback):
            stream.close()
        if not self.wire.closed:
            self.wire.flush()
            self.wire.close()
