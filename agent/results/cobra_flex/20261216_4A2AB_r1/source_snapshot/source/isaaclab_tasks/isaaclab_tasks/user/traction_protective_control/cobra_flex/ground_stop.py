"""Node1 free five-body straight/stop replay, with a separate driver-format data path."""

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationCfg, SimulationContext
from isaacsim.core.utils.stage import get_current_stage
from .config import five_body_scene_config, load_config
from .five_body_asset import audit_source, MAPPING
from .protocol import WHEELS, encode_wheels, decode_command
from .recording import CobraRecorder, CsvStream
from .timed_feedback import TimedWheelFeedback


class GroundRecorder(CobraRecorder):
    def __init__(self, scene, sim, parameters, output, criteria):
        super().__init__(scene, sim, parameters, output, False, asset_mapping=MAPPING)
        self.criteria = criteria
        self.imu = scene["imu"]
        self.truth = CsvStream(self.output/"physics_truth.csv")
        self.deploy = CsvStream(self.output/"deployment_observations.csv")
        self.candidate = CsvStream(self.output/"candidate_feedback_packets.csv")
        self.driver = TimedWheelFeedback(criteria["feedback"])
        self.message = dict.fromkeys(WHEELS, 0.)
        self.reference = 0.
        self.planner_status = "stationary_command"

    def physics_extra(self, wheel, row):
        return {"message_target_rad_s": self.message[wheel],
                "model_request_equivalent_current_a": row["requested_torque_nm"]/self.criteria["equivalent_kt_nm_per_a"],
                "model_output_equivalent_current_a": row["submitted_torque_nm"]/self.criteria["equivalent_kt_nm_per_a"],
                "torque_saturated": int(abs(row["requested_torque_nm"]-row["limited_torque_nm"]) > self.criteria["saturation_tolerance_nm"]),
                "current_source": "model_derived_not_Iq", "external_load_axle_nm": 0.}

    def after_physics(self, physics_step, control_step, substep, stage_index, dt, settling=False):
        super().after_physics(physics_step, control_step, substep, stage_index, dt, settling)
        imu = self.imu.data
        if settling:
            return
        timestamp = (physics_step+1)*dt
        d = self.robot.data
        row = {"physics_step": physics_step, "control_step": control_step, "substep": substep,
               "stage_index": stage_index, "pre_time_s": physics_step*dt, "post_time_s": timestamp,
               "reference_speed_m_s": self.reference, "body_vx_m_s": float(d.root_lin_vel_b[0,0]),
               "body_vy_m_s": float(d.root_lin_vel_b[0,1]), "world_vx_m_s": float(d.root_lin_vel_w[0,0]),
               "world_vy_m_s": float(d.root_lin_vel_w[0,1]), "world_x_m": float(d.root_pos_w[0,0]),
               "world_y_m": float(d.root_pos_w[0,1]), "world_z_m": float(d.root_pos_w[0,2]),
               "com_world_x_m": float(d.root_com_state_w[0,0]),
               "com_world_y_m": float(d.root_com_state_w[0,1]),
               "com_world_z_m": float(d.root_com_state_w[0,2]),
               "heading_rad": float(d.heading_w[0]), "body_yaw_rate_rad_s": float(d.root_ang_vel_b[0,2]),
               "imu_ax_m_s2": float(imu.lin_acc_b[0,0]), "imu_ay_m_s2": float(imu.lin_acc_b[0,1]),
               "imu_az_m_s2": float(imu.lin_acc_b[0,2]), "imu_yaw_rate_rad_s": float(imu.ang_vel_b[0,2]),
               "role": "offline_physics_truth_not_controller_input"}
        row.update(self.truth_extra())
        if not all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
            raise RuntimeError("Nonfinite body or IMU sample")
        self.truth.append(row)
        speeds = {w: self.last[w]["post_speed_rad_s"] for w in WHEELS}
        currents = {w: self.last[w]["model_output_equivalent_current_a"] for w in WHEELS}
        for packet in self.driver.advance(timestamp, speeds, currents):
            self.candidate.append(packet)

    def control_extra(self):
        return {f"message_target_{w}_rad_s": self.message[w] for w in WHEELS}

    def truth_extra(self):
        return {}

    def after_control(self, step, stage_index, reference_v, reference_yaw, packet, control_dt):
        super().after_control(step, stage_index, reference_v, reference_yaw, packet, control_dt)
        timestamp = (step+1)*control_dt
        imu = self.imu.data
        # Explicit whitelist: no body velocity, orientation, contacts or material in this interface.
        row = {"step": step, "observation_time_s": timestamp, "command_time_s": step*control_dt,
               "reference_speed_m_s": reference_v, "reference_yaw_rate_rad_s": reference_yaw,
               "planner_status": self.planner_status, "status_source": "command_schedule_not_safety_estimate",
               "imu_sample_time_s": timestamp, "imu_receive_time_s": timestamp, "imu_valid": 1,
               "imu_fresh": 1, "imu_age_s": 0., "imu_ax_m_s2": float(imu.lin_acc_b[0,0]),
               "imu_yaw_rate_rad_s": float(imu.ang_vel_b[0,2]),
               "imu_source": "ideal_simulated_sensor_not_hardware_calibrated",
               "candidate_current_source": "model_torque_divided_by_Kt_not_actual_Iq"}
        for w in WHEELS:
            row[f"{w}_command_rad_s"] = self.message[w]
            row[f"{w}_ramped_command_rad_s"] = self.last[w]["target_speed_rad_s"]
        row.update(self.driver.observe(timestamp))
        self.deploy.append(row)

    def flush(self):
        super().flush()
        for stream in (self.truth, self.deploy, self.candidate): stream.flush()

    def close(self):
        super().close()
        for stream in (self.truth, self.deploy, self.candidate): stream.close()


def runtime_audit(robot, recorder, source, expected_wheel_materials=None, expected_ground_materials=None):
    view, stage = robot.root_physx_view, get_current_stage()
    if robot.is_fixed_base or robot.num_bodies != 5 or robot.num_joints != 4:
        raise RuntimeError("Expected free-base five-body four-joint articulation")
    audit = {"source": source, "fixed_base": robot.is_fixed_base, "joint_names": robot.joint_names,
             "servo_parameters": robot.actuators["wheels"].cfg.parameters,
             "servo_physics_dt_s": robot.actuators["wheels"].cfg.physics_dt_s,
             "body_names": robot.body_names, "mass_sum_kg": float(view.get_masses().sum()),
             "joint_stiffness": view.get_dof_stiffnesses()[0].cpu().tolist(),
             "joint_damping": view.get_dof_dampings()[0].cpu().tolist(), "wheels": {}, "collisions": []}
    for wheel, jid in recorder.joints.items():
        bid = recorder.bodies[wheel]
        prim = stage.GetPrimAtPath(f"/World/envs/env_0/Cobra/Joints/{MAPPING[wheel]['joint']}")
        if prim.HasAPI(UsdPhysics.DriveAPI, "angular") or float(view.get_dof_stiffnesses()[0,jid]) != 0 or float(view.get_dof_dampings()[0,jid]) != 0:
            raise RuntimeError("Duplicate implicit wheel drive")
        inertia = view.get_inertias()[0,bid].cpu().numpy().reshape(3,3)
        if not np.isclose(inertia[1,1], source["wheels"][wheel]["axle_inertia_kg_m2"], rtol=1e-5):
            raise RuntimeError("Wheel inertia changed")
        audit["wheels"][wheel] = {"joint_name": MAPPING[wheel]["joint"], "joint_id": jid,
            "body_name": MAPPING[wheel]["body"], "body_id": bid, "axis_body": [0,1,0], "forward_sign": 1,
            "axle_inertia_kg_m2": float(inertia[1,1]), "armature_kg_m2": float(view.get_dof_armatures()[0,jid]),
            "solver_velocity_limit_rad_s": float(view.get_dof_max_velocities()[0,jid]),
            "solver_effort_limit_nm": float(view.get_dof_max_forces()[0,jid]), "usd_velocity_drive_active": False}
    seen_wheels = set()
    for root in ("/World/envs/env_0/Cobra", "/World/ground"):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if not prim.HasAPI(UsdPhysics.CollisionAPI): continue
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            api = UsdPhysics.MaterialAPI(mat.GetPrim())
            entry = {"collision": str(prim.GetPath()), "material": str(mat.GetPath()),
                     "static_friction": api.GetStaticFrictionAttr().Get(),
                     "dynamic_friction": api.GetDynamicFrictionAttr().Get(),
                     "combine": PhysxSchema.PhysxMaterialAPI(mat.GetPrim()).GetFrictionCombineModeAttr().Get()}
            expected = [.8, .6]
            if expected_ground_materials is not None and root == "/World/ground":
                expected = expected_ground_materials[str(prim.GetPath())]
            if expected_wheel_materials is not None:
                for wheel, mapping in MAPPING.items():
                    if str(prim.GetPath()).startswith(f"/World/envs/env_0/Cobra/{mapping['body']}/"):
                        expected = expected_wheel_materials[wheel]
                        entry["wheel"] = wheel
                        seen_wheels.add(wheel)
            if not np.allclose([entry["static_friction"], entry["dynamic_friction"]], expected) or entry["combine"] != "min":
                raise RuntimeError(f"Expected material {expected}/min not active: {entry}")
            audit["collisions"].append(entry)
    if not audit["collisions"]: raise RuntimeError("No collision geometry found")
    if expected_wheel_materials is not None and seen_wheels != set(WHEELS):
        raise RuntimeError("Missing per-wheel collision material audit")
    return audit


def run(args):
    started = time.monotonic()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    module = Path(__file__).parent
    repo = module.parents[5]
    criteria = json.loads((module/"ground_stop_criteria.json").read_text())
    axle_scene = args.scenario in ("axle_traction", "axle_probe")
    probe, strip, seal = None, None, None
    margin = args.scenario == 'traction_margin'
    length_scene = args.scenario == 'strip_length'
    motion = args.scenario in ("motion_demand", "traction_margin", "strip_length")
    review = args.scenario in ("brake_hold_review", "motion_demand", "traction_margin", "strip_length")
    brake = args.scenario in ("brake_window", "brake_hold_review", "motion_demand", "traction_margin", "strip_length")
    slope = args.scenario in ("slope_strip", "brake_window", "brake_hold_review", "motion_demand", "traction_margin", "strip_length")
    motion_log, exit_time = None, None
    if motion:
        from . import motion_demand
        from .protocol import WIRE_FIELDS
        (out/"motion_demand.json").write_bytes((module/"motion_demand.json").read_bytes())
        motion_log = CsvStream(out/"command_mapping.csv")
    scheduler = None
    if brake:
        from . import brake_window
        from .brake_recording import BrakeRecorder
        brake_cfg = brake_window.settings()
        scheduler = brake_window.BrakeSchedule(args.brake_send_s, args.brake_delay_mode, brake_cfg)
        (out/"brake_window.json").write_bytes((module/"brake_window.json").read_bytes())
        if review:
            (out/"brake_hold_review.json").write_bytes((module/"brake_hold_review.json").read_bytes())
    if args.scenario == "long_strip":
        from . import long_strip
        strip = long_strip.settings()
        (out/"long_strip.json").write_bytes((module/"long_strip.json").read_bytes())
    if slope:
        from . import slope_strip, long_strip
        strip = slope_strip.settings()
        if length_scene:
            from . import strip_length
            strip = strip_length.scene_settings(args.length_case)
            (out/'strip_length.json').write_bytes((module/'strip_length.json').read_bytes())
            (out/'slope_strip.json').write_text(json.dumps(strip,indent=2))
        elif margin:
            from . import traction_margin
            strip = traction_margin.scene_settings(args.traction_case)
            (out/'traction_margin.json').write_bytes((module/'traction_margin.json').read_bytes())
            (out/'slope_strip.json').write_text(json.dumps(strip,indent=2))
        else:
            (out/"slope_strip.json").write_bytes((module/"slope_strip.json").read_bytes())
    if args.scenario == "axle_probe":
        from . import axle_probe
        probe = axle_probe.settings()
        (out/"probe_criteria.json").write_bytes((module/"axle_probe.json").read_bytes())
    if axle_scene or strip:
        from . import axle_traction
    if axle_scene:
        (out/"axle_traction_criteria.json").write_bytes((module/"axle_traction.json").read_bytes())
    (out/"criteria.json").write_text(json.dumps(criteria, indent=2))
    (out/"invocation.json").write_text(json.dumps(sys.argv, indent=2))
    sources = list(module.glob("*.py"))+list(module.glob("*.json"))+[repo/"scripts/user/eval_cobra_flex.py", repo/"AGENTS.md", repo/"agent/objectives.md"]
    hashes = {}
    for path in sources:
        key = str(path.relative_to(repo))
        dest = out/"source_snapshot"/key
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out/"source_hashes.json").write_text(json.dumps(hashes, indent=2))
    provenance = {"commit": subprocess.check_output(["git","rev-parse","HEAD"], cwd=repo,text=True).strip(),
                  "branch": subprocess.check_output(["git","branch","--show-current"],cwd=repo,text=True).strip(),
                  "status": subprocess.check_output(["git","status","--short"],cwd=repo,text=True),
                  "gpu": subprocess.check_output(["nvidia-smi"],text=True), "start_unix_s": time.time()}
    (out/"provenance.json").write_text(json.dumps(provenance,indent=2))
    (out/"tracked_changes.patch").write_bytes(subprocess.check_output(["git","diff","--","AGENTS.md","agent/objectives.md","scripts/user/eval_cobra_flex.py",str(module.relative_to(repo))],cwd=repo))
    recorder, sim = None, None
    try:
        if brake:
            if args.slope_condition == "oil":
                seal = brake_window.validate_seal(args.dry_seal, args.grade_percent, args.initial_s_offset,
                                                 args.brake_send_s, args.brake_delay_mode)
                if margin:
                    traction_margin.validate_dry_seal(args.dry_seal,args.traction_case)
                if length_scene:
                    strip_length.validate_dry_seal(args.dry_seal,args.length_case)
                if motion and json.loads(args.dry_seal.read_text())['motion_demand'] != args.motion_demand:
                    raise RuntimeError('Dry seal belongs to a different motion demand')
                (out/"dry_approval.json").write_text(json.dumps(seal, indent=2))
        elif slope and (args.slope_condition == "oil" or args.dry_seal is not None):
            seal = slope_strip.validate_seal(args.dry_seal, strip, args.grade_percent, args.initial_s_offset)
            (out/"dry_approval.json").write_text(json.dumps(seal, indent=2))
        elif strip and (args.strip_condition != "A" or args.dry_seal is not None):
            seal = long_strip.validate_seal(args.dry_seal, strip)
            (out/"dry_approval.json").write_text(json.dumps(seal, indent=2))
        source = audit_source(args.five_body_usd)
        if source["usd_sha256"] != criteria["usd_sha256"]:
            raise RuntimeError("USD differs from the frozen single-wheel experiment")
        (out/"source_asset_audit.json").write_text(json.dumps(source,indent=2))
        base = load_config(args.variant, args.physics_dt)
        p = {"variant": base["variant"], "actuator": base["actuator"], "simulation": base["simulation"], "feedback": base["feedback"],
             "geometry": {"wheel_radius_m": source["wheels"]["front_left"]["radius_m"],
                          "wheel_width_m": source["wheels"]["front_left"]["width_m"],
                          "wheelbase_m": source["wheelbase_m"], "physical_track_m": source["physical_track_m"],
                          "total_mass_kg": source["mass_sum_kg"], "source": "supplied_USD_not_procedural_asset"},
             "observation_timing": criteria["feedback"], "current_status": criteria["current_status"]}
        (out/"config.json").write_text(json.dumps(p,indent=2))
        if axle_scene or strip:
            if review:
                import copy
                normalized = copy.deepcopy(p)
                normalized["simulation"]["physics_dt_s"] = .001
                reference_audit = axle_traction.reference_check(normalized, source, args.actuator_reference)
                reference_audit.update(review_physics_dt_s=args.physics_dt,
                                       allowed_difference="physics timestep only; actuator parameters unchanged")
            else:
                reference_audit = axle_traction.reference_check(p, source, args.actuator_reference)
            (out/"reference_audit.json").write_text(json.dumps(reference_audit, indent=2))
        dt, control_dt = args.physics_dt, criteria["control_dt_s"]
        decimation = round(control_dt/dt)
        stages = criteria["smoke_stages_s"] if args.ground_smoke else criteria["formal_stages_s"]
        if probe:
            stages = [s["duration_s"] for s in probe["stages"]]
        if strip:
            stages = [s["duration_s"] for s in strip["stages"]]
        boundaries = np.cumsum([0.]+stages)
        duration = float(boundaries[-1])
        if brake:
            duration = (args.brake_send_s + (args.review_hold_s if review else brake_cfg["post_send_observation_s"])
                        if args.brake_send_s is not None else duration)
            if args.brake_smoke:
                duration = 2.0
        if motion:
            duration = motion_demand.settings()['maximum_duration_s']
        events = [{"time_s": float(t), "name": name} for t,name in zip(boundaries, ["stationary_command","straight_command","stop_command","evaluation_end"])]
        if probe:
            events = [{"time_s": float(t), "name": name} for t, name in zip(boundaries, [s["name"] for s in probe["stages"]]+["evaluation_end"])]
        if strip:
            events = [{"time_s": float(t), "name": name} for t, name in zip(boundaries, [s["name"] for s in strip["stages"]]+["evaluation_end"])]
        (out/"events.json").write_text(json.dumps(events,indent=2))
        torch.manual_seed(criteria["seed"]); np.random.seed(criteria["seed"])
        sim = SimulationContext(SimulationCfg(dt=dt, device=args.device, render_interval=decimation))
        sim.set_camera_view([1.2,-1.2,.7], [.45,0.,.08])
        cfg = five_body_scene_config(p, args.five_body_usd.resolve(), airborne=False)
        servo_dt = args.review_servo_period_s or dt if review else dt
        if review and servo_dt != dt:
            from .review_servo import SampledCobraSpeedServoCfg
            original_servo = cfg.robot.actuators["wheels"]
            cfg.robot.actuators["wheels"] = SampledCobraSpeedServoCfg(
                joint_names_expr=original_servo.joint_names_expr,
                parameters=original_servo.parameters, physics_dt_s=servo_dt, solver_dt_s=dt,
                effort_limit=original_servo.effort_limit, velocity_limit=original_servo.velocity_limit,
                effort_limit_sim=original_servo.effort_limit_sim,
                velocity_limit_sim=original_servo.velocity_limit_sim,
                armature=original_servo.armature, friction=original_servo.friction)
        if strip:
            cfg.ground = None
            cfg.robot.init_state.pos = (args.initial_x_offset, 0., .002)
        if slope:
            cfg.robot.init_state.pos = tuple(slope_strip.frame(args.grade_percent) @ [args.initial_s_offset, 0., .002])
            cfg.robot.init_state.rot = slope_strip.quaternion(args.grade_percent)
        scene = InteractiveScene(cfg)
        expected = axle_traction.bind_axle_materials(args.traction_group) if axle_scene else None
        if slope:
            ground_expected = slope_strip.spawn_tiles(strip, args.slope_condition, args.grade_percent)
        else:
            ground_expected = long_strip.spawn_tiles(strip, args.strip_condition) if strip else None
        if strip:
            expected = dict.fromkeys(WHEELS, [.8, .6])
        sim.reset()
        robot = scene["robot"]
        robot.write_joint_state_to_sim(torch.zeros_like(robot.data.joint_pos), torch.zeros_like(robot.data.joint_vel))
        scene.reset(); sim.forward()
        recorder = (BrakeRecorder(scene, sim, p, out, criteria, scheduler, args.grade_percent) if brake
                    else GroundRecorder(scene, sim, p, out, criteria))
        audit = runtime_audit(robot, recorder, source, expected, ground_expected)
        if axle_scene or strip:
            audit["physx_wheel_materials"] = axle_traction.audit_physx_materials(robot, expected)
            old_audit = json.loads((args.actuator_reference/"asset_audit.json").read_text())
            excluded = ("collisions", "servo_physics_dt_s") if review else ("collisions",)
            if any(audit[k] != v for k, v in old_audit.items() if k not in excluded):
                raise RuntimeError("Runtime dynamics differ from frozen G01_kp_x2")
            if axle_scene:
                audit["traction_group_front_rear"] = args.traction_group
            audit["expected_wheel_materials"] = expected
            audit["frozen_runtime_dynamics_match"] = True
        if slope:
            audit["spatial_strip"] = slope_strip.audit_tiles(strip, args.slope_condition, args.grade_percent, robot)
        elif strip:
            audit["spatial_strip"] = long_strip.audit_tiles(strip, args.strip_condition, robot)
        if audit["servo_parameters"] != p["actuator"] or audit["servo_physics_dt_s"] != servo_dt:
            raise RuntimeError("Runtime wheel servo does not match saved configuration")
        (out/"asset_audit.json").write_text(json.dumps(audit,indent=2))
        (out/"scene_config.json").write_text(json.dumps(cfg.to_dict(),indent=2,default=str))
        get_current_stage().GetRootLayer().Export(str(out/"scene.usda"))
        joint_ids = list(recorder.joints.values())
        target = torch.zeros((1,4), device=robot.device)
        with torch.inference_mode():
            robot.set_joint_velocity_target(target, joint_ids=joint_ids)
            for k in range(-round(p["simulation"]["settle_s"]/dt),0):
                recorder.before_write(); scene.write_data_to_sim(); recorder.after_write()
                sim.step(render=False); scene.update(dt)
                recorder.after_physics(k,k//decimation,k%decimation,-1,dt,settling=True)
            # Preserve settled contact equilibrium, including servo state; do not teleport the free body.
            recorder.initial_angles = dict(recorder.unwrapped_angles)
            initial = {"root": robot.data.root_state_w[0].cpu().tolist(), "heading_rad": float(robot.data.heading_w[0]),
                       "com_position_w_m": robot.data.root_com_state_w[0,:3].cpu().tolist(),
                       "joint_pos": robot.data.joint_pos[0].cpu().tolist(), "joint_vel": robot.data.joint_vel[0].cpu().tolist(),
                       "contacts_n": {w: recorder.last[w]["contact_force_norm_n"] for w in WHEELS},
                       "initialization": "zero-speed settling; contact equilibrium retained, no post-settle teleport/reset"}
            (out/"initial_state.json").write_text(json.dumps(initial,indent=2))
            ramp = np.zeros(4)
            max_delta = servo_dt/criteria["command_ramp_s_per_rpm"]*2*math.pi/60
            servo_stride = round(servo_dt/dt)
            guard = axle_probe.SafetyGuard(probe["safety"], dt) if probe else None
            for step in range(round(duration/control_dt)):
                t = step*control_dt
                if brake:
                    recorder.snapshot(t, ramp)
                index = min(int(np.searchsorted(boundaries[1:],t+1e-10,side="right")),len(stages)-1)
                recorder.reference = criteria["reference_speed_m_s"] if index == 1 else 0.
                if strip:
                    recorder.reference = strip["stages"][index]["speed_m_s"]
                if motion:
                    recorder.reference = float(motion_demand.reference(args.motion_demand, t))
                recorder.planner_status = events[index]["name"]
                requested = dict.fromkeys(WHEELS, recorder.reference/p["geometry"]["wheel_radius_m"])
                if probe:
                    recorder.reference, requested = axle_probe.commands(index, p["geometry"]["wheel_radius_m"], probe)
                if brake and args.brake_send_s is not None and t >= args.brake_send_s-1e-9:
                    requested = dict.fromkeys(WHEELS, 0.)
                    recorder.planner_status = "offline_scheduled_zero_not_online_detection"
                packet = encode_wheels(requested)
                recorder.message = decode_command(packet)
                if brake:
                    scheduler.send(t, recorder.message)
                desired = np.array([recorder.message[w] for w in WHEELS])
                for substep in range(decimation):
                    if brake:
                        active, effects = scheduler.advance((step*decimation+substep)*dt)
                        desired = np.array([active[w] for w in WHEELS])
                        for effect in effects:
                            recorder.brake_log.append(effect)
                    if substep % servo_stride == 0:
                        ramp += np.clip(desired-ramp,-max_delta,max_delta)
                    target[0] = torch.as_tensor(ramp,dtype=torch.float32,device=robot.device)
                    robot.set_joint_velocity_target(target,joint_ids=joint_ids)
                    recorder.before_write(); scene.write_data_to_sim(); recorder.after_write()
                    sim.step(render=not args.headless and substep==decimation-1); scene.update(dt)
                    recorder.after_physics(step*decimation+substep,step,substep,index,dt)
                    if margin or length_scene:
                        centers=np.array([[recorder.last[w][k] for k in ('wheel_x_m','wheel_y_m','wheel_z_m')] for w in WHEELS])@slope_strip.frame(args.grade_percent)
                        g=strip['geometry']
                        if (centers[:,0].min()<g['ground_s_min_m'] or centers[:,0].max()>g['ground_s_max_m']
                                or abs(centers[:,1]).max()>g['half_width_m'] or centers[:,2].min()<-.1):
                            recorder.flush()
                            (out/'safety_abort.json').write_text(json.dumps(dict(reason='outside_frozen_terrain_not_traction_label',
                                post_time_s=(step*decimation+substep+1)*dt,wheel_centers_slope_m=centers.tolist())))
                            raise RuntimeError('3C2 scene-domain guard; partial record preserved')
                    if motion and exit_time is None:
                        tangent = slope_strip.frame(args.grade_percent)[:,0]
                        if all(np.dot([recorder.last[w][k] for k in ('wheel_x_m','wheel_y_m','wheel_z_m')], tangent)
                               >= strip['geometry']['end_s_m'] for w in WHEELS):
                            exit_time = (step*decimation+substep+1)*dt
                    if guard:
                        data = robot.data
                        reason = guard.check(float(data.root_lin_vel_b[0,0]), float(data.root_lin_vel_b[0,1]),
                                             float(data.root_ang_vel_b[0,2]), data.root_quat_w[0].cpu().tolist(), recorder.last)
                        if reason:
                            recorder.flush()
                            (out/"safety_abort.json").write_text(json.dumps({"reason": reason,
                                "post_time_s": (step*decimation+substep+1)*dt,
                                "role": "offline_truth_simulation_guard_not_deployed_protection"}, indent=2))
                            raise RuntimeError(f"Bounded probe safety abort: {reason}")
                recorder.after_control(step,index,recorder.reference,0.,packet,control_dt)
                if motion:
                    mapping = dict(control_step=step,command_time_s=t,post_time_s=(step+1)*control_dt,
                                   reference_speed_m_s=recorder.reference,command_radius_m=p['geometry']['wheel_radius_m'])
                    for w in WHEELS:
                        mapping.update({f'{w}_pre_encoding_rad_s':requested[w], f'{w}_wire_units':packet[WIRE_FIELDS[w]],
                            f'{w}_decoded_rad_s':recorder.message[w], f'{w}_ramped_rad_s':recorder.last[w]['target_speed_rad_s'],
                            f'{w}_actual_rad_s':recorder.last[w]['post_speed_rad_s']})
                    motion_log.append(mapping)
                    if (step+1)*control_dt >= motion_demand.evaluation_end(exit_time)-1e-10:
                        duration = (step+1)*control_dt
                        break
            recorder.flush()
        metadata = {"task": "CobraFlex-5Body-GroundStop-v1", "scenario": "ground_stop", "smoke": args.ground_smoke,
                    "variant": args.variant, "servo_parameter_status": "simulation_assumption_not_factory_parameters",
                    "usd_path": source["usd_path"], "usd_sha256": source["usd_sha256"], "fixed_base": False,
                    "steps": recorder.control.count, "physics_steps": recorder.truth.count,
                    "wheel_physics_rows": recorder.physics.count, "deployment_rows": recorder.deploy.count,
                    "candidate_packets": recorder.candidate.count, "settling_steps": recorder.settling.count//4,
                    "duration_s": duration, "stage_durations_s": stages,
                    "physics_dt_s": dt, "control_dt_s": control_dt, "decimation": decimation,
                    "termination_reason": "evaluation_horizon", "automatic_resets": 0,
                    "mpc_used": False, "policy_used": False, "external_load": False, "hardware_validated": False,
                    "source_of_controller_input": "command schedule only; no physics truth inputs",
                    "truth_frames": "root velocity is base COM velocity; world_x/y/z are base actor origin; com_world_x/y/z are the same base COM position. IMU is at base_link origin with specific force including gravity.",
                    "current_status": criteria["current_status"], "iq_valid": False,
                    "maximum_contact_force_n": recorder.max_contact, "maximum_root_displacement_m": recorder.max_root_displacement,
                    "wall_time_s": time.monotonic()-started, "git_commit": provenance["commit"],
                    "runtime": {"python": sys.executable, "isaac_sim": (repo/"_isaac_sim/VERSION").read_text().strip(),
                                "versions": {n: importlib.metadata.version(n) for n in ("isaaclab","torch","numpy")}}}
        (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
        if axle_scene:
            metadata.update(task="CobraFlex-5Body-AxleTraction-v1", scenario="axle_traction",
                            traction_group_front_rear=args.traction_group, spatial_patch=False,
                            fixed_actuator="kp_x2_user_adopted_for_node2_and_later",
                            material_status="low_friction_simulation_test_values_not_calibrated")
            (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
        if probe:
            metadata.update(task="CobraFlex-5Body-BoundedAxleProbe-v1", scenario="axle_probe",
                            probe_criteria_version=probe["version"],
                            safety_guard="simulation_truth_abort_only_not_controller_input")
            (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
        if strip and not slope:
            metadata.update(task="CobraFlex-5Body-LongStrip-v1", scenario="long_strip",
                            strip_condition=args.strip_condition, spatial_patch=True,
                            initial_x_offset_m=args.initial_x_offset,
                            long_strip_config_sha256=long_strip.digest(module/"long_strip.json"),
                            dry_approval=seal, reference_heading_rad=strip["heading_rad"],
                            command_schedule=strip["stages"], protection_used=False,
                            fixed_actuator="kp_x2_user_adopted_for_node2_and_later")
            (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
        if slope:
            metadata.update(task="CobraFlex-5Body-SlopeStrip-v1", scenario="slope_strip",
                            slope_condition=args.slope_condition, grade_percent=args.grade_percent,
                            initial_s_offset_m=args.initial_s_offset, spatial_patch=True,
                            slope_strip_config_sha256=long_strip.digest(module/"slope_strip.json"),
                            uphill_tangent_world=slope_strip.frame(args.grade_percent)[:,0].tolist(),
                            dry_approval=seal, reference_heading_rad=strip["heading_rad"],
                            command_schedule=strip["stages"], protection_used=False,
                            fixed_actuator="kp_x2_user_adopted_for_node2_and_later")
            (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
        if brake:
            metadata.update(task="CobraFlex-5Body-BrakeWindow-v1", scenario="brake_window",
                            brake_send_s=args.brake_send_s, brake_delay_mode=args.brake_delay_mode,
                            brake_effect_times_s=scheduler.effects,
                            brake_configuration_sha256=brake_window.digest(module/"brake_window.json"),
                            brake_smoke=args.brake_smoke,
                            protection_used=False, offline_brake_scheduler=True,
                            original_reference_preserved=True, state_resets_at_brake=0)
            (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
        if review:
            metadata.update(task="CobraFlex-BrakeHoldReview-v1", scenario="brake_hold_review",
                            review_hold_s=args.review_hold_s, servo_update_period_s=servo_dt,
                            ramp_update_period_s=servo_dt,
                            numerical_coupling="solver_and_servo" if servo_dt==dt else "solver_only_servo_held_1ms",
                            review_config_sha256=brake_window.digest(module/"brake_hold_review.json"))
            (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
        if motion:
            metadata.update(task='CobraFlex-MotionDemand-v1',scenario='motion_demand',motion_demand=args.motion_demand,
                evaluation_end_s=motion_demand.evaluation_end(exit_time),first_all_exit_s=exit_time,
                command_schedule=motion_demand.settings()['schedule'],offline_brake_scheduler=False,
                geometry_used_only_for_evaluation_end=True,
                motion_demand_config_sha256=brake_window.digest(module/'motion_demand.json'))
            (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
        if margin:
            metadata.update(task='CobraFlex-TractionMargin-v1',scenario='traction_margin',traction_case=args.traction_case,
                central_material=strip['conditions'][args.slope_condition],
                slope_strip_config_sha256=long_strip.digest(out/'slope_strip.json'),
                traction_margin_config_sha256=long_strip.digest(module/'traction_margin.json'))
            (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
            (out/'actual_events.json').write_text(json.dumps(dict(command_times_s=[0,3,15],
                first_all_forward_exit_s=exit_time,effective_end_s=metadata['evaluation_end_s'],recorded_end_s=duration),indent=2))
        if length_scene:
            metadata.update(task='CobraFlex-StripLength-v1',scenario='strip_length',length_case=args.length_case,
                central_material=strip['conditions'][args.slope_condition],geometry=strip['geometry'],
                slope_strip_config_sha256=long_strip.digest(out/'slope_strip.json'),
                strip_length_config_sha256=long_strip.digest(module/'strip_length.json'))
            (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
            (out/'actual_events.json').write_text(json.dumps(dict(command_times_s=[0,3,15],
                first_all_forward_exit_s=exit_time,effective_end_s=metadata['evaluation_end_s'],recorded_end_s=duration),indent=2))
        print(f"COMPLETE {out}: {metadata['steps']} control, {metadata['physics_steps']} physics",flush=True)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc())
        (out/"failure.json").write_text(json.dumps({"wall_time_s": time.monotonic()-started,
            "control_steps": recorder.control.count if recorder else 0,
            "wheel_physics_rows": recorder.physics.count if recorder else 0}))
        raise
    finally:
        if motion_log is not None: motion_log.close()
        if recorder is not None: recorder.close()
        if sim is not None: sim.stop()
