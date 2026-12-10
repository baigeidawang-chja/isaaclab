"""Supplied five-body USD, fixed-base wheel-speed load/release bench."""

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
from pxr import PhysxSchema, UsdPhysics
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationCfg, SimulationContext
from isaacsim.core.utils.stage import get_current_stage
from .config import five_body_scene_config, load_config
from .five_body_asset import audit_source, MAPPING
from .protocol import WHEELS, decode_command, encode_wheels
from .recording import CobraRecorder


class AirLoadRecorder(CobraRecorder):
    def __init__(self, *args, criteria, **kwargs):
        super().__init__(*args, **kwargs, asset_mapping=MAPPING)
        self.criteria = criteria
        self.message_targets = dict.fromkeys(WHEELS, 0.)
        self.external = dict.fromkeys(WHEELS, 0.)
        self.event = "none"

    def physics_extra(self, wheel, row):
        kt = self.criteria["equivalent_kt_nm_per_a"]
        load = self.external[wheel]
        return {"message_target_rad_s": self.message_targets[wheel],
                "ramp_target_rad_s": row["target_speed_rad_s"],
                "external_load_axle_nm": load, "external_load_body_x_nm": 0.,
                "external_load_body_y_nm": load, "external_load_body_z_nm": 0.,
                "external_load_direction": int(np.sign(load)), "load_event": self.event,
                "torque_saturated": int(abs(row["requested_torque_nm"]-row["limited_torque_nm"]) > self.criteria["saturation_tolerance_nm"]),
                "model_request_equivalent_current_a": row["requested_torque_nm"]/kt,
                "model_output_equivalent_current_a": row["submitted_torque_nm"]/kt,
                "model_current_source": "derived_torque_servo_not_measured_Iq"}

    def control_extra(self):
        result = {}
        for wheel in WHEELS:
            for field in ("message_target_rad_s", "ramp_target_rad_s", "external_load_axle_nm",
                          "model_request_equivalent_current_a", "model_output_equivalent_current_a", "torque_saturated"):
                result[f"{wheel}_{field}"] = self.last[wheel][field]
        return result


def run(args):
    start = time.monotonic()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[6]
    module = Path(__file__).parent
    criteria = json.loads((module/"air_load_criteria.json").read_text())
    (out/"criteria.json").write_text(json.dumps(criteria, indent=2))
    (out/"invocation.json").write_text(json.dumps(sys.argv, indent=2))
    sources = list(module.glob("*.py")) + list(module.glob("*.json")) + [repo/"scripts/user/eval_cobra_flex.py"]
    snapshot = out/"source_snapshot"
    snapshot.mkdir()
    source_hashes = {}
    for source in sources:
        key = str(source.relative_to(repo))
        target = snapshot/key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        source_hashes[key] = hashlib.sha256(source.read_bytes()).hexdigest()
    (out/"source_hashes.json").write_text(json.dumps(source_hashes, indent=2))
    sim, recorder = None, None
    try:
        source = audit_source(args.five_body_usd)
        (out/"source_asset_audit.json").write_text(json.dumps(source, indent=2))
        p = load_config(args.variant, args.physics_dt)
        p["geometry"].update(wheelbase_m=source["wheelbase_m"], physical_track_m=source["physical_track_m"],
                             wheel_radius_m=source["wheels"]["front_left"]["radius_m"],
                             wheel_width_m=source["wheels"]["front_left"]["width_m"],
                             total_mass_kg=source["mass_sum_kg"],
                             wheel_inertia_kg_m2=source["wheels"]["front_left"]["inertia_diagonal_kg_m2"])
        p["air_load"] = {"usd_path": source["usd_path"], "usd_sha256": source["usd_sha256"],
                         "wheel": args.wheel, "rpm": args.wheel_rpm, "load_nm": args.load_torque_nm,
                         "smoke": args.air_load_smoke, "geometry_source": "supplied_USD; procedural body/suspension settings unused",
                         "current_source": "torque/0.30 model-only derived equivalents; actual Iq unavailable"}
        (out/"config.json").write_text(json.dumps(p, indent=2))
        dt, control_dt = args.physics_dt, criteria["control_dt_s"]
        decimation = round(control_dt/dt)
        segment = criteria["smoke_segment_s"] if args.air_load_smoke else criteria["formal_segment_s"]
        duration, segment_steps = 4*segment, round(segment/dt)
        events = [{"time_s": i*segment, "name": name, "external_load_nm": (-np.sign(args.wheel_rpm)*args.load_torque_nm if i == 2 else 0.)}
                  for i, name in enumerate(criteria["stages"])]
        (out/"events.json").write_text(json.dumps(events, indent=2))
        torch.manual_seed(42); np.random.seed(42)
        sim = SimulationContext(SimulationCfg(dt=dt, device=args.device, render_interval=decimation))
        sim.set_camera_view([.6, -.9, 1.4], [0., 0., 1.03])
        cfg = five_body_scene_config(p, args.five_body_usd.resolve())
        scene = InteractiveScene(cfg)
        sim.reset()
        robot = scene["robot"]
        servo = robot.actuators["wheels"]
        if servo.cfg.parameters != p["actuator"] or servo.cfg.physics_dt_s != args.physics_dt:
            raise RuntimeError("Instantiated wheel servo differs from saved configuration")
        # The USD base has a nonzero local z. Preserve the actual fixed-joint world pose.
        robot.write_joint_state_to_sim(torch.zeros_like(robot.data.joint_pos), torch.zeros_like(robot.data.joint_vel))
        scene.reset(); sim.forward()
        recorder = AirLoadRecorder(scene, sim, p, out, True, criteria=criteria)
        view, stage = robot.root_physx_view, get_current_stage()
        audit = {"source": source, "fixed_base": robot.is_fixed_base, "body_names": robot.body_names,
                 "servo_parameters": servo.cfg.parameters, "servo_physics_dt_s": servo.cfg.physics_dt_s,
                 "joint_names": robot.joint_names, "mass_sum_kg": float(view.get_masses().sum()),
                 "actual_joint_stiffness": view.get_dof_stiffnesses()[0].cpu().tolist(),
                 "actual_joint_damping": view.get_dof_dampings()[0].cpu().tolist(), "wheels": {}}
        if not robot.is_fixed_base or robot.num_bodies != 5 or robot.num_joints != 4:
            raise RuntimeError("Five-body fixed-base articulation not active")
        for wheel, jid in recorder.joints.items():
            bid = recorder.bodies[wheel]
            inertia = view.get_inertias()[0, bid].cpu().numpy().reshape(3, 3)
            prim = stage.GetPrimAtPath(f"/World/envs/env_0/Cobra/Joints/{MAPPING[wheel]['joint']}")
            if prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
                raise RuntimeError("USD wheel velocity drive still enabled")
            if abs(float(view.get_dof_stiffnesses()[0, jid])) > 1e-9 or abs(float(view.get_dof_dampings()[0, jid])) > 1e-9:
                raise RuntimeError("Duplicate physics wheel drive gain detected")
            if not np.isclose(inertia[1,1], source["wheels"][wheel]["axle_inertia_kg_m2"], rtol=1e-5):
                raise RuntimeError("Runtime axle inertia differs from supplied USD")
            body = stage.GetPrimAtPath(recorder.body_paths[wheel])
            physx = PhysxSchema.PhysxRigidBodyAPI(body)
            audit["wheels"][wheel] = {"joint": MAPPING[wheel]["joint"], "body": MAPPING[wheel]["body"],
                "joint_id": jid, "body_id": bid, "axis_body": [0.,1.,0.], "forward_sign": 1,
                "initial_center_w_m": robot.data.body_pos_w[0,bid].cpu().tolist(),
                "inertia_kg_m2": inertia.tolist(), "axle_inertia_kg_m2": float(inertia[1,1]),
                "armature_kg_m2": float(view.get_dof_armatures()[0,jid]), "usd_angular_drive_enabled": False,
                "solver_velocity_limit_rad_s": float(view.get_dof_max_velocities()[0,jid]),
                "solver_effort_limit_nm": float(view.get_dof_max_forces()[0,jid]),
                "usd_rigid_angular_damping": physx.GetAngularDampingAttr().Get(),
                "usd_max_angular_velocity_deg_s": physx.GetMaxAngularVelocityAttr().Get()}
        (out/"asset_audit.json").write_text(json.dumps(audit, indent=2))
        (out/"scene_config.json").write_text(json.dumps(cfg.to_dict(), indent=2, default=str))
        stage.GetRootLayer().Export(str(out/"scene.usda"))
        joint_ids = list(recorder.joints.values())
        target = torch.zeros((1,4), device=robot.device)
        external = torch.zeros((1,robot.num_bodies,3), device=robot.device)
        forces = torch.zeros_like(external)
        env_ids = torch.tensor([0], device=robot.device, dtype=torch.int32)
        def submit_external():
            # Separate body wrench, including explicit zero writes on release; no actuator feedforward.
            view.apply_forces_and_torques_at_position(force_data=forces.view(-1,3), torque_data=external.view(-1,3),
                                                      position_data=None, indices=env_ids, is_global=False)
        with torch.inference_mode():
            robot.set_joint_velocity_target(target, joint_ids=joint_ids)
            for k in range(-round(p["simulation"]["settle_s"]/dt), 0):
                recorder.before_write(); scene.write_data_to_sim(); recorder.after_write(); submit_external()
                sim.step(render=False); scene.update(dt)
                recorder.after_physics(k, k//decimation, k%decimation, -1, dt, settling=True)
            robot.write_joint_state_to_sim(torch.zeros_like(robot.data.joint_pos), torch.zeros_like(robot.data.joint_vel))
            scene.reset(); sim.forward()
            recorder.initial_angles = dict.fromkeys(WHEELS, 0.)
            recorder.unwrapped_angles = dict.fromkeys(WHEELS, 0.)
            (out/"initial_state.json").write_text(json.dumps({"root": robot.data.root_state_w[0].cpu().tolist(),
                "joint_pos": robot.data.joint_pos[0].cpu().tolist(), "joint_vel": robot.data.joint_vel[0].cpu().tolist()}))
            ramp = np.zeros(4)
            maximum_delta = dt/criteria["command_ramp_s_per_rpm"] * 2*math.pi/60
            excited = WHEELS.index(args.wheel)
            for step in range(round(duration/control_dt)):
                stage_index = min(step*decimation//segment_steps, 3)
                message = dict.fromkeys(WHEELS, 0.)
                if stage_index:
                    message[args.wheel] = args.wheel_rpm*2*math.pi/60
                packet = encode_wheels(message)
                recorder.message_targets = decode_command(packet)
                desired = np.array([recorder.message_targets[w] for w in WHEELS])
                for substep in range(decimation):
                    k = step*decimation+substep
                    recorder.event = criteria["stages"][stage_index] if k%segment_steps == 0 else "none"
                    ramp += np.clip(desired-ramp, -maximum_delta, maximum_delta)
                    target[0] = torch.as_tensor(ramp, dtype=torch.float32, device=robot.device)
                    robot.set_joint_velocity_target(target, joint_ids=joint_ids)
                    external.zero_()
                    load = -np.sign(args.wheel_rpm)*args.load_torque_nm if stage_index == 2 else 0.
                    external[0,recorder.bodies[args.wheel],1] = load
                    recorder.external = {w: float(external[0,recorder.bodies[w],1]) for w in WHEELS}
                    recorder.before_write(); scene.write_data_to_sim(); recorder.after_write(); submit_external()
                    sim.step(render=not args.headless and substep == decimation-1); scene.update(dt)
                    recorder.after_physics(k, step, substep, stage_index, dt)
                recorder.after_control(step, stage_index, 0., 0., packet, control_dt)
            recorder.flush()
        metadata = {"task": "CobraFlex-5Body-AirLoad-v1", "scenario": "air_load", "smoke": args.air_load_smoke,
            "variant": args.variant, "servo_parameter_status": "simulation_assumptions_not_factory_parameters",
            "usd_path": source["usd_path"], "usd_sha256": source["usd_sha256"], "wheel": args.wheel,
            "command_rpm": args.wheel_rpm, "load_torque_nm": args.load_torque_nm, "segment_s": segment,
            "duration_s": duration, "steps": recorder.control.count, "physics_steps": recorder.physics.count//4,
            "settling_steps": recorder.settling.count//4, "physics_dt_s": dt, "control_dt_s": control_dt,
            "decimation": decimation, "termination_reason": "evaluation_horizon", "automatic_resets": 0,
            "minimum_clearance_bound_m": recorder.min_clearance, "maximum_contact_force_n": recorder.max_contact,
            "maximum_root_displacement_m": recorder.max_root_displacement, "wall_time_s": time.monotonic()-start,
            "mpc_used": False, "policy_used": False, "hardware_validated": False, "iq_valid": False,
            "model_equivalent_current_source": "motor torque/0.30; derived diagnostic, not actual Iq",
            "external_application": "Body-local+Y torque separately submitted to PhysX each substep, including zeros; not motor effort target",
            "git_commit": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "runtime": {"python": sys.executable, "isaac_sim": (repo/"_isaac_sim/VERSION").read_text().strip(),
                        "versions": {n:importlib.metadata.version(n) for n in ("isaaclab","torch","numpy")}}}
        (out/"metadata.json").write_text(json.dumps(metadata, indent=2))
        print(f"COMPLETE {out}: {metadata['steps']} control, {metadata['physics_steps']} physics", flush=True)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc())
        raise
    finally:
        if recorder is not None: recorder.close()
        if sim is not None: sim.stop()
