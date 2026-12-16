"""Independent Cobra Flex command replay in real Isaac Sim; no policy or Ackermann MPC."""

import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--official-sources", type=Path)
parser.add_argument("--scenario", choices=("air", "acc", "turn", "air_load", "ground_stop", "axle_traction", "axle_probe", "long_strip", "slope_strip", "brake_window", "brake_hold_review", "motion_demand", "traction_margin", "strip_length", "dry_turning", "differential_diagnosis", "differential_sensitivity", "torque_capacity"), required=True)
parser.add_argument('--capacity-case', choices=('E03','E04','E05'))
parser.add_argument('--sensitivity-case', choices=('N01','N02','N03','N04','N05','E01','E02'))
parser.add_argument('--diagnosis-case', choices=('A-L03','A-R03','A-L12','A-R12','G-S00','G-L03','G-R03','G-L06','G-R06','G-L09','G-R09','G-L12','G-R12'))
parser.add_argument('--turning-case', choices=tuple(f'D{v}-{d}' for v in ('15','30','40') for d in ('S','L','R'))+('D30-L-repeat',))
parser.add_argument('--length-case', choices=tuple(k+'-'+c for k in ('L05','L09','L10','L11','L20') for c in ('D','O')))
parser.add_argument("--traction-case", choices=("G08-D", "G08-O07", "G08-O08", "G08-O09", "G07-D", "G07-O08"))
parser.add_argument("--motion-demand", choices=("V1", "V2", "V3"), default="V2")
parser.add_argument("--review-hold-s", type=float, choices=(6., 30.), default=6.)
parser.add_argument("--review-servo-period-s", type=float, choices=(.001,), help="Review-only fixed1ms servo/ramp with finer physics")
parser.add_argument("--brake-send-s", type=float, help="Offline3B clock send; omitted means unbraked replay")
parser.add_argument("--brake-delay-mode", choices=("ideal", "delay50", "delay100", "sequential", "sequential50"), default="ideal")
parser.add_argument("--brake-smoke", action="store_true", help="3B two-second scene-only smoke")
parser.add_argument("--wheel", choices=("front_left", "front_right", "rear_left", "rear_right"), default="front_left")
parser.add_argument("--variant", choices=("nominal", "kp_x2", "inertia_half", "torque_half", "response_x2", "torque_x2"))
parser.add_argument("--traction-group", choices=("HH", "LH", "HL", "LL"), default="HH")
parser.add_argument("--strip-condition", choices=("A", "B1", "B2", "B3"), default="A")
parser.add_argument("--initial-x-offset", type=float, choices=(0., -.05), default=0.)
parser.add_argument("--grade-percent", type=int, choices=(0, 6, 7, 8), default=0)
parser.add_argument("--slope-condition", choices=("dry", "oil"), default="dry")
parser.add_argument("--initial-s-offset", type=float, choices=(0., -.05), default=0., help="Slope arclength spawn offset, not world X")
parser.add_argument("--dry-seal", type=Path, help="Required frozen dry-run approval for low-traction long_strip")
parser.add_argument("--actuator-reference", type=Path, default=Path("/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2"))
parser.add_argument("--physics-dt", type=float, choices=(.01, .005, .001, .0005, .00025))
parser.add_argument("--turn-hold-s", type=float, default=4., help="Explicit supplemental turn hold; same seven commands.")
parser.add_argument("--five-body-usd", type=Path, default=Path.home()/"myproject/CobraFlex_5Body.usd")
parser.add_argument("--load-torque-nm", type=float, choices=(0., .01, .02), default=.01)
parser.add_argument("--wheel-rpm", type=float, choices=(-26., 26.), default=26.)
parser.add_argument("--air-load-smoke", action="store_true")
parser.add_argument("--ground-smoke", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.scenario == 'torque_capacity':
    if (args.capacity_case is None or args.variant not in (None,'kp_x2') or args.physics_dt not in (None,.0005)
            or args.review_servo_period_s not in (None,.001) or args.grade_percent != 0 or args.slope_condition != 'dry'
            or args.initial_s_offset != 0 or args.initial_x_offset != 0 or args.brake_send_s is not None
            or args.brake_smoke or args.ground_smoke or args.air_load_smoke or args.brake_delay_mode != 'ideal'
            or args.review_hold_s != 6. or args.turning_case is not None or args.diagnosis_case is not None
            or args.length_case is not None or args.traction_case is not None or args.sensitivity_case is not None
            or args.motion_demand != 'V2'):
        parser.error('4A2B2 only E03/E04/E05, absolute capacity is the sole variable')
    args.variant,args.physics_dt='kp_x2',.0005
elif args.capacity_case is not None:
    parser.error('Capacity candidates cannot change historical scenarios')
if args.scenario == 'differential_sensitivity':
    registered_dt=.00025 if args.sensitivity_case in ('N03','N04') else .0005
    if (args.sensitivity_case is None or args.variant not in (None,'kp_x2') or args.physics_dt not in (None,registered_dt)
            or args.review_servo_period_s not in (None,.001) or args.grade_percent != 0 or args.slope_condition != 'dry'
            or args.initial_s_offset != 0 or args.initial_x_offset != 0 or args.brake_send_s is not None
            or args.brake_smoke or args.ground_smoke or args.air_load_smoke or args.brake_delay_mode != 'ideal'
            or args.review_hold_s != 6. or args.turning_case is not None or args.diagnosis_case is not None
            or args.length_case is not None or args.traction_case is not None or args.motion_demand != 'V2'):
        parser.error('4A2AB only seven registered single-variable cases; no extra physics options')
    args.variant,args.physics_dt='kp_x2',registered_dt
elif args.sensitivity_case is not None:
    parser.error('Sensitivity cases are isolated from historical scenarios')
if args.scenario == 'differential_diagnosis':
    if (args.diagnosis_case is None or args.variant not in (None,'kp_x2') or args.physics_dt not in (None,.0005)
            or args.review_servo_period_s not in (None,.001) or args.grade_percent != 0
            or args.slope_condition != 'dry' or args.initial_s_offset != 0 or args.initial_x_offset != 0
            or args.brake_send_s is not None or args.brake_smoke or args.ground_smoke or args.air_load_smoke
            or args.brake_delay_mode != 'ideal' or args.review_hold_s != 6. or args.turning_case is not None):
        parser.error('4A1 only registered differential plateaus, frozen kp_x2/.5ms/1ms/dry plane')
    args.variant,args.physics_dt='kp_x2',.0005
elif args.diagnosis_case is not None:
    parser.error('Diagnosis case is isolated from historical scenarios')
if args.scenario == 'dry_turning':
    if (args.turning_case is None or args.variant not in (None,'kp_x2') or args.physics_dt not in (None,.0005)
            or args.review_servo_period_s not in (None,.001) or args.grade_percent != 0
            or args.slope_condition != 'dry' or args.initial_s_offset != 0 or args.initial_x_offset != 0
            or args.brake_send_s is not None or args.brake_smoke or args.ground_smoke or args.air_load_smoke
            or args.brake_delay_mode != 'ideal' or args.review_hold_s != 6.):
        parser.error('4A freezes seamless dry plane, kp_x2, .5ms physics/1ms servo; registered clock commands only')
    args.variant,args.physics_dt='kp_x2',.0005
elif args.turning_case is not None:
    parser.error('Turning case is isolated from historical scenarios')
if args.scenario == 'strip_length':
    if (args.length_case is None or args.variant not in (None,'kp_x2') or args.physics_dt not in (None,.0005)
            or args.review_servo_period_s not in (None,.001) or args.grade_percent not in (0,8)
            or args.initial_s_offset!=0 or args.initial_x_offset!=0 or args.brake_send_s is not None
            or args.brake_smoke or args.ground_smoke or args.air_load_smoke or args.brake_delay_mode!='ideal'
            or args.motion_demand!='V2' or args.review_hold_s!=6. or args.traction_case is not None):
        parser.error('3C3 only registered lengths; frozen .5ms/1ms,8percent,V2; no smoke/brake/offset')
    args.grade_percent=8
    args.slope_condition='dry' if args.length_case.endswith('-D') else 'oil'
    args.variant,args.physics_dt,args.review_servo_period_s='kp_x2',.0005,.001
elif args.length_case is not None:
    parser.error('Length option is isolated from historical scenarios')
if args.scenario == 'traction_margin':
    import json
    contract = json.loads((Path(__file__).resolve().parents[2]/'source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex/traction_margin.json').read_text())
    if (args.traction_case is None or args.variant not in (None,'kp_x2') or args.physics_dt not in (None,.0005)
            or args.review_servo_period_s not in (None,.001) or args.initial_s_offset!=0 or args.initial_x_offset!=0
            or args.brake_send_s is not None or args.brake_smoke or args.ground_smoke or args.air_load_smoke
            or args.brake_delay_mode!='ideal' or args.motion_demand!='V2' or args.review_hold_s!=6.):
        parser.error('3C2 only registered cases, V2, frozen .5ms/1ms, no brake/smoke/offset')
    registered=contract['cases'][args.traction_case]
    if args.grade_percent not in (0,registered['grade']): parser.error('Grade conflicts with registered case')
    args.grade_percent,args.slope_condition=registered['grade'],registered['condition']
    args.variant,args.physics_dt,args.review_servo_period_s='kp_x2',.0005,.001
elif args.traction_case is not None or args.grade_percent==7:
    parser.error('3C2 case and7percent are unavailable in historical scenarios')
if args.scenario == "motion_demand":
    if (args.variant not in (None, "kp_x2") or args.physics_dt not in (None, .0005)
            or args.review_servo_period_s not in (None, .001) or args.grade_percent != 8
            or args.initial_s_offset != 0 or args.initial_x_offset != 0
            or args.brake_send_s is not None or args.brake_smoke or args.ground_smoke
            or args.brake_delay_mode != "ideal"):
        parser.error("3C1 freezes .5ms physics/1ms servo,8percent,original origin; no brake/smoke")
    args.variant, args.physics_dt, args.review_servo_period_s = "kp_x2", .0005, .001
args.variant = args.variant or ("kp_x2" if args.scenario in ("axle_traction", "axle_probe", "long_strip", "slope_strip", "brake_window", "brake_hold_review") else "nominal")
args.physics_dt = args.physics_dt or (.001 if args.scenario in ("air_load", "ground_stop", "axle_traction", "axle_probe", "long_strip", "slope_strip", "brake_window", "brake_hold_review") else .01)
if args.scenario in ("brake_hold_review", "motion_demand"):
    if args.variant != "kp_x2" or args.grade_percent != 8 or args.physics_dt not in (.001, .0005, .00025):
        parser.error("Hold review freezes8percent/kp_x2; only registered numerical dt may change")
    if args.brake_delay_mode != "ideal" or args.ground_smoke:
        parser.error("Hold review uses original simultaneous commands and --brake-smoke")
elif args.scenario not in ('traction_margin','strip_length','dry_turning','differential_diagnosis','differential_sensitivity','torque_capacity') and (args.review_servo_period_s is not None or args.review_hold_s != 6.):
    parser.error("Review options cannot change a historical scenario")
if args.scenario in ("axle_traction", "axle_probe", "long_strip", "slope_strip", "brake_window") and (args.variant != "kp_x2" or args.physics_dt != .001):
    parser.error("Node2 freezes kp_x2 and 1ms physics; historical scenarios remain available")
if args.scenario in ("axle_probe", "long_strip", "slope_strip") and args.ground_smoke:
    parser.error("This scenario requires its complete preregistered dry-run schedule")
if args.scenario == "long_strip" and args.strip_condition != "A" and (args.dry_seal is None or not args.dry_seal.is_file()):
    parser.error("Low-traction long_strip requires an existing --dry-seal")
if args.scenario in ("slope_strip", "brake_window", "brake_hold_review", "motion_demand", "traction_margin", "strip_length") and args.slope_condition == "oil" and (args.dry_seal is None or not args.dry_seal.is_file()):
    parser.error("Slope oil run requires the same-grade dry assessment --dry-seal")
if args.scenario in ("slope_strip", "brake_window", "brake_hold_review") and args.initial_x_offset != 0.:
    parser.error("Use --initial-s-offset for slope scenes")
if args.scenario in ("air_load", "ground_stop", "axle_traction", "axle_probe", "long_strip", "slope_strip", "brake_window", "brake_hold_review", "motion_demand", "traction_margin", "strip_length"):
    if not args.five_body_usd.is_file():
        parser.error(f"Missing five-body USD: {args.five_body_usd}")
    variants = ("nominal", "kp_x2")
    allowed_dt = (.001, .0005, .00025) if args.scenario == "brake_hold_review" else (.001, .0005)
    if args.physics_dt not in allowed_dt or args.variant not in variants:
        parser.error(f"{args.scenario} requires1ms/0.5ms and variant in {variants}")
elif args.scenario in ('dry_turning','differential_diagnosis','differential_sensitivity','torque_capacity'):
    if not args.five_body_usd.is_file(): parser.error(f'Missing five-body USD: {args.five_body_usd}')
elif args.official_sources is None or args.physics_dt not in (.01, .005):
    parser.error("Existing scenarios require --official-sources and10ms/5ms physics")
app = AppLauncher(args).app

import importlib.metadata
import json
import subprocess
import sys
import traceback
import numpy as np
import torch
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationCfg, SimulationContext
from isaacsim.core.utils.stage import get_current_stage
from pxr import PhysxSchema
from isaaclab_tasks.user.traction_protective_control.cobra_flex.config import scene_config, load_config
from isaaclab_tasks.user.traction_protective_control.cobra_flex.protocol import WHEELS, encode_wheels, decode_command, velocity_command
from isaaclab_tasks.user.traction_protective_control.cobra_flex.recording import CobraRecorder


def main():
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "invocation.json").write_text(json.dumps(sys.argv, indent=2))
    p = load_config(args.variant, args.physics_dt)
    (out / "config.json").write_text(json.dumps(p, indent=2))
    criteria_source = Path(__file__).resolve().parents[2] / "source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex/criteria.json"
    (out / "criteria.json").write_bytes(criteria_source.read_bytes())
    criteria = json.loads(criteria_source.read_text())
    torch.manual_seed(42)
    np.random.seed(42)
    sim = SimulationContext(SimulationCfg(dt=args.physics_dt, device=args.device, render_interval=round(.05/args.physics_dt)))
    sim.set_camera_view([.6, -.9, .55], [0., 0., .08])
    scene_cfg = scene_config(p, args.official_sources / "ros2/ugv_description/meshes", args.scenario == "air")
    scene = InteractiveScene(scene_cfg)
    recorder = None
    try:
        sim.reset()
        robot = scene["robot"]
        (out / "scene_config.json").write_text(json.dumps(scene_cfg.to_dict(), indent=2, default=str))
        root = robot.data.default_root_state.clone()
        robot.write_root_pose_to_sim(root[:, :7])
        robot.write_root_velocity_to_sim(root[:, 7:])
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone())
        scene.reset()
        sim.forward()
        recorder = CobraRecorder(scene, sim, p, out, args.scenario == "air")
        view = robot.root_physx_view
        audit = {"fixed_base": robot.is_fixed_base, "body_names": robot.body_names, "joint_names": robot.joint_names,
                 "mass_sum_kg": float(view.get_masses().sum()), "wheels": {},
                 "actual_joint_stiffness": view.get_dof_stiffnesses()[0].cpu().tolist(),
                 "actual_joint_damping": view.get_dof_dampings()[0].cpu().tolist(),
                 "suspension_drive_schema": True,
                 "scene": "infinite high-traction plane, no seams or local material patch"}
        stage = get_current_stage()
        for w, jid in recorder.joints.items():
            bid = recorder.bodies[w]
            audit["wheels"][w] = {"joint_name": robot.joint_names[jid], "joint_id": jid, "body_id": bid,
                "initial_center_w_m": robot.data.body_pos_w[0, bid].cpu().tolist(),
                "joint_axis_body": [0., 1., 0.], "forward_sign": 1,
                "inertia_kg_m2": view.get_inertias()[0, bid].cpu().tolist(),
                "armature_kg_m2": float(view.get_dof_armatures()[0, jid]),
                "solver_velocity_limit_rad_s": float(view.get_dof_max_velocities()[0, jid]),
                "solver_effort_limit_nm": float(view.get_dof_max_forces()[0, jid]),
                "max_angular_velocity_deg_s": PhysxSchema.PhysxRigidBodyAPI(stage.GetPrimAtPath(f"/World/envs/env_0/Cobra/{w}_wheel")).GetMaxAngularVelocityAttr().Get()}
        (out / "asset_audit.json").write_text(json.dumps(audit, indent=2))
        stage.GetRootLayer().Export(str(out / "scene.usda"))
        control_dt, dt = .05, args.physics_dt
        decimation = round(control_dt / dt)
        zero = torch.zeros((1, 4), device=robot.device)
        robot.set_joint_velocity_target(zero, joint_ids=list(recorder.joints.values()))
        with torch.inference_mode():
            for k in range(-round(p["simulation"]["settle_s"]/dt), 0):
                recorder.before_write(); scene.write_data_to_sim(); recorder.after_write()
                sim.step(render=False); scene.update(dt)
                recorder.after_physics(k, k//decimation, k%decimation, -1, dt, settling=True)
            # Keep settled spring/contact positions; initialize commands and actuator memory for each run.
            velocity = torch.zeros_like(robot.data.joint_vel)
            robot.write_joint_state_to_sim(robot.data.joint_pos.clone(), velocity)
            robot.write_root_velocity_to_sim(torch.zeros_like(robot.data.root_vel_w))
            scene.reset(); sim.forward()
            recorder.initial_angles = dict(recorder.unwrapped_angles)
            (out / "initial_state.json").write_text(json.dumps({"root": robot.data.root_state_w[0].cpu().tolist(),
                                                               "joint_pos": robot.data.joint_pos[0].cpu().tolist(),
                                                               "joint_vel": robot.data.joint_vel[0].cpu().tolist()}))
            duration = 7*args.turn_hold_s if args.scenario == "turn" else criteria[args.scenario]["duration_s"]
            if args.turn_hold_s <= 0:
                raise ValueError("Turn hold must be positive")
            for step in range(round(duration / control_dt)):
                t = step * control_dt
                if args.scenario == "air":
                    index = min(int(t / 4), 4)
                    speeds = dict.fromkeys(WHEELS, 0.)
                    speeds[args.wheel] = criteria["air"]["sequence_rad_s"][index]
                    packet = encode_wheels(speeds)
                    ref_v, ref_yaw = 0., 0.
                elif args.scenario == "acc":
                    index = int(t >= 6.)
                    ref_v, ref_yaw = [.20, .35][index], 0.
                    packet = velocity_command(ref_v, ref_yaw, p["geometry"]["wheel_radius_m"], p["geometry"]["effective_track_m"])
                else:
                    index = min(int(t / args.turn_hold_s), 6)
                    ref_v, ref_yaw = criteria["turn"]["commands_v_yaw"][index]
                    packet = velocity_command(ref_v, ref_yaw, p["geometry"]["wheel_radius_m"], p["geometry"]["effective_track_m"])
                decoded = decode_command(packet)
                target = torch.tensor([[decoded[w] for w in WHEELS]], dtype=torch.float32, device=robot.device)
                robot.set_joint_velocity_target(target, joint_ids=list(recorder.joints.values()))
                for substep in range(decimation):
                    recorder.before_write(); scene.write_data_to_sim(); recorder.after_write()
                    sim.step(render=not args.headless and substep == decimation-1); scene.update(dt)
                    recorder.after_physics(step*decimation+substep, step, substep, index, dt)
                recorder.after_control(step, index, ref_v, ref_yaw, packet, control_dt)
            recorder.flush()
        metadata = {"task": "CobraFlex-Independent-SpeedServo-v1", "scenario": args.scenario,
                    "variant": args.variant, "excited_wheel": args.wheel if args.scenario == "air" else None,
                    "steps": recorder.control.count, "physics_steps": recorder.physics.count//4,
                    "settling_steps": recorder.settling.count//4, "duration_s": duration,
                    "physics_dt_s": dt, "control_dt_s": control_dt, "decimation": decimation,
                    "turn_hold_s": args.turn_hold_s if args.scenario == "turn" else None,
                    "termination_reason": "evaluation_horizon", "automatic_resets": 0,
                    "mpc_used": False, "policy_used": False, "hardware_validated": False,
                    "iq_source": "unavailable; no current state or torque/Kt proxy",
                    "minimum_clearance_bound_m": recorder.min_clearance,
                    "maximum_contact_force_n": recorder.max_contact,
                    "maximum_root_displacement_m": recorder.max_root_displacement,
                    "feedback_timing": p["feedback"]["timing_model"],
                    "runtime": {"python": sys.executable, "versions": {n: importlib.metadata.version(n) for n in ("isaaclab", "torch", "numpy")},
                                "isaac_sim": (Path(__file__).resolve().parents[2]/"_isaac_sim/VERSION").read_text().strip()},
                    "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
        print(f"COMPLETE {out}: {metadata['steps']} control steps, {metadata['physics_steps']} physics steps", flush=True)
    except BaseException:
        (out / "error.txt").write_text(traceback.format_exc())
        traceback.print_exc(); sys.stderr.flush()
        raise
    finally:
        if recorder is not None:
            recorder.close()
        sim.stop()


if __name__ == "__main__":
    try:
        if args.scenario == 'torque_capacity':
            from isaaclab_tasks.user.traction_protective_control.cobra_flex.sensitivity_run import run
            from isaaclab_tasks.user.traction_protective_control.cobra_flex import torque_capacity
            args.sensitivity_case = args.capacity_case
            run(args, contract=torque_capacity)
        elif args.scenario == 'differential_sensitivity':
            from isaaclab_tasks.user.traction_protective_control.cobra_flex.sensitivity_run import run
            run(args)
        elif args.scenario == 'differential_diagnosis':
            from isaaclab_tasks.user.traction_protective_control.cobra_flex.differential_run import run
            run(args)
        elif args.scenario == 'dry_turning':
            from isaaclab_tasks.user.traction_protective_control.cobra_flex.dry_turning_run import run
            run(args)
        elif args.scenario == "air_load":
            from isaaclab_tasks.user.traction_protective_control.cobra_flex.air_load import run
            run(args)
        elif args.scenario in ("ground_stop", "axle_traction", "axle_probe", "long_strip", "slope_strip", "brake_window", "brake_hold_review", "motion_demand", "traction_margin", "strip_length"):
            from isaaclab_tasks.user.traction_protective_control.cobra_flex.ground_stop import run
            run(args)
        else:
            main()
    except BaseException:
        traceback.print_exc(); sys.stderr.flush()
        raise
    finally:
        sys.stdout.flush()
        app.close()
