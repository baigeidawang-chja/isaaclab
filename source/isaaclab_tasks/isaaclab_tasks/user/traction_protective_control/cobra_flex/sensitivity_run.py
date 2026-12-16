"""Independent registered4A2AB replay; only the declared variable changes."""
import copy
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
from pxr import UsdGeom, Usd, Gf
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationCfg, SimulationContext
from isaacsim.core.utils.stage import get_current_stage
from . import differential_sensitivity as task
from .config import load_config, five_body_scene_config
from .five_body_asset import audit_source
from .ground_stop import runtime_audit
from .axle_traction import reference_check, audit_physx_materials
from .review_servo import SampledCobraSpeedServoCfg
from .sensitivity_recording import SensitivityRecorder
from .sensitivity_servo import ConstantLowSpeedServoCfg
from .differential_audit import geometry_audit, air_runtime_audit
from .five_body_asset import spawn_ground_five_body
from isaaclab.sensors import ImuCfg
from .protocol import WHEELS, WIRE_FIELDS, encode_wheels, decode_command, velocity_command


def spawn_precise_orientation(prim_path,cfg,translation=None,orientation=None):
    """Preserve microradian root rotation before physics initialization.

    The generic spawner promotes an already float32 quaternion (w rounded to1)
    to USD quatd. USD's rotation decomposition then loses the tiny rotation.
    This runtime-layer-only write preserves the original double precision.
    """
    prim=spawn_ground_five_body(prim_path,cfg,translation,orientation)
    prim.GetAttribute('xformOp:orient').Set(Gf.Quatd(float(orientation[0]),Gf.Vec3d(*map(float,orientation[1:]))))
    return prim


def run(args, contract=None):
    task = contract if contract is not None else globals()['task']
    start=time.monotonic();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    module=Path(__file__).parent;repo=module.parents[5];c=task.settings(args.sensitivity_case);s=task.schedule(args.sensitivity_case)
    def save(name,value): (out/name).write_text(json.dumps(value,indent=2,default=str))
    save('invocation.json',sys.argv);save('differential_sensitivity.json',c);save('schedule.json',s)
    criteria=json.loads((module/'ground_stop_criteria.json').read_text());save('criteria.json',criteria)
    save('provenance.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        status=subprocess.check_output(['git','status','--short'],text=True),start_unix_s=time.time(),
        gpu=subprocess.check_output(['nvidia-smi'],text=True)))
    hashes={}
    for path in list(module.glob('*.py'))+list(module.glob('*.json'))+[repo/'scripts/user/eval_cobra_flex.py']:
        relative=path.relative_to(repo);dest=out/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(path.read_bytes());hashes[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    save('source_hashes.json',hashes)
    sim=rec=None
    try:
        source=audit_source(args.five_body_usd)
        assert source['usd_sha256']==criteria['usd_sha256']
        save('source_asset_audit.json',source)
        save('geometry_audit.json',geometry_audit(args.five_body_usd))
        base=load_config('kp_x2',c['physics_dt_s'])
        p={k:base[k] for k in ('variant','actuator','simulation','feedback')}
        p.update(geometry=dict(wheel_radius_m=source['wheels']['front_left']['radius_m'],
            wheel_width_m=source['wheels']['front_left']['width_m'],wheelbase_m=source['wheelbase_m'],
            physical_track_m=source['physical_track_m'],total_mass_kg=source['mass_sum_kg'],
            source='supplied_USD_not_procedural_asset'),observation_timing=criteria['feedback'],current_status=criteria['current_status'])
        normalized=copy.deepcopy(p);normalized['simulation']['physics_dt_s']=.001
        save('reference_audit.json',reference_check(normalized,source,args.actuator_reference))
        if contract is not None:
            historical_parameters = copy.deepcopy(p)
            p = contract.candidate_config(p, args.sensitivity_case)
            save('single_variable_audit.json', contract.single_variable_audit(historical_parameters,p,args.sensitivity_case))
        save('config.json',p)
        dt,control_dt,servo_dt=c['physics_dt_s'],c['control_dt_s'],c['servo_dt_s']
        decimation=round(control_dt/dt);stride=round(servo_dt/dt)
        torch.manual_seed(c['seed']);np.random.seed(c['seed'])
        sim=SimulationContext(SimulationCfg(dt=dt,device=args.device,render_interval=decimation))
        sim.set_camera_view([4,-4,3],[2,0,0])
        cfg=five_body_scene_config(p,args.five_body_usd.resolve(),airborne=s['airborne'])
        if s['airborne']:
            cfg.robot.spawn.func=spawn_ground_five_body
            cfg.imu=ImuCfg(prim_path='{ENV_REGEX_NS}/Cobra/base_link',update_period=0.,gravity_bias=(0.,0.,9.81))
        old=cfg.robot.actuators['wheels']
        cfg.robot.init_state.rot=tuple(float(x) for x in task.quaternion(args.sensitivity_case))
        if c['roll_rad'] or c['yaw_rad']:
            cfg.robot.spawn.func=spawn_precise_orientation
        servo_class=ConstantLowSpeedServoCfg if c['envelope']!='linear' else SampledCobraSpeedServoCfg
        cfg.robot.actuators['wheels']=servo_class(joint_names_expr=old.joint_names_expr,
            parameters=old.parameters,physics_dt_s=servo_dt,solver_dt_s=dt,effort_limit=old.effort_limit,
            velocity_limit=old.velocity_limit,effort_limit_sim=old.effort_limit_sim,
            velocity_limit_sim=old.velocity_limit_sim,armature=old.armature,friction=old.friction)
        scene=InteractiveScene(cfg);sim.reset();robot=scene['robot']
        robot.write_joint_state_to_sim(torch.zeros_like(robot.data.joint_pos),torch.zeros_like(robot.data.joint_vel))
        scene.reset();sim.forward()
        rec=SensitivityRecorder(scene,sim,p,out,criteria)
        save('spawn_state.json',dict(configured_quaternion_wxyz=cfg.robot.init_state.rot,
            actual_root=robot.data.root_state_w[0].cpu().tolist(),
            wheel_centers={w:robot.data.body_pos_w[0,b].cpu().tolist() for w,b in rec.bodies.items()},
            initial_clearance_note='Wheel-center z minus schema radius; tilted-axis support correction in analysis',
            initial_joint_pos=robot.data.joint_pos[0].cpu().tolist(),
            initial_joint_vel=robot.data.joint_vel[0].cpu().tolist()))
        expected=dict.fromkeys(WHEELS,[.8,.6]);audit=air_runtime_audit(robot,rec,source) if s['airborne'] else runtime_audit(robot,rec,source,expected)
        audit['physx_wheel_materials']=audit_physx_materials(robot,expected)
        historical=json.loads((args.actuator_reference/'asset_audit.json').read_text())
        if contract is not None:
            historical['servo_parameters']['torque_limit_nm'] = c['torque_limit_nm']
        for key,value in historical.items():
            if key not in ('collisions','fixed_base') and audit[key]!=value:raise RuntimeError(f'Frozen runtime differs: {key}')
        audit.update(frozen_runtime_dynamics_match=contract is None,candidate_runtime_match=contract is not None,
                     envelope=c['envelope'],solver_dt_s=dt,servo_dt_s=servo_dt,
                     mapping_track_m=c['mapping_track_m'],scene='single seamless infinite horizontal high-traction plane')
        if contract is not None:
            actuator = robot.actuators['wheels']
            capacity = c['torque_limit_nm']
            assert torch.allclose(actuator.effort_limit, torch.full_like(actuator.effort_limit,capacity))
            assert all(w['solver_effort_limit_nm'] >= capacity for w in audit['wheels'].values())
            save('torque_capacity_audit.json',dict(capacity_nm=capacity,
                explicit_effort_limit_nm=actuator.effort_limit.cpu().tolist(),
                configured_effort_limit_sim_nm=cfg.robot.actuators['wheels'].effort_limit_sim,
                actual_solver_limits_nm={w:v['solver_effort_limit_nm'] for w,v in audit['wheels'].items()},
                servo_parameters=actuator.cfg.parameters, historical_reference_pass=True,
                candidate_single_variable_pass=True))
        stage=get_current_stage();root=stage.GetPrimAtPath('/World/envs/env_0/Cobra')
        bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeLocalBound(root).ComputeAlignedBox()
        audit['conservative_asset_bbox_m']=[list(bbox.GetMin()),list(bbox.GetMax())]
        save('asset_audit.json',audit);save('scene_config.json',cfg.to_dict())
        stage.GetRootLayer().Export(str(out/'scene.usda'))
        ids=list(rec.joints.values());target=torch.zeros((1,4),device=robot.device)
        radius=p['geometry']['wheel_radius_m'];ramp=np.zeros(4)
        max_delta=servo_dt/criteria['command_ramp_s_per_rpm']*2*math.pi/60
        with torch.inference_mode():
            robot.set_joint_velocity_target(target,joint_ids=ids)
            for k in range(-round(c['settle_s']/dt),0):
                rec.before_write();scene.write_data_to_sim();rec.after_write();sim.step(render=False);scene.update(dt)
                rec.after_physics(k,k//decimation,k%decimation,-1,dt,settling=True)
            rec.initial_angles=dict(rec.unwrapped_angles)
            save('initial_state.json',dict(root=robot.data.root_state_w[0].cpu().tolist(),
                com_position_w_m=robot.data.root_com_state_w[0,:3].cpu().tolist(),
                joint_pos=robot.data.joint_pos[0].cpu().tolist(),joint_vel=robot.data.joint_vel[0].cpu().tolist(),
                contacts_n={w:rec.last[w]['contact_force_norm_n'] for w in WHEELS},
                initialization='1s zero-speed settling, no post-settle reset or teleport'))
            for step in range(s['steps']):
                t=step*control_dt;rec.snapshot(t,ramp);index=task.phase_index(args.sensitivity_case,t)
                v,yaw=task.command(args.sensitivity_case,t);rec.reference=v;rec.reference_yaw=yaw
                rec.planner_status=s['phases'][index]['name']
                theoretical=task.wheel_targets(v,yaw,radius)
                rec.theoretical=theoretical
                packet=encode_wheels(dict(zip(WHEELS,theoretical)));rec.message=decode_command(packet)
                assert rec.message==decode_command(velocity_command(v,yaw,radius,c['mapping_track_m']))
                desired=np.array([rec.message[w] for w in WHEELS])
                continuous=task.reference(args.sensitivity_case,t)
                row=dict(control_step=step,send_time_s=t,effect_time_s=t,post_time_s=(step+1)*control_dt,
                    stage_index=index,continuous_speed_m_s=float(continuous[0]),continuous_yaw_rad_s=float(continuous[1]),
                    planner_speed_m_s=v,planner_yaw_rad_s=yaw,mapping_radius_m=radius,mapping_track_m=c['mapping_track_m'],
                    decoded_speed_m_s=radius*desired.mean(),decoded_yaw_rad_s=radius*(desired[1]-desired[0])/c['mapping_track_m'],
                    proportional_scale=min(1.,p['actuator']['no_load_speed_rad_s']/max(1e-15,float(np.abs(theoretical).max()))))
                for i,w in enumerate(WHEELS):row.update({f'{w}_theoretical_rad_s':theoretical[i],
                    f'{w}_decoded_rad_s':desired[i],f'{w}_wire_units':packet[WIRE_FIELDS[w]],f'{w}_effect_time_s':t})
                rec.mapping.append(row)
                for sub in range(decimation):
                    if sub%stride==0:ramp+=np.clip(desired-ramp,-max_delta,max_delta)
                    target[0]=torch.as_tensor(ramp,dtype=torch.float32,device=robot.device)
                    robot.set_joint_velocity_target(target,joint_ids=ids)
                    rec.before_write();scene.write_data_to_sim();rec.after_write()
                    sim.step(render=not args.headless and sub==decimation-1);scene.update(dt)
                    rec.after_physics(step*decimation+sub,step,sub,index,dt)
                rec.after_control(step,index,v,yaw,packet,control_dt)
                if step%100==99:print(f'PROGRESS {args.sensitivity_case} {step+1}/{s["steps"]}',flush=True)
            rec.flush()
        save('metadata.json',dict(task='CobraFlex-TorqueCapacity-4A2B2-v1' if contract else 'CobraFlex-DifferentialSensitivity-4A2AB-v1',scenario=c.get('scenario','differential_sensitivity'),
            baseline=c['baseline'],envelope=c['envelope'],initial_roll_rad=c['roll_rad'],initial_yaw_rad=c['yaw_rad'],case=args.sensitivity_case,
            airborne=s['airborne'],minimum_clearance_m=rec.min_clearance,maximum_contact_n=rec.max_contact,
            maximum_root_displacement_m=rec.max_root_displacement,steps=rec.control.count,physics_steps=rec.truth.count,wheel_physics_rows=rec.physics.count,
            settling_steps=rec.settling.count//4,deployment_rows=rec.deploy.count,duration_s=s['steps']*control_dt,
            physics_dt_s=dt,servo_update_period_s=servo_dt,control_dt_s=control_dt,seed=c['seed'],
            termination_reason='evaluation_horizon',automatic_resets=0,mpc_used=False,policy_used=False,
            protection_used=False,hardware_validated=False,iq_valid=False,usd_path=source['usd_path'],usd_sha256=source['usd_sha256'],
            current_source='derived model torque/Kt, not measured Iq',command_effect='ideal simultaneous atsend; servo/ramp discrete1ms; existing async feedback retained',
            runtime=dict(python=sys.executable,isaac_sim=(repo/'_isaac_sim/VERSION').read_text().strip(),
                versions={k:importlib.metadata.version(k) for k in ('isaaclab','torch','numpy')}),wall_time_s=time.monotonic()-start))
        print(f'COMPLETE {args.sensitivity_case} {out}',flush=True)
    except BaseException:
        (out/'error.txt').write_text(traceback.format_exc());raise
    finally:
        if rec is not None:rec.close()
        if sim is not None:sim.stop()
