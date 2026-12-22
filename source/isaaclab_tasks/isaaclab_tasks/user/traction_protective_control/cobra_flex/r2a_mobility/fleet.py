"""R2A version of PatrolEnv scene construction; leave the G01 validation intact."""
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from pxr import PhysxSchema, UsdShade

import isaaclab.sim as sim
from isaaclab.scene import InteractiveScene
from .. import slope_strip
from ..axle_traction import reference_check
from ..config import five_body_scene_config, load_config
from ..five_body_asset import MAPPING, audit_source
from ..review_servo import SampledCobraSpeedServoCfg
from ..patrol import CFG, DT, OBS, SUB, WHEELS, Receiver
from ..patrol_env import PatrolEnv, PatrolServo, spawn_robots, tiles
from ..torque_capacity import candidate_config


class LoadedServo(PatrolServo):
    """E02 / E04 four-quadrant law, with independent update phases inherited from PatrolServo."""
    def compute(self, control_action, joint_pos, joint_vel):
        update = self.count % 2 == 0
        self.count += 1
        if update.any():
            p,dt = self.cfg.parameters,self.cfg.physics_dt_s
            cap,w = p["torque_limit_nm"],p["no_load_speed_rad_s"]
            drive = cap*((w-joint_vel.abs())/(w-8.)).clamp(0.,1.)
            high = torch.where(joint_vel>0,drive,cap)
            low = torch.where(joint_vel<0,-drive,-cap)
            err = control_action.joint_velocities-joint_vel
            req = p["kp_nm_per_rad_s"]*err+self.integral
            lim = req.clamp(low,high)
            integ = self.integral+dt*(p["ki_nm_per_rad"]*err+(lim-req)/p["antiwindup_time_s"])
            out = self.torque_state-math.expm1(-dt/p["response_time_s"])*(lim-self.torque_state)
            mask = None if update.all() else torch.as_tensor(update[:,None],device=joint_vel.device)
            for state,value in ((self.computed_effort,req),(self.limited_torque,lim),(self.integral,integ),
                                (self.torque_state,out),(self.applied_effort,out)):
                state.copy_(value if mask is None else torch.where(mask,value,state))
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = control_action.joint_velocities = None
        return control_action


class Configured(PatrolEnv):
    # CoordinationEnv delegates scene construction here via cooperative inheritance.
    def __init__(self, cases, data_root, output, detailed=False, history=1, evaluation=False):
        self.cases, self.output, self.detailed = cases, Path(output), detailed
        self.evaluation = evaluation
        self.num_envs = n = len(cases)
        self.history = history
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(history*len(OBS),), dtype=np.float32)
        self.action_space = gym.spaces.Box(0., 1., shape=(1,), dtype=np.float32)
        torch.manual_seed(42)
        np.random.seed(42)
        source = audit_source(Path.home()/"myproject/CobraFlex_5Body.usd")
        base = Path(data_root)/"cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2"
        frozen = json.loads((base/"config.json").read_text())
        audit = reference_check(frozen, source, base)
        self.timing = frozen["observation_timing"]
        self.radius = source["wheels"]["front_left"]["radius_m"]
        p = load_config("kp_x2", DT)
        if p["actuator"] != frozen["actuator"] or self.radius != frozen["geometry"]["wheel_radius_m"]:
            raise ValueError("Frozen G01 mismatch")
        selected = self.model_code
        base_checked = p["actuator"].copy()
        if selected == "A2":
            p = candidate_config(p, "E04")
        assert p["actuator"] == {**base_checked, "torque_limit_nm": .125 if selected == "A2" else .080}
        self.sim = sim.SimulationContext(sim.SimulationCfg(dt=DT, device="cuda:0", render_interval=SUB))
        cfg = five_body_scene_config(p, Path(source["usd_path"]), airborne=False)
        cfg.ground = None
        cfg.num_envs, cfg.env_spacing = n, 0.
        cfg.replicate_physics = False
        cfg.filter_collisions = False
        cfg.robot.spawn.func = spawn_robots
        cfg.robot.init_state.pos = tuple(slope_strip.frame(8) @ [0., 0., .002])
        cfg.robot.init_state.rot = slope_strip.quaternion(8)
        old = cfg.robot.actuators["wheels"]
        cfg.robot.actuators["wheels"] = SampledCobraSpeedServoCfg(
            class_type=PatrolServo if selected=="A0" else LoadedServo, physics_dt_s=.001, solver_dt_s=DT,
            **{k:getattr(old,k) for k in ("joint_names_expr","parameters","effort_limit","velocity_limit",
                                          "effort_limit_sim","velocity_limit_sim","armature","friction")})
        self.scene = scene = InteractiveScene(cfg)
        terrain = self.terrain_config()
        for root, (_, medium) in zip(scene.env_prim_paths, cases):
            tiles(scene.stage, root, medium, terrain, self.tile_layout(medium))
        # Co-location avoids changing contact precision by translating the test track.
        if n > 1:
            scene.filter_collisions([])
        self.sim.reset()
        self.robot = robot = scene["robot"]
        self.device = robot.device
        self.servo = robot.actuators["wheels"]
        robot.write_joint_state_to_sim(torch.zeros_like(robot.data.joint_pos), torch.zeros_like(robot.data.joint_vel))
        scene.reset()
        self.sim.forward()
        self.jids = [robot.joint_names.index(MAPPING[w]["joint"]) for w in WHEELS]
        self.bids = [robot.body_names.index(MAPPING[w]["body"]) for w in WHEELS]
        self.tangent = slope_strip.frame(8)[:,0]
        self.axis = torch.tensor(self.tangent, device=self.device, dtype=torch.float32)
        view = robot.root_physx_view
        if robot.is_fixed_base or robot.num_bodies != 5 or robot.num_joints != 4 or len(view.link_paths)!=n:
            raise RuntimeError("Expected batched free five-body articulations")
        if (view.get_dof_stiffnesses().any() or view.get_dof_dampings().any()
                or not np.allclose(view.get_masses().cpu().numpy().sum(1), 2.375)
                or self.servo.cfg.parameters != p["actuator"] or self.servo.cfg.physics_dt_s != .001):
            raise RuntimeError("Mass/drive/servo drift")
        roots = [paths[0].split("/Cobra/")[0] for paths in view.link_paths]
        if roots != scene.env_prim_paths:
            raise RuntimeError(f"Body order {roots}")
        mats = {}
        for i, root in enumerate(roots):
            layout = self.tile_layout(cases[i][1])
            materials = ({row[0]:row[-1] for row in layout} if layout is not None
                         else {"approach":"dry","strip":cases[i][1],"exit":"dry"})
            for name in (*materials,*[MAPPING[w]["body"] for w in WHEELS]):
                wheel = name.startswith("wheel_")
                path = root + ("/Cobra/" if wheel else "/ground/") + name
                shape = robot._physics_sim_view.create_rigid_body_view(path)
                val = shape.get_material_properties()[0].cpu().numpy()
                mu = terrain["conditions"][materials.get(name,"dry")]
                prim = scene.stage.GetPrimAtPath(path if wheel else path+"/geometry/mesh")
                if wheel:
                    from pxr import Usd, UsdPhysics
                    prim = next(p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI))
                mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
                combine = PhysxSchema.PhysxMaterialAPI(mat.GetPrim()).GetFrictionCombineModeAttr().Get()
                if not np.allclose(val, [*mu,0.]) or combine != "min":
                    raise RuntimeError(f"Material mismatch {path} {val} {combine}")
                mats[path] = val.tolist()
        self.contacts = self.sim.physics_sim_view.create_rigid_contact_view("/World/envs/env_*/Cobra/wheel_*")
        paths = list(self.contacts.sensor_paths)
        self.cids = [paths.index(root+"/Cobra/"+MAPPING[w]["body"]) for root in roots for w in WHEELS]
        cap=p["actuator"]["torque_limit_nm"]
        assert torch.allclose(self.servo.effort_limit,torch.full_like(self.servo.effort_limit,cap))
        assert view.get_dof_max_forces().min().item() >= cap
        assert (type(self.servo) is LoadedServo) == (selected!="A0")
        audit.update(G01_checked=True,model=selected,historical_law=selected=="A0",
            simulation_candidate=selected!="A0",knee=8. if selected!="A0" else 0.,
            explicit_limit=self.servo.effort_limit.cpu().tolist(), solver=view.get_dof_max_forces().cpu().tolist(),
            velocity=view.get_dof_max_velocities().cpu().tolist(),servo=type(self.servo).__name__)
        audit.update(source=source, actuator=self.servo.cfg.parameters, materials_min=mats, cases=cases,
                     timing=self.timing, contact_paths=paths, joint_ids=self.jids, body_ids=self.bids,
                     clock=CFG["timing_s"], geometry=slope_strip.settings()["geometry"], iq_valid=False)
        (self.output/"runtime.json").write_text(json.dumps(audit, indent=2))
        self.tick = np.full(n, -20)
        self.fast = np.array([v=="V2" for v,_ in cases])
        self.receiver = [Receiver(self.timing) for _ in cases]
        self.origin, self.goal, self.ramp, self.sent = np.zeros((4,n))
        self.prev = np.ones(n)
        self.frames = np.zeros((n,history,len(OBS)), np.float32)
        self.exit_tick = np.full(n, np.inf)
        self.initialized = False
        self.done = np.zeros(n, bool)
