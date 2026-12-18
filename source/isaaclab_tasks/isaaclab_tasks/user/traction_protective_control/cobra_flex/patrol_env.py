"""GPU batched Cobra patrol. Physics truth stays outside the actor interface."""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from pxr import Gf, UsdGeom, PhysxSchema, UsdShade

import isaaclab.sim as sim
from isaaclab.scene import InteractiveScene
from . import slope_strip, long_strip, motion_demand
from .actuator import CobraSpeedServo
from .axle_traction import reference_check
from .config import five_body_scene_config, load_config
from .five_body_asset import MAPPING, audit_source, spawn_ground_five_body
from .review_servo import SampledCobraSpeedServoCfg
from .patrol import CFG, CONTROL, DT, OBS, SUB, WHEELS, Receiver, navigation, command, ramps, policy_row, rewards

FIELDS = ("com", "wheel_s", "velocity", "heading", "omega", "angle", "normal_z",
          "ramp", "request", "limited", "submitted", "integral")


class PatrolServo(CobraSpeedServo):
    """Resets are at control boundaries, always an integer number of servo periods."""
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.count = np.zeros(len(self.integral), dtype=np.int64)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = env_ids.cpu().numpy() if torch.is_tensor(env_ids) else env_ids
        self.count[slice(None) if ids is None else ids] = 0

    def compute(self, control_action, joint_pos, joint_vel):
        phase = self.count % 2
        self.count += 1
        if not phase.any():
            return super().compute(control_action, joint_pos, joint_vel)
        if not phase.all():
            # Preserve the unmodified model for each row, including asynchronous resets.
            keys = ("integral", "torque_state", "limited_torque", "computed_effort", "applied_effort")
            old = [getattr(self, k).clone() for k in keys]
            super().compute(control_action, joint_pos, joint_vel)
            hold = torch.as_tensor(phase[:, None], device=joint_vel.device, dtype=torch.bool)
            for key, saved in zip(keys, old):
                state = getattr(self, key)
                state.copy_(torch.where(hold, saved, state))
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = control_action.joint_velocities = None
        return control_action


def spawn_robots(path, cfg, translation, orientation):
    for root in sim.find_matching_prim_paths(path.rsplit("/", 1)[0]):
        spawn_ground_five_body(root+"/Cobra", cfg, translation, orientation)


def tiles(stage, root, condition, terrain=None, layout=None):
    cfg = terrain if terrain is not None else slope_strip.settings()
    g = cfg["geometry"]
    ground = UsdGeom.Xform.Define(stage, root+"/ground")
    q = slope_strip.quaternion(8)
    ground.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
    if layout is None:
        layout = [(name, a, b, ya, yb, condition if name == "strip" else "dry")
                  for name, a, b, ya, yb in long_strip.tile_specs(slope_strip.local_config(cfg))]
    for name, a, b, ya, yb, material in layout:
        mu = cfg["conditions"][material]
        tile = sim.CuboidCfg(size=(b-a,yb-ya,g["thickness_m"]),
            rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=g["contact_offset_m"], rest_offset=g["rest_offset_m"]),
            physics_material=sim.RigidBodyMaterialCfg(static_friction=mu[0], dynamic_friction=mu[1],
                restitution=0., friction_combine_mode="min", restitution_combine_mode="min"),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.45,.47,.42)))
        tile.func(root+"/ground/"+name, tile, translation=((a+b)/2,(ya+yb)/2,-g["thickness_m"]/2))


class PatrolEnv(gym.Env):
    """Vector API with single-environment spaces, matching skrl torch agent conventions."""
    def tile_layout(self, medium):
        return None

    def terrain_config(self):
        return slope_strip.settings()

    def task_reference(self):
        return np.where(self.tick<60, 0., np.where(self.fast & (self.tick>=300), .20, .05))

    point_recorder = None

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
            class_type=PatrolServo, physics_dt_s=.001, solver_dt_s=DT,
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
                or self.servo.cfg.parameters != frozen["actuator"] or self.servo.cfg.physics_dt_s != .001):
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

    def _position(self):
        return self.robot.data.root_com_state_w[:,:3].cpu().numpy().astype(float) @ self.tangent

    def _observe(self):
        self.ref = self.task_reference()
        self.pos = self._position()
        self.error = self.goal - (self.pos - self.origin)
        self.raw_nav, self.nav = navigation(self.ref, self.error)
        imu = self.scene["imu"].data
        self.imu = torch.stack((imu.lin_acc_b[:,0],imu.ang_vel_b[:,2]),1).cpu().numpy()
        rows = [policy_row(t*CONTROL,r,v,x,p,s,d.row) for t,r,v,x,p,s,d in
                zip(self.tick,self.ref,self.nav,self.imu,self.prev,self.sent,self.receiver)]
        self.frames = np.roll(self.frames,-1,axis=1)
        self.frames[:,-1] = rows
        obs = torch.as_tensor(self.frames.reshape(self.num_envs,-1), device=self.device)
        if not torch.isfinite(obs).all():
            raise RuntimeError("Nonfinite observation")
        return obs

    def reset_idx(self, indices):
        ids = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        r = self.robot
        r.write_root_state_to_sim(r.data.default_root_state[ids], ids)
        r.write_joint_state_to_sim(r.data.default_joint_pos[ids], r.data.default_joint_vel[ids], env_ids=ids)
        self.scene.reset(ids)
        self.tick[indices] = -20
        self.goal[indices] = self.ramp[indices] = self.sent[indices] = self.frames[indices] = 0.
        self.prev[indices] = 1.
        self.exit_tick[indices] = np.inf
        self.done[indices] = False
        for i in indices:
            self.receiver[i] = Receiver(self.timing)

    def reset(self, *, seed=None, options=None):
        if self.initialized:
            self.reset_idx(np.arange(self.num_envs))
        self.initialized = True
        for _ in range(20):
            self._advance(np.zeros(self.num_envs))
        self.tick[:] = 0
        self.origin[:] = self._position()
        self.initial = self.last_raw[-1].copy()
        return self._observe(), {}

    def _advance(self, desired):
        ramp = ramps(self.ramp, desired)
        self.ramp[:] = ramp[-1]
        gpu = torch.as_tensor(ramp, device=self.device, dtype=torch.float32)
        r, d, n = self.robot, self.robot.data, self.num_envs
        rows = []
        for j in range(SUB):
            if j % 2 == 0:
                if gpu.ndim == 3:
                    r.set_joint_velocity_target(gpu[j//2], joint_ids=self.jids)
                else:
                    r.set_joint_velocity_target(gpu[j//2,:,None].expand(-1,4))
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(DT)
            # The IMU is a one-step finite difference. Read both final consecutive samples.
            if j >= SUB-2:
                self.scene["imu"].data
            omega = d.joint_vel[:, self.jids]
            effort = d.applied_torque[:, self.jids]
            if self.detailed:
                contact = self.contacts.get_net_contact_forces(DT)[self.cids,2].view(n,4)
                if self.point_recorder is not None:
                    self.point_recorder.capture()
                state = (d.root_com_state_w[:,:3], d.body_pos_w[:,self.bids] @ self.axis,
                         d.root_lin_vel_w, d.heading_w[:,None], omega, d.joint_pos[:,self.jids], contact,
                         d.joint_vel_target[:,self.jids], d.computed_torque[:,self.jids],
                         self.servo.limited_torque[:,self.jids], effort, self.servo.integral[:,self.jids])
            else:
                state = (omega, effort, d.body_pos_w[:, self.bids] @ self.axis,
                         self.contacts.get_net_contact_forces(DT)[self.cids,2].view(n,4))
            rows.append(torch.cat(state,dim=1))
        self.last_raw = torch.stack(rows).cpu().numpy()
        if not np.isfinite(self.last_raw).all():
            raise RuntimeError("Nonfinite physics")
        if self.detailed:
            self.raw = dict(zip(FIELDS, np.split(self.last_raw,[3,7,10,11,15,19,23,27,31,35,39],axis=2)))
        else:
            self.raw = dict(zip(("omega","submitted","wheel_s","normal_z"), np.split(self.last_raw,4,axis=2)))

    def step(self, actions, *, bypass=None):
        a = actions.detach().cpu().numpy().reshape(self.num_envs).astype(float)
        if not np.all(np.isfinite(a) & (a>=0.) & (a<=1.)):
            raise ValueError("Physical ratio outside [0,1]")
        ref, t = self.ref, self.tick.copy()
        nav = self.nav if bypass is None else np.where(bypass,ref,self.nav)
        v = a * nav
        self.sent[:] = command(v,self.radius)
        self._advance(self.sent)
        before = self.pos
        self.tick += 1
        active = t>=0
        pos = self._position()
        self.origin[self.tick==0] = pos[self.tick==0]
        self.goal += ref*CONTROL
        wheel_s = self.raw["wheel_s"]
        crossed = (wheel_s>=2.30).all(axis=2)
        first = crossed.argmax(axis=0)
        new = crossed.any(axis=0) & np.isinf(self.exit_tick) & active
        self.exit_tick[new] = t[new]*SUB + first[new]+1
        terminated = (self.tick*SUB >= np.maximum(60000,self.exit_tick+4000))
        truncated = (self.tick>=1500) & ~terminated
        self.done |= terminated | truncated
        for i in np.flatnonzero(active):
            self.receiver[i].update(t[i],self.raw["omega"][:,i],self.raw["submitted"][:,i])
        terms = rewards(pos-before,ref,nav,a,self.prev,new)
        self.prev[active] = a[active]
        reward = sum(terms.values()) * active
        info = dict(tick=t, ref=ref, nav=nav, raw_nav=self.raw_nav, error=self.error,
                    v=v, sent=self.sent.copy(), action=a, imu=self.imu,
                    pos=pos, dx=pos-before, terms=terms, active=active, exit_tick=self.exit_tick.copy())
        if not self.evaluation and self.done.any():
            frames = self.frames
            info["final_observation"] = self._observe()
            self.frames = frames
            self.reset_idx(np.flatnonzero(self.done))
        obs = self._observe()
        column = lambda x: torch.as_tensor(x[:,None],device=self.device)
        return obs, column(reward.astype(np.float32)), column(terminated), column(truncated), info
