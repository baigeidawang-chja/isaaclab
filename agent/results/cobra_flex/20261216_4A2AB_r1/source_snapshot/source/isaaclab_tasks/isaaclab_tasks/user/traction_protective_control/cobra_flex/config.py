"""Standalone scene/task configuration, with no legacy Gym or PPO changes."""

import copy
import json
from pathlib import Path
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ImuCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from .actuator import CobraSpeedServoCfg
from .asset import CobraSpawnCfg, JOINTS

CONFIG = Path(__file__).with_name("baseline.json")
VARIANTS = ("nominal", "kp_x2", "inertia_half", "torque_half", "response_x2", "torque_x2")


def load_config(variant="nominal", dt=.01):
    if variant not in VARIANTS:
        raise ValueError(variant)
    p = json.loads(CONFIG.read_text())
    p["simulation"]["physics_dt_s"] = dt
    if variant == "kp_x2":
        p["actuator"]["kp_nm_per_rad_s"] *= 2
    elif variant == "inertia_half":
        p["geometry"]["wheel_inertia_kg_m2"] = [v * .5 for v in p["geometry"]["wheel_inertia_kg_m2"]]
    elif variant == "torque_half":
        p["actuator"]["torque_limit_nm"] *= .5
    elif variant == "torque_x2":
        p["actuator"]["torque_limit_nm"] *= 2
    elif variant == "response_x2":
        p["actuator"]["response_time_s"] *= 2
    p["variant"] = variant
    return p


@configclass
class CobraSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.8, dynamic_friction=.6,
                                                      restitution=0., friction_combine_mode="min")))
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.))
    robot: ArticulationCfg = None


def scene_config(parameters, official_meshes, airborne=False):
    p = copy.deepcopy(parameters)
    a, g, s = p["actuator"], p["geometry"], p["suspension"]
    config = CobraSceneCfg(num_envs=1, env_spacing=3.)
    config.robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Cobra",
        spawn=CobraSpawnCfg(parameters=p, official_meshes=str(official_meshes), fixed_base=airborne),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0., 0., 1.0 if airborne else g["wheel_radius_m"] - g["wheel_center_z_in_base_m"] + .002),
            joint_pos={".*": 0.}, joint_vel={".*": 0.}),
        actuators={
            "wheels": CobraSpeedServoCfg(
                joint_names_expr=list(JOINTS.values()), parameters=a,
                physics_dt_s=p["simulation"]["physics_dt_s"],
                effort_limit=a["torque_limit_nm"], effort_limit_sim=1.,
                velocity_limit=a["no_load_speed_rad_s"], velocity_limit_sim=a["solver_velocity_limit_rad_s"],
                armature=a["armature_kg_m2"], friction=a["joint_friction"]),
            "suspension": ImplicitActuatorCfg(
                joint_names_expr=[".*_suspension"], stiffness=s["stiffness_n_m"], damping=s["damping_n_s_m"],
                effort_limit_sim=100., velocity_limit_sim=2., armature=0., friction=0.),
        },
    )
    return config


@configclass
class CobraGroundSceneCfg(CobraSceneCfg):
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Cobra/base_link", update_period=0.,
                 gravity_bias=(0., 0., 9.81))


def five_body_scene_config(parameters, usd_path, airborne=True):
    """Supplied USD; default remains the historical fixed, airborne bench."""
    from .five_body_asset import MAPPING, spawn_five_body, spawn_ground_five_body

    a = parameters["actuator"]
    config = (CobraSceneCfg if airborne else CobraGroundSceneCfg)(num_envs=1, env_spacing=3.)
    config.robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Cobra",
        spawn=sim_utils.UsdFileCfg(
            func=spawn_five_body if airborne else spawn_ground_five_body,
            usd_path=str(usd_path), activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=airborne, enabled_self_collisions=False,
                solver_position_iteration_count=8, solver_velocity_iteration_count=4)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., 1. if airborne else .002),
                                                 joint_pos={".*": 0.}, joint_vel={".*": 0.}),
        actuators={"wheels": CobraSpeedServoCfg(
            joint_names_expr=[MAPPING[w]["joint"] for w in MAPPING], parameters=a,
            physics_dt_s=parameters["simulation"]["physics_dt_s"],
            effort_limit=a["torque_limit_nm"], effort_limit_sim=1.,
            velocity_limit=a["no_load_speed_rad_s"], velocity_limit_sim=a["solver_velocity_limit_rad_s"],
            armature=a["armature_kg_m2"], friction=a["joint_friction"])},
    )
    return config
