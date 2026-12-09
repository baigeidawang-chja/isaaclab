"""Cobra geometry from official meshes, with explicitly simplified dynamics."""

from pathlib import Path
import math
import struct
import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, Vt
from isaacsim.core.utils.stage import get_current_stage
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from .protocol import WHEELS

JOINTS = {wheel: f"{wheel}_wheel_joint" for wheel in WHEELS}
PREFIX = {"front_left": "left_up", "front_right": "right_up", "rear_left": "left_down", "rear_right": "right_down"}


def stl_vertices(path):
    data = Path(path).read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * count:
        raise ValueError(f"Expected binary STL: {path}")
    dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    return np.frombuffer(data, offset=84, count=count, dtype=dtype)["vertices"].reshape(-1, 3).copy() * .001


def visual_mesh(stage, path, filename, wheel=None):
    points = stl_vertices(filename)
    if wheel is not None:
        # Official roll=pi/2, local axle=-Z -> world +Y. Move tread center to actor origin.
        points = points[:, [0, 2, 1]] * np.array([1., -1., 1.])
        points[:, 1] += .010 if "left" in wheel else -.010
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * (len(points) // 3))
    mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([(.18, .20, .22) if wheel else (.44, .48, .51)])


def rigid_body(stage, path, position, mass, inertia, com=(0., 0., 0.), angular_limit=50.):
    body = UsdGeom.Xform.Define(stage, path)
    body.AddTranslateOp().Set(Gf.Vec3d(*position))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    m = UsdPhysics.MassAPI.Apply(body.GetPrim())
    m.CreateMassAttr(mass)
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    m.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    physx = PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
    physx.CreateMaxAngularVelocityAttr(math.degrees(angular_limit))
    physx.CreateAngularDampingAttr(0.)
    physx.CreateLinearDampingAttr(0.)
    return body


def collision(prim, material, cfg):
    UsdPhysics.CollisionAPI.Apply(prim)
    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr(cfg["contact_offset_m"])
    api.CreateRestOffsetAttr(cfg["rest_offset_m"])
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


@sim_utils.clone
def spawn_cobra(prim_path, cfg, translation=None, orientation=None, **kwargs):
    p, stage = cfg.parameters, get_current_stage()
    g, simulation, a = p["geometry"], p["simulation"], p["actuator"]
    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp().Set(Gf.Vec3d(*(translation or (0., 0., 0.))))
    q = orientation or (1., 0., 0., 0.)
    root.AddOrientOp().Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    ar = PhysxSchema.PhysxArticulationAPI.Apply(root.GetPrim())
    ar.CreateEnabledSelfCollisionsAttr(False)
    ar.CreateSolverPositionIterationCountAttr(simulation["solver_position_iterations"])
    ar.CreateSolverVelocityIterationCountAttr(simulation["solver_velocity_iterations"])
    ar.CreateSleepThresholdAttr(0.)
    material = UsdShade.Material.Define(stage, prim_path + "/tire_material")
    mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat.CreateStaticFrictionAttr(simulation["static_friction"])
    mat.CreateDynamicFrictionAttr(simulation["dynamic_friction"])
    mat.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("min")
    body_mass = g["total_mass_kg"] - 4 * (g["wheel_mass_kg"] + g["carrier_mass_kg"])
    size = np.array(g["body_collision_size_m"])
    inertia = body_mass / 12 * (np.sum(size**2) - size**2)
    base_path = prim_path + "/base_link"
    rigid_body(stage, base_path, (0., 0., 0.), body_mass, inertia,
               (0., 0., g["body_com_z_m"]), a["rigid_angular_limit_rad_s"])
    base_shape = UsdGeom.Cube.Define(stage, base_path + "/collision")
    base_shape.CreateSizeAttr(1.)
    base_shape.AddTranslateOp().Set(Gf.Vec3d(0., 0., g["body_com_z_m"]))
    base_shape.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    base_shape.CreateVisibilityAttr("invisible")
    collision(base_shape.GetPrim(), material, simulation)
    meshes = Path(cfg.official_meshes)
    visual_mesh(stage, base_path + "/visual", meshes / "bases/cobra_flex_base.stl")
    if cfg.fixed_base:
        joint = UsdPhysics.FixedJoint.Define(stage, prim_path + "/world_fixed_joint")
        joint.CreateBody1Rel().SetTargets([base_path])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*(translation or (0., 0., 0.))))
    for wheel in WHEELS:
        xyz = (g["wheelbase_m"] / 2 * (1 if "front" in wheel else -1),
               g["physical_track_m"] / 2 * (1 if "left" in wheel else -1),
               g["wheel_center_z_in_base_m"])
        carrier_path, wheel_path = prim_path + f"/{wheel}_carrier", prim_path + f"/{wheel}_wheel"
        rigid_body(stage, carrier_path, xyz, g["carrier_mass_kg"], [g["carrier_inertia_kg_m2"]]*3,
                   angular_limit=a["rigid_angular_limit_rad_s"])
        suspension = UsdPhysics.PrismaticJoint.Define(stage, prim_path + f"/{wheel}_suspension")
        suspension.CreateBody0Rel().SetTargets([base_path])
        suspension.CreateBody1Rel().SetTargets([carrier_path])
        suspension.CreateLocalPos0Attr(Gf.Vec3f(*xyz))
        suspension.CreateAxisAttr("Z")
        travel = p["suspension"]["travel_each_direction_m"]
        suspension.CreateLowerLimitAttr(-travel)
        suspension.CreateUpperLimitAttr(travel)
        drive = UsdPhysics.DriveAPI.Apply(suspension.GetPrim(), "linear")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(p["suspension"]["stiffness_n_m"])
        drive.CreateDampingAttr(p["suspension"]["damping_n_s_m"])
        drive.CreateMaxForceAttr(100.)
        drive.CreateTargetPositionAttr(0.)
        drive.CreateTargetVelocityAttr(0.)
        rigid_body(stage, wheel_path, xyz, g["wheel_mass_kg"], g["wheel_inertia_kg_m2"],
                   angular_limit=a["rigid_angular_limit_rad_s"])
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(wheel_path)).CreateThresholdAttr(0.)
        cylinder = UsdGeom.Cylinder.Define(stage, wheel_path + "/collision")
        cylinder.CreateAxisAttr("Y")
        cylinder.CreateRadiusAttr(g["wheel_radius_m"])
        cylinder.CreateHeightAttr(g["wheel_width_m"])
        cylinder.CreateVisibilityAttr("invisible")
        collision(cylinder.GetPrim(), material, simulation)
        visual_mesh(stage, wheel_path + "/visual", meshes / f"wheels/cobra_flex/{PREFIX[wheel]}_wheel_link.stl", wheel)
        joint = UsdPhysics.RevoluteJoint.Define(stage, prim_path + f"/{JOINTS[wheel]}")
        joint.CreateBody0Rel().SetTargets([carrier_path])
        joint.CreateBody1Rel().SetTargets([wheel_path])
        joint.CreateAxisAttr("Y")
        PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim()).CreateMaxJointVelocityAttr(math.degrees(a["solver_velocity_limit_rad_s"]))
    return root.GetPrim()


@configclass
class CobraSpawnCfg(sim_utils.SpawnerCfg):
    func: object = spawn_cobra
    parameters: dict = {}
    official_meshes: str = ""
    fixed_base: bool = False
