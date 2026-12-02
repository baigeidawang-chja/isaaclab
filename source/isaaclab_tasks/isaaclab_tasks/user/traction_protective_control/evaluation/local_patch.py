"""Finite, coplanar collision tiles for matched local-material experiments."""

from __future__ import annotations

import math

from pxr import PhysxSchema, UsdPhysics, UsdShade

from isaacsim.core.utils.stage import get_current_stage
import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
from isaaclab.utils import configclass


class LocalPatchTerrain(TerrainImporter):
    def import_ground_plane(self, key, size=(2.0e6, 2.0e6)):
        cfg = self.cfg
        if not (0 < cfg.patch_length < 20 and 0 < cfg.patch_half_width < 10):
            raise ValueError("Invalid local patch dimensions.")
        x0, x1 = cfg.patch_start_x, cfg.patch_start_x + cfg.patch_length
        if not (-10 < x0 < x1 < 30):
            raise ValueError("Patch must be inside the finite ground.")
        w = cfg.patch_half_width
        self.tile_specs = [
            ("approach", -10.0, x0, -10.0, 10.0),
            ("patch", x0, x1, -w, w),
            ("exit", x1, 30.0, -10.0, 10.0),
            ("left_side", x0, x1, w, 10.0),
            ("right_side", x0, x1, -10.0, -w),
        ]
        for name, xa, xb, ya, yb in self.tile_specs:
            low = cfg.patch_condition == "low" and name == "patch"
            material = sim_utils.RigidBodyMaterialCfg(
                static_friction=0.2 if low else 0.8,
                dynamic_friction=0.15 if low else 0.6,
                restitution=0.0, friction_combine_mode="min", restitution_combine_mode="min",
            )
            tile = sim_utils.CuboidCfg(
                size=(xb - xa, yb - ya, 0.2),
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.02, rest_offset=0.0),
                physics_material=material,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.47, 0.42)),
            )
            tile.func(f"{cfg.prim_path}/{name}", tile,
                      translation=((xa + xb) / 2, (ya + yb) / 2, -0.1))

    def audit(self, robot, wheel_joint_names):
        stage = get_current_stage()
        tiles = []
        for name, xa, xb, ya, yb in self.tile_specs:
            path = f"{self.cfg.prim_path}/{name}/geometry/mesh"
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI):
                raise RuntimeError(f"Missing tile collision: {path}")
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            if not material:
                raise RuntimeError(f"No bound physics material: {path}")
            api = UsdPhysics.MaterialAPI(material.GetPrim())
            physx = PhysxSchema.PhysxMaterialAPI(material.GetPrim())
            coefficients = (api.GetStaticFrictionAttr().Get(), api.GetDynamicFrictionAttr().Get())
            expected = (0.2, 0.15) if self.cfg.patch_condition == "low" and name == "patch" else (0.8, 0.6)
            if not all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(coefficients, expected)):
                raise RuntimeError(f"Wrong actual material on {path}: {coefficients}")
            if physx.GetFrictionCombineModeAttr().Get() != "min":
                raise RuntimeError(f"Wrong friction combine mode on {path}")
            tiles.append(dict(name=name, collision_path=path, material_path=str(material.GetPath()),
                              bounds_xy_m=[xa, xb, ya, yb], top_z_m=0.0, thickness_m=0.2,
                              static_friction=coefficients[0], dynamic_friction=coefficients[1],
                              combine_mode="min", contact_offset_m=0.02, rest_offset_m=0.0))
        wheel_bodies = {}
        for label, joint_name in wheel_joint_names.items():
            matches = [p for p in stage.Traverse() if p.GetName() == joint_name and p.IsA(UsdPhysics.Joint)]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one wheel joint {joint_name}, got {len(matches)}")
            targets = UsdPhysics.Joint(matches[0]).GetBody1Rel().GetTargets()
            body_prim = stage.GetPrimAtPath(targets[0])
            while body_prim and body_prim.GetName() not in robot.body_names:
                body_prim = body_prim.GetParent()
            name = body_prim.GetName() if body_prim else ""
            if name not in robot.body_names:
                raise RuntimeError(f"Wheel body {name} not in articulation: {robot.body_names}")
            wheel_bodies[label] = {"name": name, "id": robot.body_names.index(name),
                                   "usd_path": str(body_prim.GetPath()),
                                   "joint_body1_relationship": str(targets[0])}
        return {
            "condition": self.cfg.patch_condition, "tiles": tiles, "wheel_bodies": wheel_bodies,
            "event_method": "Geometric wheel-body center crossing, not measured contact/material membership.",
            "event_resolution_s": 0.05,
            "no_infinite_plane_under_tiles": not bool(stage.GetPrimAtPath(f"{self.cfg.prim_path}/terrain")),
        }


@configclass
class LocalPatchTerrainCfg(TerrainImporterCfg):
    class_type: type = LocalPatchTerrain
    terrain_type: str = "plane"
    patch_condition: str = "control"
    patch_start_x: float = 3.0
    patch_length: float = 2.0
    patch_half_width: float = 2.0
