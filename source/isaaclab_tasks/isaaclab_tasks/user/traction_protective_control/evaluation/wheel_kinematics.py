"""Read-only wheel-axis audit and simultaneous wheel-center kinematics for offline supervision."""

import numpy as np
import torch
from pxr import Gf, UsdGeom, UsdPhysics
from isaacsim.core.utils.stage import get_current_stage
from isaaclab.utils.math import quat_rotate


class WheelKinematics:
    def __init__(self, robot, wheel_names, scene_audit):
        self.robot = robot
        stage = get_current_stage()
        cache = UsdGeom.XformCache()
        self.records = {}
        for wheel, joint_name in wheel_names.items():
            joint_prim = next(p for p in stage.Traverse() if p.GetName() == joint_name and p.IsA(UsdPhysics.RevoluteJoint))
            joint = UsdPhysics.RevoluteJoint(joint_prim)
            body = scene_audit["wheel_bodies"][wheel]
            child = stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
            root = stage.GetPrimAtPath(body["usd_path"])
            child_world, root_world = cache.GetLocalToWorldTransform(child), cache.GetLocalToWorldTransform(root)
            to_root = root_world.GetInverse()
            axis_name = joint.GetAxisAttr().Get()
            axis = Gf.Vec3d(*{"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[axis_name])
            q = joint.GetLocalRot1Attr().Get()
            local_axis = Gf.Rotation(Gf.Quatd(q.GetReal(), Gf.Vec3d(q.GetImaginary()))).TransformDir(axis)
            world_axis = np.array(child_world.TransformDir(local_axis))
            world_axis /= np.linalg.norm(world_axis)
            body_axis = np.array(to_root.TransformDir(Gf.Vec3d(*world_axis)))
            body_axis /= np.linalg.norm(body_axis)
            center = to_root.Transform(child_world.Transform(Gf.Vec3d(joint.GetLocalPos1Attr().Get())))
            rolling = np.cross(world_axis, [0, 0, 1])
            rolling /= np.linalg.norm(rolling)
            sign = 1.0 if rolling[0] > 0 else -1.0
            if abs(rolling[0]) < 0.95:
                raise RuntimeError(f"Unexpected initial wheel rolling axis: {wheel}: {rolling}")
            self.records[wheel] = {
                "joint_name": joint_name, "body_name": body["name"], "body_id": body["id"],
                "joint_axis_token": axis_name, "positive_joint_axis_body": body_axis.tolist(),
                "positive_joint_axis_initial_world": world_axis.tolist(), "encoder_forward_sign": sign,
                "joint_center_body_m": list(center), "body_origin_to_axis_distance_m": float(np.linalg.norm(center)),
                "source": "USD joint Body1 localPos1/localRot1 transformed through any child Xform into articulation actor frame",
            }
        self.ids = [r["body_id"] for r in self.records.values()]
        self.axes = torch.tensor([r["positive_joint_axis_body"] for r in self.records.values()], device=robot.device)
        self.centers = torch.tensor([r["joint_center_body_m"] for r in self.records.values()], device=robot.device)
        self.signs = torch.tensor([r["encoder_forward_sign"] for r in self.records.values()], device=robot.device)

    def sample(self):
        data, ids = self.robot.data, self.ids
        q = data.body_quat_w[0, ids]
        axes = quat_rotate(q, self.axes)
        vertical = torch.zeros_like(axes)
        vertical[:, 2] = 1
        rolling = torch.linalg.cross(axes, vertical, dim=-1) * self.signs[:, None]
        rolling /= torch.linalg.vector_norm(rolling, dim=-1, keepdim=True).clamp_min(1e-8)
        positions = data.body_pos_w[0, ids] + quat_rotate(q, self.centers)
        # body_lin_vel_w is COM velocity; shift to the audited joint-axis point.
        offsets_from_com = quat_rotate(q, self.centers - data.com_pos_b[0, ids])
        velocity = data.body_lin_vel_w[0, ids] + torch.linalg.cross(data.body_ang_vel_w[0, ids], offsets_from_com, dim=-1)
        values = {}
        for i, wheel in enumerate(self.records):
            for field, tensor in (("axle_center", positions), ("axle_velocity", velocity), ("rolling_direction", rolling)):
                unit = "m" if field == "axle_center" else "m_s" if field == "axle_velocity" else "unit"
                for axis, value in zip("xyz", tensor[i].detach().cpu().tolist()):
                    values[f"{field}_{wheel}_{axis}_{unit}"] = value
            values[f"wheel_ground_speed_direct_{wheel}_m_s"] = float((velocity[i]*rolling[i]).sum().item())
        return values
