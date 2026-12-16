"""Node2 contact-only intervention; historical ground-stop behavior stays unchanged."""

import hashlib
import json
from pathlib import Path
import numpy as np
from .protocol import WHEELS


def settings():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


def wheel_materials(group):
    c = settings()
    if group not in c["front_rear_groups"]:
        raise ValueError(group)
    return {w: c["materials"][group[0 if w.startswith("front_") else 1]] for w in WHEELS}


def bind_axle_materials(group):
    from pxr import Usd, UsdPhysics
    from isaacsim.core.utils.stage import get_current_stage
    import isaaclab.sim as sim_utils
    from .five_body_asset import MAPPING

    stage = get_current_stage()
    expected = wheel_materials(group)
    root = "/World/envs/env_0/Cobra"
    for axis in ("front", "rear"):
        friction = expected[axis + "_left"]
        path = root + "/node2_" + axis + "_material"
        cfg = sim_utils.RigidBodyMaterialCfg(static_friction=friction[0], dynamic_friction=friction[1],
                                             restitution=0., friction_combine_mode="min")
        cfg.func(path, cfg)
        for wheel in (axis + "_left", axis + "_right"):
            count = 0
            for prim in Usd.PrimRange(stage.GetPrimAtPath(root + "/" + MAPPING[wheel]["body"])):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    sim_utils.bind_physics_material(str(prim.GetPath()), path)
                    count += 1
            if count == 0:
                raise RuntimeError(f"No collision shapes for {wheel}")
    return expected


def reference_check(parameters, source, reference):
    reference = Path(reference).resolve(strict=True)
    read = lambda name: json.loads((reference/name).read_text())
    old, meta, audit = read("config.json"), read("metadata.json"), read("asset_audit.json")
    if parameters != old or parameters["variant"] != "kp_x2":
        raise RuntimeError("Node2 configuration differs from frozen G01_kp_x2")
    if source != audit["source"] or source["usd_sha256"] != meta["usd_sha256"]:
        raise RuntimeError("Node2 source USD differs from frozen G01_kp_x2")
    if audit["servo_parameters"] != parameters["actuator"] or audit["servo_physics_dt_s"] != .001:
        raise RuntimeError("Frozen reference runtime servo is inconsistent")
    return {"reference": str(reference), "full_config_equal": True, "source_USD_equal": True,
            "reference_hashes": {n: hashlib.sha256((reference/n).read_bytes()).hexdigest()
                                 for n in ("config.json", "metadata.json", "asset_audit.json")}}


def audit_physx_materials(robot, expected):
    from .five_body_asset import MAPPING
    result = {}
    for wheel in WHEELS:
        bid = robot.body_names.index(MAPPING[wheel]["body"])
        link = robot.root_physx_view.link_paths[0][bid]
        view = robot._physics_sim_view.create_rigid_body_view(link)
        values = view.get_material_properties()[0].cpu().numpy()
        if not np.allclose(values, [*expected[wheel], 0.], rtol=0, atol=1e-6):
            raise RuntimeError(f"PhysX wheel material mismatch: {wheel}: {values}")
        result[wheel] = {"link_path": link, "shape_count": int(view.max_shapes),
                         "static_dynamic_restitution": values.tolist()}
    return result
