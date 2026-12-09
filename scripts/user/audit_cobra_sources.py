"""Index downloaded official evidence and derive tread centers from Xacro/STL."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.sources.resolve()
    description = root/"ros2/ugv_description"
    xml = ET.parse(description/"urdf/bases/cobra_flex.xacro").getroot()
    ns = {"x": "http://www.ros.org/wiki/xacro"}
    props = {n.attrib["name"]: n.attrib.get("value") for n in xml.findall("x:property", ns)}
    wheel_xml = ET.parse(description/"urdf/wheels/cobra_flex_wheel.xacro").getroot()
    axis = wheel_xml.find(".//axis").attrib["xyz"]
    files = {}
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix not in (".pyc",):
            files[str(f.relative_to(root))] = {"bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    wheel_geometry = {}
    for name in ("left_up", "right_up", "left_down", "right_down"):
        f = description/f"meshes/wheels/cobra_flex/{name}_wheel_link.stl"
        data = f.read_bytes()
        count = struct.unpack_from("<I", data, 80)[0]
        dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
        assert len(data) == 84+50*count
        vertices = np.frombuffer(data, offset=84, count=count, dtype=dtype)["vertices"].reshape(-1, 3)*.001
        tread = vertices[np.linalg.norm(vertices[:, :2], axis=1) > .036]
        center_z = (float(tread[:, 2].min())+float(tread[:, 2].max()))/2
        origin_y = float(props["wheel_joint_pose_y"]) * (1 if name.startswith("left") else -1)
        wheel_geometry[name] = {"mesh_bounds_m": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
                                "tread_local_z_bounds_m": [float(tread[:, 2].min()), float(tread[:, 2].max())],
                                "joint_origin_y_m": origin_y, "roll_rad": float(props["wheel_joint_pose_rpy"].split()[0]),
                                "tread_center_y_m": origin_y-center_z,
                                "method": "outer tread radial norm>36mm, midrange local z, rotate roll=pi/2; approximate exported 1.5708"}
    firmware = root/"firmware/Cobra_Flex0519/Cobra_Driver"
    searches = {"uart_ctrl.h": ["case CMD_SPEED_CTRL:", "case CMD_M_INPUT", "case CMD_BASE_FEEDBACK", "case CMD_BASE_FEEDBACK_FLOW"],
                "json_cmd.h": ["CMD_SPEED_CTRL", "CMD_M_INPUT", "CMD_BASE_FEEDBACK", "FEEDBACK_BASE_INFO"],
                "movtion_module.h": ["void setGoalSpeed", "void setAllGoal", "ddsm400_fb", "DDSM_DELAY_MM", "en_odom_l", "en_odom_r"],
                "ddsm_ctrl.cpp": ["ddsm210_fb", "ddsm400_fb", "int16_t current", "* ddsm_speed_2=-", "* ddsm_speed_3=-"],
                "ugv_config.h": ["WHEEL_D", "ONE_CIRCLE_PLUSES", "TRACK_WIDTH", "feedbackFlowExtraDelay", "DDSM_DELAY_MM", "HEART_BEAT_DELAY"],
                "ugv_advance.h": ["odl_cm =", "odr_cm =", "v_int =", 'jsonInfoHttp["M', 'jsonInfoHttp["v"]']}
    evidence = {}
    for filename, tokens in searches.items():
        lines = (firmware/filename).read_text(errors="replace").splitlines()
        evidence[filename] = [{"line": i, "text": line.strip()} for i, line in enumerate(lines, 1) if any(token in line for token in tokens)]
    report = {"sources_root": str(root), "files": files, "wheel_geometry": wheel_geometry,
              "official_joint_axis_local": axis, "official_axis_in_base": [0, 1, 0],
              "derived_physical_track_m": wheel_geometry["left_up"]["tread_center_y_m"]-wheel_geometry["right_up"]["tread_center_y_m"],
              "wheelbase_m": 2*float(props["wheel_joint_pose_x"]),
              "source_conflicts": {"wiki_track_m": .228, "xacro_joint_origin_separation_m": .178,
                                   "drawing_width_m": .173, "drawing_tire_width_m": .020,
                                   "drawing_inferred_tread_center_track_m": .153, "firmware_effective_track_m": .159,
                                   "step": "Downloaded and extracted after curl resume; assembly transforms not reconstructed, no independent STEP wheel-center claim."},
              "firmware_evidence": evidence,
              "iq_evidence": {"motor_internal": "FOC confirmed; actual Iq telemetry name/unit not established",
                              "lin_readable": "Cobra ddsm400 parser reads speed/position; remaining payload not specified here; actual Iq unverified",
                              "host_readable": "T1001 contains no per-wheel current; unavailable in this adapter",
                              "other_motor_parser": "ddsm210 current field is not evidence for Cobra actual Iq"},
              "download_note": "Original STEP attempt timed out at60s; curl -C - completed archive. Keep original failed manifest; final files and SHA256 above are authoritative for acquired bytes."}
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"physical_track_m": report["derived_physical_track_m"], "wheelbase_m": report["wheelbase_m"], "indexed_files": len(files)}))


if __name__ == "__main__":
    main()
