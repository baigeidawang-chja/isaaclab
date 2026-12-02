"""Causal kinematic proxies and event trial labels, independent of Isaac Sim imports."""

import numpy as np

WHEELS = ("front_left", "front_right", "rear_left", "rear_right")


def streak_labels(values, threshold, dwell_steps, times, warmup_s=1.0):
    values, times = np.asarray(values), np.asarray(times)
    exceed = np.isfinite(values) & (values > threshold) & (times > warmup_s)
    count = np.zeros(len(times), dtype=int)
    for i, hit in enumerate(exceed):
        count[i] = (count[i-1] if i else 0) + 1 if hit else 0
    intervals = []
    i = 0
    while i < len(times):
        if not exceed[i]:
            i += 1
            continue
        start = i
        while i < len(times) and exceed[i]:
            i += 1
        confirmed = i-start >= dwell_steps
        intervals.append({"onset_s": float(times[start]), "last_s": float(times[i-1]),
                          "samples": i-start, "max_value": float(values[start:i].max()),
                          "confirmation_s": float(times[start+dwell_steps-1]) if confirmed else None})
    first_exceed = next((e["onset_s"] for e in intervals), None)
    first_confirm = next((e["confirmation_s"] for e in intervals if e["confirmation_s"] is not None), None)
    return {"first_exceed_s": first_exceed, "first_confirmation_s": first_confirm,
            "max_after_warmup": float(np.nanmax(values[times > warmup_s])),
            "above_samples": int(exceed.sum()), "longest_above_samples": int(count.max(initial=0)),
            "intervals": intervals}, exceed, count >= dwell_steps


def wheel_mismatch(frame, radius_m, signs):
    """Legacy interval estimate and, where logged, simultaneous endpoint kinematics."""
    f = frame.copy()
    time = f.sample_time_s
    dt = time.diff()
    if not np.allclose(dt.iloc[1:], 0.05, atol=1e-8):
        raise ValueError("This v1 label protocol requires contiguous 20 Hz data.")
    f["mismatch_fd_time_s"] = (time + time.shift(1))/2
    f["mismatch_available_time_s"] = time
    for w in WHEELS:
        omega = f[f"actual_wheel_speed_{w}_rad_s"]
        steering = f[f"actual_steering_{w}_rad"] if w.startswith("front") else 0.0
        yaw = f.actual_heading_rad + steering
        delta = np.arctan2(np.sin(yaw-yaw.shift(1)), np.cos(yaw-yaw.shift(1)))
        midpoint_yaw = yaw.shift(1) + delta/2
        vx, vy = f[f"wheel_center_{w}_x_m"].diff()/dt, f[f"wheel_center_{w}_y_m"].diff()/dt
        ground = vx*np.cos(midpoint_yaw) + vy*np.sin(midpoint_yaw)
        peripheral = signs[w]*radius_m*omega
        f[f"encoder_error_{w}_rad_s"] = f[f"target_wheel_speed_{w}_rad_s"] - omega
        f[f"wheel_peripheral_endpoint_{w}_m_s"] = peripheral
        f[f"wheel_peripheral_interval_{w}_m_s"] = (peripheral+peripheral.shift(1))/2
        f[f"wheel_ground_fd_{w}_m_s"] = ground
        f[f"wheel_mismatch_fd_{w}_m_s"] = f[f"wheel_peripheral_interval_{w}_m_s"] - ground
        direct = f"wheel_ground_speed_direct_{w}_m_s"
        if direct in f:
            f[f"wheel_mismatch_direct_{w}_m_s"] = peripheral-f[direct]
            for component in ("x", "y"):
                unit = f[f"rolling_direction_{w}_{component}_unit"]
                planar = np.cos(yaw) if component == "x" else np.sin(yaw)
                f[f"rolling_planar_difference_{w}_{component}"] = unit-planar
    return f


def candidate_window(confirmation_s, failure_s):
    if failure_s is None:
        return None, "no_failure"
    if confirmation_s is None or confirmation_s >= failure_s:
        return None, "no_early_alarm"
    return failure_s-confirmation_s, "candidate_only"


def column_category(name):
    """Conservative provenance: potentially measurable is not the same as measured in this log."""
    if name.startswith(("wheel_center_", "axle_center_", "rolling_direction_", "rolling_planar_")):
        return "offline_verification", "USD/world geometry; never a detector feature"
    if name in ("mpc_speed_target_m_s", "mpc_steering_target_rad", "pre_equivalent_center_steering_rad"):
        return "real_obtainable_input", "Controller output or encoder-derived steering state"
    if name.startswith(("desired_", "environment_desired_", "normalized_action_", "physical_target_", "selected_",
                        "executed_", "previous_executed_", "target_wheel_", "target_steering_", "actual_wheel_speed_",
                        "actual_steering_", "actual_equivalent_center_", "imu_", "encoder_error_", "wheel_peripheral_")):
        return "real_obtainable_input", "Command/actuator state or simulated sensor proxy; no real hardware validation"
    if name.startswith(("actual_", "pre_", "predicted_", "computed_wheel_torque_", "applied_wheel_torque_",
                        "wheel_ground_", "wheel_mismatch_", "axle_velocity_", "label_", "mpc_")):
        return "sim_supervision_evaluation", "GT or GT-assisted derived quantity; exclude from real-sensor detector inputs"
    return "offline_verification", "Time/index/configuration/solver bookkeeping; not a physical state label"
