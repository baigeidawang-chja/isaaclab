"""Cobra JSON protocol boundary. Internal wheel order is FL, FR, RL, RR."""

from dataclasses import dataclass
import json
import math

WHEELS = ("front_left", "front_right", "rear_left", "rear_right")
WIRE_FIELDS = {"front_left": "M1", "front_right": "M2", "rear_left": "M4", "rear_right": "M3"}
RAD_S_PER_UNIT = 2 * math.pi / 600
MAX_COMMAND_UNITS = 1800


def quantize(value):
    if not math.isfinite(value):
        raise ValueError("Nonfinite protocol value.")
    return int(math.copysign(math.floor(abs(value) + .5), value))


def proportional_limit(values, limit):
    if not math.isfinite(limit) or limit <= 0 or not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid command or limit.")
    ratio = min(1., limit / max(max(map(abs, values)), 1e-12))
    return [v * ratio for v in values], ratio


def encode_wheels(wheel_speeds):
    values, _ = proportional_limit([wheel_speeds[w] for w in WHEELS], MAX_COMMAND_UNITS * RAD_S_PER_UNIT)
    return {"T": 11, **{WIRE_FIELDS[w]: quantize(v / RAD_S_PER_UNIT) for w, v in zip(WHEELS, values)}}


def encode_sides(left_rad_s, right_rad_s):
    (left, right), _ = proportional_limit([left_rad_s, right_rad_s], MAX_COMMAND_UNITS * RAD_S_PER_UNIT)
    return {"T": 1, "L": quantize(left / RAD_S_PER_UNIT), "R": quantize(right / RAD_S_PER_UNIT)}


def decode_command(packet):
    if packet["T"] == 1:
        raw = [packet["L"], packet["R"], packet["L"], packet["R"]]
    elif packet["T"] == 11:
        raw = [packet[WIRE_FIELDS[w]] for w in WHEELS]
    else:
        raise ValueError("Expected T=1 or T=11.")
    if any(not math.isfinite(x) or abs(x) > MAX_COMMAND_UNITS for x in raw):
        raise ValueError("Wheel command outside protocol range.")
    return {w: v * RAD_S_PER_UNIT for w, v in zip(WHEELS, raw)}


def velocity_command(v_m_s, yaw_rate_rad_s, radius_m, effective_track_m, max_speed_m_s=.53):
    if (not all(map(math.isfinite, (v_m_s, yaw_rate_rad_s, radius_m, effective_track_m, max_speed_m_s)))
            or min(radius_m, effective_track_m, max_speed_m_s) <= 0):
        raise ValueError("Invalid differential-drive command/geometry.")
    factor = min(1., max_speed_m_s / max(abs(v_m_s), 1e-12))
    v, yaw = v_m_s * factor, yaw_rate_rad_s * factor
    left, right = (v - yaw * effective_track_m / 2) / radius_m, (v + yaw * effective_track_m / 2) / radius_m
    return encode_sides(left, right)


@dataclass(frozen=True)
class Feedback:
    receive_time_s: float
    wheel_speed_rad_s: dict
    left_odometry_m: float
    right_odometry_m: float
    voltage_v: float
    iq_a: dict
    iq_valid: dict
    timestamp_source: str = "host_receive; no per-wheel timestamp in T=1001"


def decode_feedback(packet, receive_time_s, voltage_scale=.01):
    if not math.isfinite(receive_time_s) or not math.isfinite(voltage_scale) or voltage_scale <= 0:
        raise ValueError("Invalid feedback timestamp/voltage scale.")
    if packet["T"] != 1001:
        raise ValueError("Expected T=1001 feedback.")
    values = [packet[WIRE_FIELDS[w]] for w in WHEELS] + [packet[k] for k in ("odl", "odr", "v")]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite feedback.")
    return Feedback(receive_time_s,
                    {w: packet[WIRE_FIELDS[w]] * RAD_S_PER_UNIT for w in WHEELS},
                    packet["odl"] * .01, packet["odr"] * .01, packet["v"] * voltage_scale,
                    {w: None for w in WHEELS}, {w: False for w in WHEELS})


def simulate_feedback(wheel_speeds, left_odometry_m, right_odometry_m, voltage_v=12.):
    """Quantized emulator, not a claim of measured hardware timing or accuracy."""
    return {"T": 1001, **{WIRE_FIELDS[w]: quantize(wheel_speeds[w] / RAD_S_PER_UNIT) for w in WHEELS},
            "odl": int(left_odometry_m * 100), "odr": int(right_odometry_m * 100), "v": int(voltage_v * 100)}


def request_feedback():
    return {"T": 130}


def enable_feedback(enabled=True):
    if not isinstance(enabled, bool):
        raise ValueError("Feedback enable must be boolean.")
    return {"T": 131, "cmd": int(enabled)}


def serialize(packet):
    return json.dumps(packet, separators=(",", ":"), allow_nan=False) + "\n"
