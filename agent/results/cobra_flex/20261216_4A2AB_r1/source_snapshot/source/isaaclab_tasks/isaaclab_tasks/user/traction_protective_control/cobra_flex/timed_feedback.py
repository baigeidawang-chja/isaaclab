"""Causal simulated driver boundary; no body truth or terrain fields in observations."""

import math
from .protocol import WHEELS, WIRE_FIELDS, RAD_S_PER_UNIT, quantize


class TimedWheelFeedback:
    """Estimated sequential sampling, received packets and held upper-layer values."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.sequence = 0
        self.previous = None
        self.pending = []
        self.latest = {}
        self.last_read_sequence = {}

    def advance(self, timestamp, speeds, model_currents):
        if self.previous is not None and timestamp <= self.previous[0]:
            raise ValueError("Physical sample times must strictly increase")
        if not all(math.isfinite(v) for d in (speeds, model_currents) for v in d.values()):
            raise ValueError("Nonfinite simulated feedback")
        current = (timestamp, speeds.copy(), model_currents.copy())
        packets = []
        poll = self.cfg.get("phase_offset_s", 0.)+(self.sequence+1)*self.cfg["slot_s"]
        while poll <= timestamp+1e-10:
            sample = current if abs(timestamp-poll) <= 1e-10 else self.previous
            if sample is None or sample[0] > poll+1e-10:
                raise RuntimeError("Missing causal physical sample at feedback poll")
            wheel = self.cfg["wire_order"][self.sequence%4]
            packet = {"sequence": self.sequence, "wheel": wheel, "wire_field": WIRE_FIELDS[wheel],
                      "scheduled_poll_s": poll, "sample_time_s": sample[0],
                      "receive_time_s": poll+self.cfg["receive_latency_s"],
                      "encoder_speed_rad_s": quantize(sample[1][wheel]/RAD_S_PER_UNIT)*RAD_S_PER_UNIT,
                      "model_equivalent_current_a": sample[2][wheel], "model_current_valid": 1,
                      "iq_a": "", "iq_valid": 0, "sample_time_estimated": 1,
                      "source": "simulated_driver_timing_and_model_derived_current"}
            packets.append(packet)
            self.pending.append(packet)
            self.sequence += 1
            poll = self.cfg.get("phase_offset_s", 0.)+(self.sequence+1)*self.cfg["slot_s"]
        self.previous = current
        return packets

    def observe(self, timestamp):
        while self.pending and self.pending[0]["receive_time_s"] <= timestamp+1e-10:
            packet = self.pending.pop(0)
            self.latest[packet["wheel"]] = packet
        row = {}
        for wheel in WHEELS:
            p = self.latest.get(wheel)
            age = timestamp-p["sample_time_s"] if p else None
            valid = p is not None and age <= self.cfg["max_valid_age_s"]
            fields = {"encoder_rad_s": p["encoder_speed_rad_s"] if p else "",
                      "sample_time_s": p["sample_time_s"] if p else "",
                      "receive_time_s": p["receive_time_s"] if p else "", "age_s": age if p else "",
                      "feedback_valid": int(valid), "sample_time_estimated": 1,
                      "fresh": int(valid and self.last_read_sequence.get(wheel) != p["sequence"]),
                      "model_equivalent_current_a": p["model_equivalent_current_a"] if p else "",
                      "model_current_valid": int(valid), "iq_a": "", "iq_valid": 0}
            row.update({f"{wheel}_{key}": value for key, value in fields.items()})
            if p: self.last_read_sequence[wheel] = p["sequence"]
        return row
