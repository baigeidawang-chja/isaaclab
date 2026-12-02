"""Sample a continuous world-heading reference; the controller still sees only the current command."""

import math


def heading_ramp(time_s, initial_heading, rate_rad_s, start_s, duration_s):
    values = (time_s, initial_heading, rate_rad_s, start_s, duration_s)
    if not all(math.isfinite(v) for v in values) or start_s < 0 or duration_s <= 0:
        raise ValueError("Heading ramp needs finite values, start >= 0 and duration > 0.")
    elapsed = min(max(time_s - start_s, 0.0), duration_s)
    heading = initial_heading + rate_rad_s * elapsed
    phase = 0 if time_s < start_s else 1 if time_s < start_s + duration_s else 2
    return math.atan2(math.sin(heading), math.cos(heading)), phase
