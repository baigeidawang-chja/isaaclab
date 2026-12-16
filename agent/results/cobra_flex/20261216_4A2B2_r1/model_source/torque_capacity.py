"""Independent absolute-capacity candidates, not hardware motor parameters."""
import copy
import json
from pathlib import Path
import numpy as np
try:
    from . import differential_sensitivity as previous
    from . import dry_turning
    from .protocol import WHEELS, encode_wheels, decode_command
except ImportError:
    import differential_sensitivity as previous
    import dry_turning
    from protocol import WHEELS, encode_wheels, decode_command


def registry():
    return json.loads(Path(__file__).with_suffix('.json').read_text())


def settings(case):
    cap = registry()['caps_nm'][case]
    c = previous.settings('E02')
    c.update(case=case, torque_limit_nm=cap, envelope='low_speed_constant_torque',
             scenario='torque_capacity')
    return c


def schedule(case):
    settings(case)
    return previous.schedule('E02')


def counts(case):
    settings(case)
    return previous.counts('E02')


def quaternion(case):
    settings(case)
    return previous.quaternion('E02')


def command(case, t): return previous.command('E02', t)
def reference(case, t): return previous.reference('E02', t)
def phase_index(case, t): return previous.phase_index('E02', t)
wheel_targets = previous.wheel_targets


def candidate_config(original, case):
    """Do not replace the historical reference gate; call only after it passes."""
    if original['actuator']['torque_limit_nm'] != .080:
        raise ValueError('Historical nominal capacity is not .080 Nm')
    result = copy.deepcopy(original)
    result['actuator']['torque_limit_nm'] = settings(case)['torque_limit_nm']
    return result


def single_variable_audit(original, candidate, case):
    expected = candidate_config(original, case)
    if candidate != expected:
        raise ValueError('Candidate differs beyond the registered absolute torque capacity')
    return dict(original_full_reference_check='required separately',
                candidate_equals_historical=False, only_changed_parameter='actuator.torque_limit_nm',
                old_nm=.080, new_nm=settings(case)['torque_limit_nm'], single_variable_pass=True)


def buildup(case, radius):
    """Unsaturated half(right-left) PI, actual side difference assumed zero.

    Uses integral-averaged 50ms commands, protocol quantization and physical
    1ms/rpm command ramp. The initial differential integral is zero. This is
    NOT a simulated closed-loop output or an identified motor model.
    """
    module = previous.historical if case.startswith('G-') else dry_turning
    s = module.schedule(case)
    dt = .001
    n = s['steps'] * 50
    ramp = np.zeros(4)
    integral = 0.
    rows = np.empty((n, 6))
    max_delta = 2*np.pi/60
    for k in range(n):
        if k % 50 == 0:
            v, yaw = module.command(case, k*dt)
            decoded = decode_command(encode_wheels(dict(zip(WHEELS, wheel_targets(v, yaw, radius)))))
            desired = np.array([decoded[w] for w in WHEELS])
        ramp += np.clip(desired-ramp, -max_delta, max_delta)
        half = float(previous.historical.half_difference(ramp))
        p = .012 * half
        rows[k] = (k*dt, half, p, integral, p+integral, float(previous.historical.half_difference(desired)))
        integral += dt*.010*half
    return rows


def theory():
    m, L, B, R, g = 2.375, .154, .153, .03725, 9.81
    return [dict(mu=mu, balance_nm=mu*m*g*R/(4*np.sqrt(1+(B/L)**2)))
            for mu in (.8, .6, .5, .4, .3)], [dict(cap_nm=T, ideal_drive_yaw_nm=2*B*T/R)
            for T in (.08, .10, .125, .15)]
