"""Clock-only references and time-supported offline statistics for node3C-1."""

import json
from pathlib import Path
import numpy as np


def settings():
    return json.loads(Path(__file__).with_suffix('.json').read_text())


def reference(kind, time_s):
    if kind not in ('V1', 'V2', 'V3'):
        raise ValueError('Unregistered motion demand')
    t = np.asarray(time_s, float)
    if not np.isfinite(t).all() or (t < 0).any():
        raise ValueError('Invalid command time')
    after = .05 if kind == 'V1' else .20 if kind == 'V2' else np.minimum(.20, .05+.10*(t-15))
    return np.where(t < 3-1e-10, 0., np.where(t < 15-1e-10, .05, after))


def evaluation_end(exit_s):
    return 75. if exit_s is None else min(75., max(30., float(exit_s)+2.))


def window_mean(start, end, values, lo, hi):
    """Interval-valued rate, exact overlap weights; gaps/insufficient support -> NA."""
    start, end, values = [np.asarray(x, float) for x in (start, end, values)]
    if hi <= lo or len(start) != len(end) or len(values) != len(end):
        return None
    overlap = np.maximum(0., np.minimum(end, hi)-np.maximum(start, lo))
    use = overlap > 1e-10
    if not use.any() or not np.isfinite(values[use]).all():
        return None
    s, e = start[use], end[use]
    if np.any(e <= s) or np.any(abs(s[1:]-e[:-1]) > 1e-8):
        return None
    if abs(overlap.sum()-(hi-lo)) > 1e-8:
        return None
    return float(np.dot(values[use], overlap[use])/(hi-lo))


def tail_mean(start, end, values, width, effective_end=None):
    if not len(end):
        return None
    hi = float(end[-1]) if effective_end is None else float(effective_end)
    return window_mean(start, end, values, hi-width, hi)


def dry_gates(metrics, cfg, kind='V2'):
    g = cfg['dry_gate']
    result = dict(logs_complete=metrics['logs_complete'], all_four_pass=metrics['all_exited'],
        no_confirmed_failure=metrics['failure_count'] == 0,
        common_inside_long_enough=metrics['common_inside_s'] >= g['minimum_common_inside_s'],
        contact_ok=metrics['contact_min_fraction'] >= g['minimum_per_wheel_contact_fraction']
            and metrics['max_no_contact_s'] <= g['maximum_per_wheel_no_force_duration_s']+1e-10
            and metrics['both_axles_supported_fraction'] >= g['minimum_both_axles_supported_fraction'],
        heading_ok=metrics['heading_max_rad'] <= g['maximum_heading_drift_rad'],
        moving_acceleration_after_rear_entry=None if kind == 'V1' else
            metrics['both_rear_s'] is not None and metrics['both_rear_s'] < 15.)
    return {k: None if v is None else bool(v) for k,v in result.items()}


def gate_pass(gates):
    return all(v for v in gates.values() if v is not None)
