"""Independent descriptive metrics; frozen historical failure labels stay intact."""

import numpy as np
from brake_hold_review import runs, at_time


def recovery_descriptions(start, end, actual, expected, eligible, events, cfg):
    start,end,actual,expected = map(np.asarray,(start,end,actual,expected))
    eligible=np.asarray(eligible,bool); width=end-start
    bad=eligible & (actual < cfg['original_ratio']*expected)
    confirmed=[e for e in events if e['confirmation_s'] is not None]
    result=dict(first_recovery_s=None,first_recovery_continuous_s=None,first_recovery_then_bad_s=None,
                sustained_recovery_start_s=None,sustained_recovery_confirm_s=None,
                near_reference_start_s=None,near_reference_confirm_s=None,
                deficit_eligible_m=float(np.maximum(expected-actual,0)[eligible].sum()),
                bad_duration_s=float(width[bad].sum()))
    if not confirmed: return result
    after=start >= confirmed[0]['confirmation_s']-1e-9
    good=eligible & ~bad & after
    intervals=runs(good)
    if intervals:
        a,b=intervals[0]
        result.update(first_recovery_s=float(end[a]),first_recovery_continuous_s=float(end[b]-start[a]),
                      first_recovery_then_bad_s=float(end[b+1]) if b+1<len(bad) and bad[b+1] else None)
    for a,b in intervals:
        if b==len(end)-1 and end[b]-start[a]>=cfg['sustained_s']-1e-9:
            result.update(sustained_recovery_start_s=float(start[a]),
                          sustained_recovery_confirm_s=float(start[a]+cfg['sustained_s']))
    close=eligible & after & (abs((actual-expected)/width)<=cfg['near_reference_band_m_s'])
    for a,b in runs(close):
        if end[b]-start[a]>=cfg['near_reference_sustained_s']-1e-9:
            result.update(near_reference_start_s=float(start[a]),
                          near_reference_confirm_s=float(start[a]+cfg['near_reference_sustained_s']))
            break
    return result


def align_common(time, values, common):
    """Time interpolation only within recorded support; no row-index pairing."""
    result=[at_time(np.asarray(time),np.asarray(values),t) for t in common]
    return np.asarray([np.nan if v is None else v for v in result])


def first_sustained_difference(time, difference, threshold, span):
    time=np.asarray(time); mask=np.isfinite(difference)&(abs(np.asarray(difference))>threshold)
    for a,b in runs(mask):
        if time[b]-time[a]>=span-1e-9 and np.max(np.diff(time[a:b+1]))<=.050000001:
            return float(time[a]),float(time[a]+span)
    return None,None
